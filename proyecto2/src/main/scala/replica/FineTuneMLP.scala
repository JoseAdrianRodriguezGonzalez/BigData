package replica

import org.apache.spark.ml.classification.MultilayerPerceptronClassificationModel
import org.apache.spark.ml.feature.{StringIndexer, StringIndexerModel}
import org.apache.spark.ml.linalg.{Vector => MLVector, Vectors => MLVectors}
import org.apache.spark.sql.functions.{col, udf}
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.SparkContext
import org.apache.spark.rdd.RDD
import DataDocuments.Document
import DataDocuments.VocabularyData
import java.io.{PrintWriter, File}
import scala.util.Random
import scala.math.log

/**
 * Fine-tuning module for Fusion MLP using Random Search.
 * Loads pre-MLP artifacts and only trains the fusion MLP.
 * Implements state-of-the-art class imbalance handling:
 * - Logit Adjustment (Menon et al., 2021) via bias initialization
 * - Temperature Scaling (Guo et al., 2017)
 * - Per-class threshold optimization for macro-F1
 */
object FineTuneMLP {

  case class MLPTrialConfig(
      maxIter: Int,
      stepSize: Double,
      blockSize: Int,
      tol: Double,
      solver: String,
      hiddenLayers: Array[Int]
  )

  case class TrialResult(
      config: MLPTrialConfig,
      valMacroF1: Double,
      testMacroF1: Double,
      temperature: Double,
      classThresholds: Array[Double],
      logitAdjustment: Array[Double],
      polarityMetrics: FusionMetrics,
      typeMetrics: FusionMetrics
  )

case class FineTuneConfig(
      nTrials: Int = 20,
      seed: Long = 42,
      // Search spaces
      maxIterRange: (Int, Int) = (50, 300),
      stepSizeRange: (Double, Double) = (1e-3, 0.3),  // log-uniform
      blockSizeOptions: Array[Int] = Array(32, 64, 128, 256),
      tolRange: (Double, Double) = (1e-6, 1e-3),       // log-uniform
      solverOptions: Array[String] = Array("l-bfgs", "gd"),
      // Fixed architecture per paper: [8, 17, numClasses]
      hiddenLayers: Array[Int] = Array(17)
    )

  /**
   * Run random search fine-tuning using pre-MLP artifacts.
   */
  def runFineTuning(
      config: PipelineConfig,
      fineTuneConfig: FineTuneConfig
  )(implicit spark: SparkSession, sc: SparkContext): TrialResult = {

    println(s"\n=== STARTING FINE-TUNING (Random Search, ${fineTuneConfig.nTrials} trials) ===")

    // Load pre-MLP artifacts
    val artifacts = PreMLPArtifacts.load(config)(sc, spark)
    println(s"Loaded artifacts: ${artifacts.oofMetaPolarity.count()} OOF polarity, ${artifacts.oofMetaType.count()} OOF type")

    // Split OOF meta-features into train/calibration using calibrationSplitRatio
    val calRatio = config.calibrationSplitRatio
    println(s"Splitting OOF meta-features: train=${(1.0 - calRatio) * 100}%, cal=${calRatio * 100}%")

    // Split polarity OOF meta-features
    val (polarityTrainMeta, polarityCalMeta) = splitMetaFeatures(artifacts.oofMetaPolarity, 1.0 - calRatio, config.splitSeed)
    val (typeTrainMeta, typeCalMeta) = splitMetaFeatures(artifacts.oofMetaType, 1.0 - calRatio, config.splitSeed)

    println(s"Polarity: train=${polarityTrainMeta.count()}, cal=${polarityCalMeta.count()}, val=${artifacts.valMetaPolarity.count()}, test=${artifacts.testMetaPolarity.count()}")
    println(s"Type: train=${typeTrainMeta.count()}, cal=${typeCalMeta.count()}, val=${artifacts.valMetaType.count()}, test=${artifacts.testMetaType.count()}")

    // Convert artifacts to DataFrames for MLP training
    // Use calibration set as "val" for FusionMLP (for threshold/temperature fitting)
    val (polarityTrainDF, polarityCalDF, polarityTestDF) = prepareMLPDataFrames(
      polarityTrainMeta, polarityCalMeta, artifacts.testMetaPolarity,
      artifacts.splitAssignment, artifacts.testDocIds, 5
    )
    val (typeTrainDF, typeCalDF, typeTestDF) = prepareMLPDataFrames(
      typeTrainMeta, typeCalMeta, artifacts.testMetaType,
      artifacts.splitAssignment, artifacts.testDocIds, 3,
      typeLabels = artifacts.typeLabels
    )

    // Random search
    val rng = new Random(fineTuneConfig.seed)
    var bestResult: Option[TrialResult] = None
    var bestValF1 = -1.0

    for (trial <- 1 to fineTuneConfig.nTrials) {
      println(s"\n=== TRIAL $trial / ${fineTuneConfig.nTrials} ===")

      val trialConfig = sampleTrialConfig(fineTuneConfig, rng)
      println(s"  Config: maxIter=${trialConfig.maxIter}, stepSize=${trialConfig.stepSize}, blockSize=${trialConfig.blockSize}, tol=${trialConfig.tol}, solver=${trialConfig.solver}")

      // Train polarity MLP - use calibration set as "val" for threshold/temperature fitting
      val polarityResult = FusionMLP.trainFromDataFrames(
        polarityTrainDF, polarityCalDF, polarityTestDF,
        numClasses = 5,
        maxIter = trialConfig.maxIter,
        seed = fineTuneConfig.seed + trial,
        hiddenLayers = trialConfig.hiddenLayers,
        solver = trialConfig.solver,
        blockSize = trialConfig.blockSize,
        stepSize = trialConfig.stepSize
      )

      // Train type MLP
      val typeResult = FusionMLP.trainFromDataFrames(
        typeTrainDF, typeCalDF, typeTestDF,
        numClasses = 3,
        maxIter = trialConfig.maxIter,
        seed = fineTuneConfig.seed + trial + 1000,
        hiddenLayers = trialConfig.hiddenLayers,
        solver = trialConfig.solver,
        blockSize = trialConfig.blockSize,
        stepSize = trialConfig.stepSize
      )

      val valF1 = (polarityResult.valMetrics.f1Macro + typeResult.valMetrics.f1Macro) / 2.0
      val testF1 = (polarityResult.testMetrics.f1Macro + typeResult.testMetrics.f1Macro) / 2.0

      println(s"  Val Macro F1: $valF1 (Polarity: ${polarityResult.valMetrics.f1Macro}, Type: ${typeResult.valMetrics.f1Macro})")
      println(s"  Test Macro F1: $testF1 (Polarity: ${polarityResult.testMetrics.f1Macro}, Type: ${typeResult.testMetrics.f1Macro})")

      val result = TrialResult(
        config = trialConfig,
        valMacroF1 = valF1,
        testMacroF1 = testF1,
        temperature = polarityResult.temperature,
        classThresholds = polarityResult.classThresholds,
        logitAdjustment = polarityResult.logitAdjustment,
        polarityMetrics = polarityResult.testMetrics,
        typeMetrics = typeResult.testMetrics
      )

      if (valF1 > bestValF1) {
        bestValF1 = valF1
        bestResult = Some(result)
        println(s"  >>> NEW BEST: valMacroF1=$valF1")
      }
    }

    println(s"\n=== FINE-TUNING COMPLETE ===")
    println(s"Best valMacroF1: ${bestResult.map(_.valMacroF1).getOrElse(0.0)}")
    println(s"Best testMacroF1: ${bestResult.map(_.testMacroF1).getOrElse(0.0)}")

    bestResult.getOrElse(throw new RuntimeException("No trials completed"))
  }

  private def sampleTrialConfig(config: FineTuneConfig, rng: Random): MLPTrialConfig = {
    MLPTrialConfig(
      maxIter = rng.nextInt(config.maxIterRange._2 - config.maxIterRange._1 + 1) + config.maxIterRange._1,
      stepSize = math.exp(rng.nextDouble() * (log(config.stepSizeRange._2) - log(config.stepSizeRange._1)) + log(config.stepSizeRange._1)),
      blockSize = config.blockSizeOptions(rng.nextInt(config.blockSizeOptions.length)),
      tol = math.exp(rng.nextDouble() * (log(config.tolRange._2) - log(config.tolRange._1)) + log(config.tolRange._1)),
      solver = config.solverOptions(rng.nextInt(config.solverOptions.length)),
      hiddenLayers = config.hiddenLayers
    )
  }

  /**
   * Prepare DataFrames for MLP training from meta-features artifacts.
   */
  private def prepareMLPDataFrames(
      oofMeta: RDD[RDMMetaFeatures],
      valMeta: RDD[RDMMetaFeatures],
      testMeta: RDD[RDMMetaFeatures],
      splitAssignment: RDD[PreMLPArtifacts.SplitAssignment],
      testDocIds: Set[Long],
      numClasses: Int,
      typeLabels: Array[String] = Array.empty
  )(implicit spark: SparkSession, sc: SparkContext): (DataFrame, DataFrame, DataFrame) = {

    import spark.implicits._

    // Create DataFrames with raw labels
    val trainDF = oofMeta.map { mf =>
      (mf.documentId, MLVectors.dense(mf.features), mf.label)
    }.toDF("documentId", "features", "label")

    val valDF = valMeta.map { mf =>
      (mf.documentId, MLVectors.dense(mf.features), mf.label)
    }.toDF("documentId", "features", "label")

    val testDF = testMeta.map { mf =>
      (mf.documentId, MLVectors.dense(mf.features), mf.label)
    }.toDF("documentId", "features", "label")

    // REPLICATE MAIN PIPELINE: If labels are strings (Type task), apply MANUAL label mapping
    // using pre-saved typeLabels order to ensure IDENTICAL label indexing as main pipeline
    val labelColType = trainDF.schema("label").dataType
    val isTypeTask = labelColType == org.apache.spark.sql.types.StringType && typeLabels.nonEmpty

    if (isTypeTask) {
      // Build manual label -> index mapping using pre-saved typeLabels order (from main pipeline's StringIndexer)
      val labelToIndex = typeLabels.zipWithIndex.toMap

      // Manual label indexing: handle both string labels ("Restaurant") and numeric labels ("0", "1", "2")
      val indexLabel = udf { (label: String) =>
        // Try string mapping first
        labelToIndex.get(label) match {
          case Some(idx) => idx.toDouble
          case None =>
            // Fallback: try parsing as integer (for already-indexed labels like "0", "1", "2")
            try {
              label.toDouble
            } catch {
              case _: NumberFormatException => -1.0
            }
        }
      }

      val trainIndexed = trainDF.withColumn("label", indexLabel(col("label")))
      val valIndexed = valDF.withColumn("label", indexLabel(col("label")))
      val testIndexed = testDF.withColumn("label", indexLabel(col("label")))
      (trainIndexed, valIndexed, testIndexed)
    } else if (labelColType == org.apache.spark.sql.types.StringType) {
      // Fallback: fit StringIndexer on training data (fallback if typeLabels not loaded)
      val indexer = new StringIndexer()
        .setInputCol("label")
        .setOutputCol("labelIdx")
        .setHandleInvalid("keep")
        .fit(trainDF)

      val trainIndexed = indexer.transform(trainDF).drop("label").withColumnRenamed("labelIdx", "label")
      val valIndexed = indexer.transform(valDF).drop("label").withColumnRenamed("labelIdx", "label")
      val testIndexed = indexer.transform(testDF).drop("label").withColumnRenamed("labelIdx", "label")
      (trainIndexed, valIndexed, testIndexed)
    } else {
      (trainDF, valDF, testDF)
    }
  }

  /**
   * Save fine-tuning results to JSON.
   */
  def saveResults(result: TrialResult, path: String): Unit = {
    new File(path).getParentFile.mkdirs()
    val writer = new PrintWriter(new File(path))
    try {
      val json = s"""{
  "config": {
    "maxIter": ${result.config.maxIter},
    "stepSize": ${result.config.stepSize},
    "blockSize": ${result.config.blockSize},
    "tol": ${result.config.tol},
    "solver": "${result.config.solver}",
    "hiddenLayers": [${result.config.hiddenLayers.mkString(",")}]
  },
  "valMacroF1": ${result.valMacroF1},
  "testMacroF1": ${result.testMacroF1},
  "temperature": ${result.temperature},
  "classThresholds": [${result.classThresholds.mkString(",")}],
  "logitAdjustment": [${result.logitAdjustment.mkString(",")}],
  "polarityMetrics": ${fusionMetricsToJSON(result.polarityMetrics)},
  "typeMetrics": ${fusionMetricsToJSON(result.typeMetrics)}
}"""
      writer.println(json)
    } finally writer.close()
    println(s"Saved fine-tuning results to $path")
  }

  private def fusionMetricsToJSON(m: FusionMetrics): String = {
    s"""{
  "accuracy": ${m.accuracy},
  "f1Macro": ${m.f1Macro},
  "f1Weighted": ${m.f1Weighted},
  "precisionMacro": ${m.precisionMacro},
  "recallMacro": ${m.recallMacro}
}"""
  }

  /**
   * Split meta-features into train and calibration sets using hash-based splitting.
   * Uses the same deterministic hash as the main pipeline for consistency.
   */
  private def splitMetaFeatures(
      metaFeatures: RDD[RDMMetaFeatures],
      trainRatio: Double,
      seed: Long
  ): (RDD[RDMMetaFeatures], RDD[RDMMetaFeatures]) = {

    val withHash = metaFeatures.map { mf =>
      // Use the same hash function as the main pipeline for deterministic splitting
      val hash = math.abs((mf.documentId + seed).toLong.hashCode()) % 100
      (hash < trainRatio * 100, mf)
    }

    val train = withHash.filter(_._1).map(_._2)
    val cal = withHash.filter(!_._1).map(_._2)

    (train, cal)
  }

  def main(args: Array[String]): Unit = {
    val sparkLocalDir = sys.env.getOrElse("SPARK_LOCAL_DIR", "/home/laviria/spark-tmp")
    val conf = new org.apache.spark.SparkConf()
      .setAppName("FineTuneMLP")
      .setMaster("local[12]")
      .set("spark.sql.shuffle.partitions", "48")
      .set("spark.default.parallelism", "48")
      .set("spark.driver.memory", "16g")
      .set("spark.executor.memory", "16g")
      .set("spark.memory.fraction", "0.5")
      .set("spark.memory.storageFraction", "0.2")
      .set("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
      .set("spark.kryoserializer.buffer.max", "512m")
      .set("spark.local.dir", sparkLocalDir)

    val spark = org.apache.spark.sql.SparkSession.builder().config(conf).getOrCreate()
    val sc = spark.sparkContext

    implicit val implicitSpark: SparkSession = spark
    implicit val implicitSc: SparkContext = sc

    try {
      val dataPath = if (args.length > 0) args(0) else "data/Rest-Mex_2025_train.csv"
      val binaryDataPath = if (args.length > 1) args(1) else "data/binary_rdd"
      val modelOutputPath = if (args.length > 2) args(2) else "models_rdd"
      val sampleFraction = if (args.length > 3) args(3).toDouble else 0.1

      val config = PipelineConfig(
        dataPath = dataPath,
        binaryDataPath = binaryDataPath,
        modelOutputPath = modelOutputPath,
        sampleFraction = sampleFraction
      )

      val fineTuneConfig = FineTuneConfig(
        nTrials = 10,  // Quick test with fewer trials
        seed = 42
      )

      val result = runFineTuning(config, fineTuneConfig)

      saveResults(result, "output/finetune_results.json")

      println("\n=== FINE-TUNING COMPLETED ===")
      println(s"Best valMacroF1: ${result.valMacroF1}")
      println(s"Best testMacroF1: ${result.testMacroF1}")
      println(s"Results saved to output/finetune_results.json")

    } finally {
      spark.stop()
    }
  }
}