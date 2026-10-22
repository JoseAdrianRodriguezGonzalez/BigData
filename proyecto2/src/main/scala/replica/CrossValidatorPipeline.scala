package replica

import org.apache.spark.sql.SparkSession
import org.apache.spark.SparkContext
import org.apache.spark.SparkConf
import org.apache.spark.rdd.RDD
import DataDocuments.Document
import scala.util.Random
import scala.math.abs

object CrossValidatorPipeline {
  
  def run5FoldCV(
      baseConfig: PipelineConfig
  )(implicit spark: SparkSession, sc: SparkContext): CVResult = {
    
    println("\n=== STARTING 5-FOLD CROSS-VALIDATION ===")
    println(s"Seed: ${baseConfig.splitSeed}")
    
    val reviews = spark.read
      .option("header", "true").option("inferSchema", "true")
      .option("multiLine", "true").option("escape", "\"")
      .csv(baseConfig.dataPath)
    
    val sampledReviews = reviews.sample(withReplacement = false, baseConfig.sampleFraction, 42)
    
    val documents = sampledReviews.rdd.zipWithIndex().map { case (row, idx) =>
      Document(
        id = idx,
        title = row.getAs[String]("Title"),
        text = row.getAs[String]("Review"),
        polarity = row.getAs[Double]("Polarity"),
        town = row.getAs[String]("Town"),
        region = row.getAs[String]("Region"),
        documentType = row.getAs[String]("Type")
      )
    }.cache()
    
    val docCount = documents.count()
    println(s"Total documents: $docCount")
    
    val folds = createStratifiedFolds(documents, k = 5, baseConfig.splitSeed)
    println(s"Created ${folds.length} folds with sizes: ${folds.map(_.count()).mkString(", ")}")
    
    val foldResults = (0 until 5).map { foldIdx =>
      println(s"\n=== FOLD ${foldIdx + 1}/5 ===")
      
      val testFold = folds(foldIdx)
      val valFold = folds((foldIdx + 1) % 5)
      val trainFolds = (0 until 5).filter(i => i != foldIdx && i != (foldIdx + 1) % 5).map(folds)
      val trainDocs = trainFolds.reduce(_ union _)
      val valDocs = valFold
      val testDocs = testFold
      
      println(s"  Train: ${trainDocs.count()}, Val: ${valDocs.count()}, Test: ${testDocs.count()}")
      
      val foldConfig = baseConfig.copy(generateLearningCurves = false)
      
      val foldStartTime = System.currentTimeMillis()
      val result = RDDPipeline.runPipelineOnSplits(trainDocs, valDocs, testDocs, baseConfig)
      val foldTime = (System.currentTimeMillis() - foldStartTime) / 1000.0
      
      println(s"Fold $foldIdx completed in ${foldTime} seconds")
      println(s"  Polarity F1 Macro: ${result.fusionPolarityMetrics.f1Macro}%.4f")
      println(s"  Type F1 Macro: ${result.fusionTypeMetrics.f1Macro}%.4f")
      
      FoldResult(
        fold = foldIdx,
        seed = baseConfig.splitSeed,
        binaryMetrics = result.binaryMetrics,
        polarityMetrics = result.fusionPolarityMetrics,
        typeMetrics = result.fusionTypeMetrics,
        learningCurves = result.learningCurves
      )
    }
    
    val polarityMean = computeMeanFusionMetrics(foldResults.map(_.polarityMetrics))
    val polarityStd = computeStdFusionMetrics(foldResults.map(_.polarityMetrics), polarityMean)
    
    val typeMean = computeMeanFusionMetrics(foldResults.map(_.typeMetrics))
    val typeStd = computeStdFusionMetrics(foldResults.map(_.typeMetrics), typeMean)
    
    val allClassKeys = foldResults.flatMap(_.binaryMetrics.keys).distinct.toSeq
    val binaryMean = allClassKeys.map { key =>
      val metrics = foldResults.flatMap(_.binaryMetrics.get(key))
      key -> computeMeanBinaryMetrics(metrics)
    }.toMap
    
    val binaryStd = allClassKeys.map { key =>
      val metrics = foldResults.flatMap(_.binaryMetrics.get(key))
      key -> computeStdBinaryMetrics(metrics, binaryMean(key))
    }.toMap
    
    println("\n=== 5-FOLD CV RESULTS SUMMARY ===")
    println(f"Polarity F1 Macro: ${polarityMean.f1Macro}%.4f \u00B1 ${polarityStd.f1Macro}%.4f")
    println(f"Type F1 Macro:     ${typeMean.f1Macro}%.4f \u00B1 ${typeStd.f1Macro}%.4f")
    
    foldResults.zipWithIndex.foreach { case (fold, idx) =>
      println(f"  Fold $idx: Polarity F1=${fold.polarityMetrics.f1Macro}%.4f, Type F1=${fold.typeMetrics.f1Macro}%.4f")
    }
    
    CVResult(
      folds = foldResults,
      polarityMean = polarityMean,
      polarityStd = computeStdFusionMetrics(foldResults.map(_.polarityMetrics), polarityMean),
      typeMean = computeMeanFusionMetrics(foldResults.map(_.typeMetrics)),
      typeStd = computeStdFusionMetrics(foldResults.map(_.typeMetrics), computeMeanFusionMetrics(foldResults.map(_.typeMetrics))),
      binaryMean = binaryMean,
      binaryStd = binaryStd
    )
  }
  
  private def createStratifiedFolds(
      documents: RDD[Document],
      k: Int,
      seed: Long
  ): Array[RDD[Document]] = {
    
    val withStratum = documents.map { doc =>
      (s"${doc.documentType}_${doc.polarity.toInt}", doc)
    }
    
    val withFold = withStratum.mapPartitions { iter =>
      val rng = new scala.util.Random(seed)
      iter.map { case (stratum, doc) =>
        val hash = abs((doc.id + seed).toLong.hashCode()) % k
        (hash.toString, doc)
      }
    }
    
    val folds = (0 until k).map { i =>
      withFold.filter(_._1 == i.toString).map(_._2)
    }.toArray
    
    folds
  }
  
  def run5FoldCVWithLearningCurves(
      baseConfig: PipelineConfig
  )(implicit spark: SparkSession, sc: SparkContext): (CVResult, LearningCurvesResult) = {
    
    val cvResult = run5FoldCV(baseConfig)
    
    println("\n=== TRAINING ON FULL DATASET WITH LEARNING CURVES ===")
    val learningConfig = baseConfig.copy(
      cvFolds = 1,
      generateLearningCurves = true
    )
    
    val fullResult = RDDPipeline.runPipeline(baseConfig.copy(generateLearningCurves = true))
    val learningCurves = fullResult.learningCurves.getOrElse(
      LearningCurvesResult(Seq.empty, Seq.empty, Map.empty)
    )
    
    (cvResult, learningCurves)
  }
  
  private def computeMeanFusionMetrics(metrics: Seq[FusionMetrics]): FusionMetrics = {
    if (metrics.isEmpty) {
      return FusionMetrics(0, 0, 0, 0, 0)
    }
    
    val n = metrics.length.toDouble
    FusionMetrics(
      accuracy = metrics.map(_.accuracy).sum / n,
      f1Macro = metrics.map(_.f1Macro).sum / n,
      f1Weighted = metrics.map(_.f1Weighted).sum / n,
      precisionMacro = metrics.map(_.precisionMacro).sum / n,
      recallMacro = metrics.map(_.recallMacro).sum / n
    )
  }
  
  private def computeStdFusionMetrics(metrics: Seq[FusionMetrics], mean: FusionMetrics): FusionMetrics = {
    if (metrics.length <= 1) {
      return FusionMetrics(0, 0, 0, 0, 0)
    }
    
    val n = metrics.length.toDouble
    FusionMetrics(
      accuracy = math.sqrt(metrics.map(m => math.pow(m.accuracy - mean.accuracy, 2)).sum / (n - 1)),
      f1Macro = math.sqrt(metrics.map(m => math.pow(m.f1Macro - mean.f1Macro, 2)).sum / (n - 1)),
      f1Weighted = math.sqrt(metrics.map(m => math.pow(m.f1Weighted - mean.f1Weighted, 2)).sum / (n - 1)),
      precisionMacro = math.sqrt(metrics.map(m => math.pow(m.precisionMacro - mean.precisionMacro, 2)).sum / (n - 1)),
      recallMacro = math.sqrt(metrics.map(m => math.pow(m.recallMacro - mean.recallMacro, 2)).sum / (n - 1))
    )
  }
  
  private def computeMeanBinaryMetrics(metrics: Seq[RDBinaryMetrics]): RDBinaryMetrics = {
    if (metrics.isEmpty) {
      return RDBinaryMetrics(0, 0, 0, 0, 0)
    }
    
    val n = metrics.length.toDouble
    RDBinaryMetrics(
      auc = metrics.map(_.auc).sum / n,
      f1 = metrics.map(_.f1).sum / n,
      precision = metrics.map(_.precision).sum / n,
      recall = metrics.map(_.recall).sum / n,
      accuracy = metrics.map(_.accuracy).sum / n
    )
  }
  
  private def computeStdBinaryMetrics(metrics: Seq[RDBinaryMetrics], mean: RDBinaryMetrics): RDBinaryMetrics = {
    if (metrics.length <= 1) {
      return RDBinaryMetrics(0, 0, 0, 0, 0)
    }
    
    val n = metrics.length.toDouble
    RDBinaryMetrics(
      auc = math.sqrt(metrics.map(m => math.pow(m.auc - mean.auc, 2)).sum / (n - 1)),
      f1 = math.sqrt(metrics.map(m => math.pow(m.f1 - mean.f1, 2)).sum / (n - 1)),
      precision = math.sqrt(metrics.map(m => math.pow(m.precision - mean.precision, 2)).sum / (n - 1)),
      recall = math.sqrt(metrics.map(m => math.pow(m.recall - mean.recall, 2)).sum / (n - 1)),
      accuracy = math.sqrt(metrics.map(m => math.pow(m.accuracy - mean.accuracy, 2)).sum / (n - 1))
    )
  }
  
  def saveCVResult(cvResult: CVResult, path: String): Unit = {
    import java.io.PrintWriter
    import java.io.File
    
    new File(path).getParentFile.mkdirs()
    
    val json = toJSON(cvResult)
    val writer = new PrintWriter(new File(path))
    try {
      writer.println(json)
    } finally writer.close()
    println(s"Saved CV results to $path")
  }
  
  private def toJSON(cv: CVResult): String = {
    val foldJsons = cv.folds.map { f =>
      "{" +
        "\"fold\":" + f.fold + "," +
        "\"seed\":" + f.seed + "," +
        "\"polarity\":" + fusionMetricsToJSON(f.polarityMetrics) + "," +
        "\"type\":" + fusionMetricsToJSON(f.typeMetrics) + "," +
        "\"binary\":{" + f.binaryMetrics.map { case (k, v) => "\"" + k.toString + "\":" + binaryMetricsToJSON(v) }.mkString(",") + "}" +
      "}"
    }.mkString(",")
    
    "{" +
      "\"folds\":[" + foldJsons + "]," +
      "\"polarityMean\":" + fusionMetricsToJSON(cv.polarityMean) + "," +
      "\"polarityStd\":" + fusionMetricsToJSON(cv.polarityStd) + "," +
      "\"typeMean\":" + fusionMetricsToJSON(cv.typeMean) + "," +
      "\"typeStd\":" + fusionMetricsToJSON(cv.typeStd) + "," +
      "\"binaryMean\":{" + cv.binaryMean.map { case (k, v) => "\"" + k.toString + "\":" + binaryMetricsToJSON(v) }.mkString(",") + "}," +
      "\"binaryStd\":{" + cv.binaryStd.map { case (k, v) => "\"" + k.toString + "\":" + binaryMetricsToJSON(v) }.mkString(",") + "}" +
    "}"
  }
  
  private def fusionMetricsToJSON(m: FusionMetrics): String = {
    "{" +
      "\"accuracy\":" + m.accuracy + "," +
      "\"f1Macro\":" + m.f1Macro + "," +
      "\"f1Weighted\":" + m.f1Weighted + "," +
      "\"precisionMacro\":" + m.precisionMacro + "," +
      "\"recallMacro\":" + m.recallMacro +
    "}"
  }
  
  private def binaryMetricsToJSON(m: RDBinaryMetrics): String = {
    "{" +
      "\"auc\":" + m.auc + "," +
      "\"f1\":" + m.f1 + "," +
      "\"precision\":" + m.precision + "," +
      "\"recall\":" + m.recall + "," +
      "\"accuracy\":" + m.accuracy +
    "}"
  }
  
  def main(args: Array[String]): Unit = {
    val sparkLocalDir = sys.env.getOrElse("SPARK_LOCAL_DIR", "/home/laviria/spark-tmp")
    val conf = new SparkConf()
      .setAppName("CrossValidatorPipeline")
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
    
    val spark = SparkSession.builder().config(conf).getOrCreate()
    val sc = spark.sparkContext
    
    implicit val implicitSpark: SparkSession = spark
    implicit val implicitSc: SparkContext = sc
    
    try {
      val dataPath = if (args.length > 0) args(0) else "data/Rest-Mex_2025_train.csv"
      val binaryDataPath = if (args.length > 1) args(1) else "data/binary_rdd"
      val modelOutputPath = if (args.length > 2) args(2) else "models_rdd"
      val sampleFraction = if (args.length > 3) args(3).toDouble else 1.0
      
      val config = PipelineConfig(
        dataPath = dataPath,
        binaryDataPath = binaryDataPath,
        modelOutputPath = modelOutputPath,
        sampleFraction = sampleFraction,
        cvFolds = 5,
        generateLearningCurves = true
      )
      
      val (cvResult, learningCurves) = run5FoldCVWithLearningCurves(config)
      
      saveCVResult(cvResult, "output/cv_results.json")
      LearningCurveGenerator.saveLearningCurves(learningCurves, "output/learning_curves.json")
      
      println("\n=== EXPERIMENT COMPLETED ===")
      println("Results saved to output/")
      
    } finally {
      spark.stop()
    }
  }
}