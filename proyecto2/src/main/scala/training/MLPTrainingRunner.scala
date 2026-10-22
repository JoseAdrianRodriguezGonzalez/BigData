package training
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.rdd.RDD
import org.apache.spark.mllib.linalg.Vector
import ml.{Models, Evaluator}
import features.selection.TargetVariable
import features.FeatureEngineeringRunner
import DataDocuments.Document
import java.io.{File, PrintWriter}

object MLPTrainingRunner {
  case class ModelInputRow(
      id: Long,
      label: Double,
      features: org.apache.spark.ml.linalg.Vector,
      class_weight: Double
  )

  def persistPreds(df: DataFrame, target: String, modelName: String, splitName: String): Int = {
    val predDir = new File("info_data/training_results/predictions")
    predDir.mkdirs()
    val hasProb = df.columns.contains("probability")
    val colVector = if (hasProb) "probability" else "rawPrediction"
    val f = new File(predDir, s"${target}_${modelName}_${splitName}_predictions.csv")
    val pw = new PrintWriter(f, "UTF-8")
    var cnt = 0
    try {
      pw.println("id,label,vector_type,values")
      val iter = df.select("id", "label", colVector).toLocalIterator()
      while (iter.hasNext) {
        val row = iter.next()
        val id = row.getLong(0)
        val label = row.getDouble(1)
        val vec = row.getAs[org.apache.spark.ml.linalg.Vector](2)
        pw.println(s"$id,$label,$colVector,${vec.toArray.mkString(";")}")
        cnt += 1
      }
    } finally {
      pw.close()
    }
    println(s"Persistido $f con $cnt registros (esperado: ${if (splitName == "val") 41756 else 20775}).")
    cnt
  }

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("MLPTrainingRunner")
      .master("local[*]")
      .config("spark.driver.memory", "8g")
      .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    println("PARTE C.7: REENTRENAMIENTO SECUENCIAL DEL MLP EN MATRIZ COMPLETA (POLARITY Y TYPE)")

    try {
      val datasetPath = FeatureEngineeringRunner.resolveDatasetPath()
      val dfRaw = spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("multiLine", "true")
        .option("escape", "\"")
        .csv(datasetPath)

      val (rddWithId, schemaWithId) = FeatureEngineeringRunner.ensureDeterministicIdRDD(dfRaw.rdd, dfRaw.schema, spark)
      val (validDocsRDD, _, _, _) = DataPartitioning.parseAndFilterUniverse(rddWithId, schemaWithId)

      val (trainDocs, valDocs, testDocs) = DataPartitioning.stratifiedSplit702010(validDocsRDD, seed = 42L)
      println(s"Particiones -> Train: ${trainDocs.count()} | Val: ${valDocs.count()} | Test: ${testDocs.count()}")

      //constantes oficiales
      val trainNumRaw = FeaturePipelines.extractNumericalFeatures(trainDocs).cache()
      val valNumRaw = FeaturePipelines.extractNumericalFeatures(valDocs).cache()
      val testNumRaw = FeaturePipelines.extractNumericalFeatures(testDocs).cache()

      val numScaler = FeaturePipelines.ScaleModel.fit(trainNumRaw)
      val trainNum = numScaler.transformRDD(trainNumRaw).cache()
      val valNum = numScaler.transformRDD(valNumRaw).cache()
      val testNum = numScaler.transformRDD(testNumRaw).cache()

      //Sentimiento (15)
      val trainSentRaw = FeaturePipelines.extractSentimentFeatures(trainDocs).cache()
      val valSentRaw = FeaturePipelines.extractSentimentFeatures(valDocs).cache()
      val testSentRaw = FeaturePipelines.extractSentimentFeatures(testDocs).cache()

      val sentScaler = FeaturePipelines.ScaleModel.fit(trainSentRaw)
      val trainSent = sentScaler.transformRDD(trainSentRaw).cache()
      val valSent = sentScaler.transformRDD(valSentRaw).cache()
      val testSent = sentScaler.transformRDD(testSentRaw).cache()

      //Unigramas (K=2000)
      val trainUniTokens = FeaturePipelines.tokenizeUnigrams(trainDocs).cache()
      val valUniTokens = FeaturePipelines.tokenizeUnigrams(valDocs).cache()
      val testUniTokens = FeaturePipelines.tokenizeUnigrams(testDocs).cache()
      val uniModel = FeaturePipelines.SublinearTfIdfModel.fit(trainUniTokens, minFrequency = 5L)
      val trainUniTfidf = uniModel.computeTfidfRDD(trainUniTokens).cache()
      val valUniTfidf = uniModel.computeTfidfRDD(valUniTokens).cache()
      val testUniTfidf = uniModel.computeTfidfRDD(testUniTokens).cache()
      val trainUniBinary = uniModel.computeBinaryRDD(trainUniTokens).cache()

      //Bigramas (K=2000)
      val trainBiTokens = FeaturePipelines.tokenizeBigrams(trainDocs).cache()
      val valBiTokens = FeaturePipelines.tokenizeBigrams(valDocs).cache()
      val testBiTokens = FeaturePipelines.tokenizeBigrams(testDocs).cache()
      val biModel = FeaturePipelines.SublinearTfIdfModel.fit(trainBiTokens, minFrequency = 5L)
      val trainBiTfidf = biModel.computeTfidfRDD(trainBiTokens).cache()
      val valBiTfidf = biModel.computeTfidfRDD(valBiTokens).cache()
      val testBiTfidf = biModel.computeTfidfRDD(testBiTokens).cache()
      val trainBiBinary = biModel.computeBinaryRDD(trainBiTokens).cache()

      def toDf(rdd: RDD[(Long, Double, Vector)], weights: Map[Double, Double]): DataFrame = {
        val bWeights = spark.sparkContext.broadcast(weights)
        spark.createDataFrame(
          rdd.map { case (id, label, vec) =>
            ModelInputRow(id, label, vec.asML, bWeights.value.getOrElse(label, 1.0))
          }
        ).cache()
      }

      val targets = Seq(
        (TargetVariable.Polarity, "Polarity", 5),
        (TargetVariable.DocumentType, "Type", 3)
      )

      for ((target, targetName, numClasses) <- targets) {
        println(s"\nMLP PARA: $targetName")

        val chiUni = FeaturePipelines.fitChiSquareSelector(trainUniBinary, trainDocs, target, uniModel.vocabData, 2000)
        val trUni = FeaturePipelines.applySelection(trainUniTfidf, chiUni).cache()
        val vUni = FeaturePipelines.applySelection(valUniTfidf, chiUni).cache()
        val teUni = FeaturePipelines.applySelection(testUniTfidf, chiUni).cache()

        val chiBi = FeaturePipelines.fitChiSquareSelector(trainBiBinary, trainDocs, target, biModel.vocabData, 2000)
        val trBi = FeaturePipelines.applySelection(trainBiTfidf, chiBi).cache()
        val vBi = FeaturePipelines.applySelection(valBiTfidf, chiBi).cache()
        val teBi = FeaturePipelines.applySelection(testBiTfidf, chiBi).cache()

        val assembler = new DatasetAssembler(
          familiesData = Map(
            FeatureFamily.Numerical -> PartitionFeatureData(trainNum, valNum, testNum, 19),
            FeatureFamily.Sentiment -> PartitionFeatureData(trainSent, valSent, testSent, 15),
            FeatureFamily.Unigrams -> PartitionFeatureData(trUni, vUni, teUni, chiUni.outputDimension),
            FeatureFamily.Bigrams -> PartitionFeatureData(trBi, vBi, teBi, chiBi.outputDimension)
          ),
          trainDocs = trainDocs,
          valDocs = valDocs,
          testDocs = testDocs
        )

        val dsAll = assembler.assemble(target, FeatureFamily.All)
        val dimReal = dsAll.dimension

        val trainDf = toDf(dsAll.train, dsAll.classWeights)
        val valDf = toDf(dsAll.validation, dsAll.classWeights)
        val testDf = toDf(dsAll.test, dsAll.classWeights)

        val layers = Array(dimReal, 100, 50, numClasses)
        println(s"Configurando MLP: inputDim=$dimReal, layers=${layers.mkString("[", ", ", "]")}, maxIter=100, stepSize=0.03, blockSize=128")

        val mlpConfig = Models.ModelConfig(
          classifierType = Models.MLP,
          mlpUserLayers = Some(layers),
          mlpMaxIter = 100,
          mlpStepSize = 0.03,
          mlpBlockSize = 128,
          mlpSeed = 42L,
          weightCol = None
        )

        val mlpEstimator = Models.buildMLP(mlpConfig, dimReal)

        val t0 = System.currentTimeMillis()
        println(s"Iniciando ajuste de MLP para $targetName...")
        val mlpModel = mlpEstimator.fit(trainDf)
        val trainTimeSec = (System.currentTimeMillis() - t0) / 1000.0
        println(s"Entrenamiento completado en ${trainTimeSec}s.")

        // Inferencia y métricas en validación
        val valPredDf = mlpModel.transform(valDf).cache()
        val valMetrics = Evaluator.evaluateDetailed(valPredDf)
        println(s"[$targetName MLP] VAL: F1 Macro = ${valMetrics.f1Macro}, Accuracy = ${valMetrics.accuracy}")

        // Inferencia y métricas en prueba
        val testPredDf = mlpModel.transform(testDf).cache()
        val testMetrics = Evaluator.evaluateDetailed(testPredDf)
        println(s"[$targetName MLP] TEST: F1 Macro = ${testMetrics.f1Macro}, Accuracy = ${testMetrics.accuracy}")

        // Guardar métricas detalladas en info_data/training_results
        val outputDir = "info_data/training_results"
        Evaluator.saveMetrics(valMetrics, outputDir, s"${targetName}_MLP", "val", spark)
        Evaluator.saveMetrics(testMetrics, outputDir, s"${targetName}_MLP", "test", spark)

        // Persistir predicciones
        val valCount = persistPreds(valPredDf, targetName, "MLP", "val")
        val testCount = persistPreds(testPredDf, targetName, "MLP", "test")

        println(s"RESULTADO FINAL $targetName MLP:")
        println(s"  Tiempo: ${trainTimeSec}s")
        println(s"  Val F1 Macro: ${valMetrics.f1Macro} | Val Acc: ${valMetrics.accuracy} | Filas: $valCount")
        println(s"  Test F1 Macro: ${testMetrics.f1Macro} | Test Acc: ${testMetrics.accuracy} | Filas: $testCount")

        valPredDf.unpersist()
        testPredDf.unpersist()
        trainDf.unpersist()
        valDf.unpersist()
        testDf.unpersist()
        trUni.unpersist()
        vUni.unpersist()
        teUni.unpersist()
        trBi.unpersist()
        vBi.unpersist()
        teBi.unpersist()
      }
    } finally {
      spark.stop()
    }
  }
}
