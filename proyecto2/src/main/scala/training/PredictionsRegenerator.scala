package training
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.rdd.RDD
import org.apache.spark.mllib.linalg.Vector
import ml.{Models, Evaluator}
import features.selection.TargetVariable
import features.FeatureEngineeringRunner
import DataDocuments.Document
import java.io.{File, PrintWriter}

object PredictionsRegenerator {
  case class ModelInputRow(
      id: Long,
      label: Double,
      features: org.apache.spark.ml.linalg.Vector,
      class_weight: Double
  )

  def persistPreds(df: DataFrame, target: String, modelName: String, splitName: String): Unit = {
    val predDir = new File("info_data/training_results/predictions")
    predDir.mkdirs()
    val hasProb = df.columns.contains("probability")
    val colVector = if (hasProb) "probability" else "rawPrediction"
    val f = new File(predDir, s"${target}_${modelName}_${splitName}_predictions.csv")
    val pw = new PrintWriter(f, "UTF-8")
    try {
      pw.println("id,label,vector_type,values")
      val iter = df.select("id", "label", colVector).toLocalIterator()
      var cnt = 0
      while (iter.hasNext) {
        val row = iter.next()
        val id = row.getLong(0)
        val label = row.getDouble(1)
        val vec = row.getAs[org.apache.spark.ml.linalg.Vector](2)
        pw.println(s"$id,$label,$colVector,${vec.toArray.mkString(";")}")
        cnt += 1
      }
      println(s"Persistido $f con $cnt registros.")
    } finally {
      pw.close()
    }
  }

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("PredictionsRegenerator")
      .master("local[*]")
      .config("spark.driver.memory", "8g")
      .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    println("PARTE C.6: REGENERACIÓN DE PREDICCIONES PERSISTIDAS (K=2000, CONSTANTES ESTRUCTURALES OFICIALES)")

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

      //Sentimiento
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

      for (target <- Seq(TargetVariable.Polarity, TargetVariable.DocumentType)) {
        val targetName = target match {
          case TargetVariable.Polarity => "Polarity"
          case TargetVariable.DocumentType => "Type"
        }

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

        val noNegFamilies: Set[FeatureFamily] = Set(FeatureFamily.Numerical, FeatureFamily.Unigrams, FeatureFamily.Bigrams)
        val dsAll = assembler.assemble(target, FeatureFamily.All)
        val dsNoNeg = assembler.assemble(target, noNegFamilies)

        val dimAll = dsAll.dimension
        val dimNoNeg = dsNoNeg.dimension

        val trainAllDf = toDf(dsAll.train, dsAll.classWeights)
        val valAllDf = toDf(dsAll.validation, dsAll.classWeights)
        val testAllDf = toDf(dsAll.test, dsAll.classWeights)

        val trainNoNegDf = toDf(dsNoNeg.train, dsNoNeg.classWeights)
        val valNoNegDf = toDf(dsNoNeg.validation, dsNoNeg.classWeights)
        val testNoNegDf = toDf(dsNoNeg.test, dsNoNeg.classWeights)

        //LogisticRegression
        val (lrReg, lrEn) = if (target == TargetVariable.Polarity) (0.1, 0.0) else (0.01, 0.0)
        println(s"Entrenando LogisticRegression ($targetName, regParam=$lrReg, elasticNetParam=$lrEn)")
        val lrCfg = Models.ModelConfig(
          classifierType = Models.LogisticRegression,
          regParam = lrReg,
          elasticNetParam = lrEn,
          weightCol = Some("class_weight")
        )
        val lrEstimator = Models.buildLogisticRegression(lrCfg)
        val lrModel = lrEstimator.fit(trainAllDf)
        val lrValPred = lrModel.transform(valAllDf)
        val lrTestPred = lrModel.transform(testAllDf)
        persistPreds(lrValPred, targetName, "LogisticRegression", "val")
        persistPreds(lrTestPred, targetName, "LogisticRegression", "test")

        //LinearSVC
        println(s"Entrenando LinearSVC ($targetName, svcRegParam=0.01, con pesos)")
        val svcCfg = Models.ModelConfig(
          classifierType = Models.LinearSVC,
          svcRegParam = 0.01,
          weightCol = Some("class_weight")
        )
        val svcEstimator = Models.buildOneVsRest(svcCfg, dimAll)
        svcCfg.weightCol.foreach(svcEstimator.setWeightCol)
        val svcModel = svcEstimator.fit(trainAllDf)
        val svcValPred = svcModel.transform(valAllDf)
        val svcTestPred = svcModel.transform(testAllDf)
        persistPreds(svcValPred, targetName, "LinearSVC", "val")
        persistPreds(svcTestPred, targetName, "LinearSVC", "test")

        //NaiveBayes
        val nbSm = if (target == TargetVariable.Polarity) 10.0 else 0.1
        println(s"Entrenando NaiveBayes ($targetName, nbSmoothing=$nbSm, sin negativos)")
        val nbCfg = Models.ModelConfig(
          classifierType = Models.NaiveBayes,
          nbSmoothing = nbSm,
          weightCol = None
        )
        val nbEstimator = Models.buildNaiveBayes(nbCfg)
        val nbModel = nbEstimator.fit(trainNoNegDf)
        val nbValPred = nbModel.transform(valNoNegDf)
        val nbTestPred = nbModel.transform(testNoNegDf)
        persistPreds(nbValPred, targetName, "NaiveBayes", "val")
        persistPreds(nbTestPred, targetName, "NaiveBayes", "test")

        //RandomForest
        println(s"Entrenando RandomForest con pesos ($targetName, 100 árboles, maxDepth=10)")
        val rfCfg = Models.ModelConfig(
          classifierType = Models.RandomForest,
          rfNumTrees = 100,
          rfMaxDepth = 10,
          weightCol = Some("class_weight")
        )
        val rfEstimator = Models.buildRandomForest(rfCfg)
        rfEstimator.setWeightCol("class_weight") // Desviación declarada
        val rfModel = rfEstimator.fit(trainAllDf)
        val rfValPred = rfModel.transform(valAllDf)
        val rfTestPred = rfModel.transform(testAllDf)
        persistPreds(rfValPred, targetName, "RandomForest_Weighted", "val")
        persistPreds(rfTestPred, targetName, "RandomForest_Weighted", "test")
        persistPreds(rfValPred, targetName, "RandomForest", "val")
        persistPreds(rfTestPred, targetName, "RandomForest", "test")

        trainAllDf.unpersist()
        valAllDf.unpersist()
        testAllDf.unpersist()
        trainNoNegDf.unpersist()
        valNoNegDf.unpersist()
        testNoNegDf.unpersist()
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
