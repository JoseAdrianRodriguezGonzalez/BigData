package ml

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import org.apache.spark.ml.PipelineModel

object MainApp {

  case class AppConfig(
    dataPath: String = "data/Rest-Mex_2025_train.csv",
    outputPath: String = "info_data/results",
    featureExtractor: String = "tfidf",
    nGramN: Int = 2,
    word2VecDim: Int = 100,
    classifier: String = "naivebayes",    // "logistic", "mlp", "linearsvc", "naivebayes", "randomforest,
    balanceStrategy: String = "classweights", // "none", "classweights", "undersampling", "stratified"
    useCrossValidation: Boolean = false,
    cvFolds: Int = 5,
    trainRatio: Double = 0.7,
    valRatio: Double = 0.2,
    testRatio: Double = 0.1,
    seed: Long = 42L,
    maxIter: Int = 100,
    regParam: Double = 0.1,
    rfNumTrees: Int = 100,
    rfMaxDepth: Int = 10,
    mlpLayers: String = "",
    sampleFraction: Double = 1.0
  )

  def parseArgs(args: Array[String]): AppConfig = {
    val defaults = AppConfig()
    args.foldLeft(defaults) { (config, arg) =>
      arg.split("=") match {
        case Array(k, v) => k.toLowerCase match {
          case "datapath" => config.copy(dataPath = v)
          case "outputpath" => config.copy(outputPath = v)
          case "features" => config.copy(featureExtractor = v.toLowerCase)
          case "ngram" => config.copy(nGramN = v.toInt)
          case "w2vdim" => config.copy(word2VecDim = v.toInt)
          case "classifier" => config.copy(classifier = v.toLowerCase)
          case "balance" => config.copy(balanceStrategy = v.toLowerCase)
          case "cv" => config.copy(useCrossValidation = v.toBoolean)
          case "cvfolds" => config.copy(cvFolds = v.toInt)
          case "seed" => config.copy(seed = v.toLong)
          case "maxiter" => config.copy(maxIter = v.toInt)
          case "regparam" => config.copy(regParam = v.toDouble)
          case "rftrees" => config.copy(rfNumTrees = v.toInt)
          case "rfdepth" => config.copy(rfMaxDepth = v.toInt)
          case "mlplayers" => config.copy(mlpLayers = v)
          case "sample" | "samplefraction" => config.copy(sampleFraction = v.toDouble)
          case _ => config
        }
        case _ => config
      }
    }
  }

  def createSparkSession(appName: String = "RestMex-NLP-Pipeline"): SparkSession = {
    SparkSession.builder()
      .appName(appName)
      .master("local[*]")
      .config("spark.sql.adaptive.enabled", "true")
      .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
      .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
      .getOrCreate()
  }

  def enriquecerConCsv(dfBase: DataFrame, rutaCsv: String, spark: SparkSession): DataFrame = {
    if (new java.io.File(rutaCsv).exists()) {
      println(s"-> Uniendo características desde: $rutaCsv")
      val dfCsv = spark.read.option("header", "true").option("inferSchema", "true").csv(rutaCsv)
      
      // Columnas comunes que no queremos duplicar
      val redundantes = Seq("Title", "Review", "Polarity", "Town", "Region", "Type")
      val dfCsvLimpio = dfCsv.drop(redundantes: _*)
      
      dfBase.join(dfCsvLimpio, "id")
    } else {
      println(s"## Advertencia: No se encontró el archivo $rutaCsv")
      dfBase
    }
  }

  def loadData(spark: SparkSession, path: String, sampleFraction: Double = 1.0): DataFrame = {
    val schema = StructType(Seq(
      StructField("Title", StringType, nullable = true),
      StructField("Review", StringType, nullable = true),
      StructField("Polarity", DoubleType, nullable = false),
      StructField("Town", StringType, nullable = true),
      StructField("Region", StringType, nullable = true),
      StructField("Type", StringType, nullable = true)
    ))

    var df = spark.read
      .option("header", "true")
      .option("delimiter", ",")
      .option("quote", "\"")
      .option("escape", "\"")
      .option("multiLine", "true")
      .schema(schema)
      .csv(path)
      .na.drop(Seq("Title", "Review", "Polarity", "Type"))
      .filter(col("Polarity").between(1.0, 5.0))
      .filter(col("Type").isin("Restaurant", "Hotel", "Attractive"))

    if (sampleFraction < 1.0) {
      df = df.sample(withReplacement = false, fraction = sampleFraction, seed = 42L)
    }

    // 1. Asignar la columna 'id' que coincide con el ID de tus extracciones precalculadas
    df = df.withColumn("id", monotonically_increasing_id())

    // Agregar características adicionales desde el CSV externo
    // Se puede agrgar 1 o mas csv, pero es uno a la vez
    df = enriquecerConCsv(df, "info_data/sentiment/sentiment_features_cleaned.csv", spark)
    df = enriquecerConCsv(df, "info_data/feature_engineering/lexical_features_full.csv", spark)

    df
  }

  def buildFeatureConfig(config: AppConfig): Preprocessing.FeatureConfig = {
    val extractorType = config.featureExtractor.toLowerCase match {
      case "tfidf" => Preprocessing.TFIDF
      case "ngram" | "ngram_tfidf" => Preprocessing.NGRAM_TFIDF
      case "word2vec" | "w2v" => Preprocessing.WORD2VEC
      case _ => Preprocessing.TFIDF
    }

    Preprocessing.FeatureConfig(
      extractorType = extractorType,
      nGramN = config.nGramN,
      word2VecDim = config.word2VecDim
    )
  }

  def buildBalanceConfig(config: AppConfig): ImbalanceUtils.BalanceConfig = {
    val strategy = config.balanceStrategy.toLowerCase match {
      case "none" | "no" => ImbalanceUtils.NoBalancing
      case "classweights" | "weights" => ImbalanceUtils.ClassWeights
      case "undersampling" | "under" => ImbalanceUtils.RandomUndersampling
      case "stratified" | "composite" => ImbalanceUtils.StratifiedCompositeUndersampling
      case _ => ImbalanceUtils.ClassWeights
    }

    ImbalanceUtils.BalanceConfig(
      strategy = strategy,
      targetColumn = "label",
      stratumColumn = Some("Type_Polarity"),
      seed = config.seed
    )
  }

  def buildModelConfig(config: AppConfig): Models.ModelConfig = {
    val classifierType = config.classifier.toLowerCase match {
      case "logistic" | "lr" => Models.LogisticRegression
      case "mlp" | "multilayerperceptron" => Models.MLP
      case "linearsvc" | "svc" | "svm" => Models.LinearSVC
      case "naivebayes" | "nb" => Models.NaiveBayes
      case "randomforest" | "rf" => Models.RandomForest
      case _ => Models.LogisticRegression
    }

    val mlpUserLayers = if (config.mlpLayers.nonEmpty) {
      Some(config.mlpLayers.split(",").map(_.trim.toInt))
    } else {
      None
    }

    Models.ModelConfig(
      classifierType = classifierType,
      maxIter = config.maxIter,
      regParam = config.regParam,
      weightCol = if (config.balanceStrategy.toLowerCase == "classweights") Some("class_weight") else None,
      rfNumTrees = config.rfNumTrees,
      rfMaxDepth = config.rfMaxDepth,
      mlpMaxIter = config.maxIter,
      mlpUserLayers = mlpUserLayers
    )
  }

  def runPipeline(config: AppConfig): Unit = {
    val spark = createSparkSession()
    import spark.implicits._

    try {
      println(s"\n=== RestMex 2025 NLP Pipeline ===")
      println(s"Config: $config")

      val rawData = loadData(spark, config.dataPath, config.sampleFraction)
      println(s"Loaded ${rawData.count()} records")

      val featureConfig = buildFeatureConfig(config)
      val balanceConfig = buildBalanceConfig(config)
      val modelConfig = buildModelConfig(config)

      println(s"Feature Extractor: ${featureConfig.extractorType}")
      println(s"Balance Strategy: ${balanceConfig.strategy}")
      println(s"Classifier: ${modelConfig.classifierType}")

      // Step 1: RDD-based ingestion & text cleaning (native RDD map / filter)
      println("\n--- Step 1: RDD-based ingestion + text cleaning ---")
      val reviewRDD = Preprocessing.toReviewRecordRDD(rawData)
        .filter(Preprocessing.isValidReview)
      println(s"After RDD cleaning: ${reviewRDD.count()} records")

      // Boundary: RDD -> DataFrame before entering Spark ML feature transformers
      // (restore capitalized CSV column names expected by the ML stages)
      val cleanData = reviewRDD.toDF()
        .withColumnRenamed("title", "Title")
        .withColumnRenamed("review", "Review")
        .withColumnRenamed("reviewType", "Type")
        .withColumnRenamed("polarity", "Polarity")
      println(s"Clean DataFrame: ${cleanData.count()} records")

      // Label indexing (DataFrame ML) on ALL data
      println("\n--- Step 2: Label indexing (DataFrame ML) ---")
      val indexedData = Preprocessing.indexLabelsOnly(cleanData)

      // Step 3: RDD-based stratified split + balancing; balanced RDD -> DataFrame
      println("\n--- Step 3: RDD-based stratified split + balancing ---")
      val (trainBalanced, valData, testData) = BalancePipeline.runWithAnalysis(
        indexedData,
        balanceConfig,
        config.outputPath
      )

      println(s"Train: ${trainBalanced.count()}, Val: ${valData.count()}, Test: ${testData.count()}")

      // Step 3: Build and fit feature extraction pipeline on training data
      println("\n--- Step 3: Feature extraction pipeline ---")
      val featureStages = Preprocessing.buildFeaturePipelineStages(featureConfig)
      val featurePipeline = new org.apache.spark.ml.Pipeline().setStages(featureStages)
      val featurePipelineModel = featurePipeline.fit(trainBalanced)

      // Step 4: Infer input dimension from fitted feature pipeline
      val inputDim = Preprocessing.inferFeatureDim(featurePipelineModel, trainBalanced)
      println(s"Detected feature dimension: $inputDim")

      // Step 5: Build full pipeline with classifier using detected inputDim
      val startTime = System.currentTimeMillis()

      val model = if (config.useCrossValidation) {
        println(s"Running Cross-Validation with ${config.cvFolds} folds...")
        Models.crossValidate(featureStages, trainBalanced, modelConfig, inputDim, config.cvFolds, "f1", 4).bestModel.asInstanceOf[PipelineModel]
      } else {
        println("Training on full training set...")
        Models.train(featurePipelineModel, trainBalanced, modelConfig, inputDim)
      }

      val trainingTime = System.currentTimeMillis() - startTime
      println(f"Training completed in ${trainingTime / 1000.0}%.2f seconds")

      // Transform validation and test data through the same feature pipeline + classifier
      val valPredictions = Models.predict(model, valData)
      val testPredictions = Models.predict(model, testData)

      val valMetrics = Evaluator.evaluateDetailed(valPredictions)
      val testMetrics = Evaluator.evaluateDetailed(testPredictions)

      // RDD-based custom metrics cross-check: extract (prediction, target) pairs
      val valPredLabelsRDD = Evaluator.predictionAndLabelsRDD(valPredictions)
      val testPredLabelsRDD = Evaluator.predictionAndLabelsRDD(testPredictions)

      val valRDDMetrics = Evaluator.computeRDDBasedMetrics(valPredLabelsRDD)
      val testRDDMetrics = Evaluator.computeRDDBasedMetrics(testPredLabelsRDD)

      println("\n=== RDD-based Metrics Cross-Check (Validation) ===")
      println(f"Accuracy:      ${valRDDMetrics.getOrElse("accuracy", 0.0)}%.4f")
      println(f"F1 (macro):    ${valRDDMetrics.getOrElse("f1_macro", 0.0)}%.4f")
      println(f"F1 (weighted): ${valRDDMetrics.getOrElse("f1_weighted", 0.0)}%.4f")

      println("\n=== RDD-based Metrics Cross-Check (Test) ===")
      println(f"Accuracy:      ${testRDDMetrics.getOrElse("accuracy", 0.0)}%.4f")
      println(f"F1 (macro):    ${testRDDMetrics.getOrElse("f1_macro", 0.0)}%.4f")
      println(f"F1 (weighted): ${testRDDMetrics.getOrElse("f1_weighted", 0.0)}%.4f")

      println("\n=== Validation Metrics ===")
      Evaluator.printMetrics(valMetrics)

      println("\n=== Test Metrics ===")
      Evaluator.printMetrics(testMetrics)

      Evaluator.saveMetrics(valMetrics, config.outputPath, config.classifier, s"${config.featureExtractor}_val", spark)
      Evaluator.saveMetrics(testMetrics, config.outputPath, config.classifier, s"${config.featureExtractor}_test", spark)

      val experimentResult = ModelComparison.ExperimentResult(
        modelName = config.classifier,
        featureConfig = config.featureExtractor,
        balanceConfig = config.balanceStrategy,
        metrics = testMetrics,
        trainingTimeMs = trainingTime
      )
      ModelComparison.logExperiment(experimentResult, config.outputPath, spark)

      println(s"\nResults saved to: ${config.outputPath}")
      println("Pipeline completed successfully!")

    } catch {
      case e: Exception =>
        println(s"Error: ${e.getMessage}")
        e.printStackTrace()
    } finally {
      spark.stop()
    }
  }

  def runGridSearch(config: AppConfig): Unit = {
    val spark = createSparkSession()
    import spark.implicits._

    try {
      val rawData = loadData(spark, config.dataPath, config.sampleFraction)

      val featureExtractors = Seq("tfidf", "ngram", "word2vec")
      val classifiers = Seq("logistic", "mlp", "linearsvc", "naivebayes", "randomforest")
      val balanceStrategies = Seq("none", "classweights", "undersampling")

      var allResults: Seq[ModelComparison.ExperimentResult] = Seq.empty

      for {
        feat <- featureExtractors
        clf <- classifiers
        bal <- balanceStrategies
      } {
        val runConfig = config.copy(
          featureExtractor = feat,
          classifier = clf,
          balanceStrategy = bal,
          useCrossValidation = false
        )

        println(s"\n>>> Running: Features=$feat, Classifier=$clf, Balance=$bal")

        val featureConfig = buildFeatureConfig(runConfig)
        val balanceConfig = buildBalanceConfig(runConfig)
        val modelConfig = buildModelConfig(runConfig)

        // Step 1: RDD-based ingestion + cleaning + label indexing
        val cleanData = Preprocessing.toReviewRecordRDD(rawData)
          .filter(Preprocessing.isValidReview)
          .toDF()
          .withColumnRenamed("title", "Title")
          .withColumnRenamed("review", "Review")
          .withColumnRenamed("reviewType", "Type")
          .withColumnRenamed("polarity", "Polarity")
        val indexedData = Preprocessing.indexLabelsOnly(cleanData)

        // Step 2: Balance
        val (trainData, _, testData) = BalancePipeline.run(indexedData, balanceConfig)

        // Step 3: Build and fit feature extraction pipeline
        val featureStages = Preprocessing.buildFeaturePipelineStages(featureConfig)
        val featurePipeline = new org.apache.spark.ml.Pipeline().setStages(featureStages)
        val featurePipelineModel = featurePipeline.fit(trainData)

        // Step 4: Infer input dimension
        val inputDim = Preprocessing.inferFeatureDim(featurePipelineModel, trainData)
        println(s"  Detected feature dimension: $inputDim")

        val startTime = System.currentTimeMillis()
        val model = Models.train(featurePipelineModel, trainData, modelConfig, inputDim)
        val trainingTime = System.currentTimeMillis() - startTime

        val testPredictions = Models.predict(model, testData)
        val testMetrics = Evaluator.evaluateDetailed(testPredictions)

        val result = ModelComparison.ExperimentResult(
          modelName = clf,
          featureConfig = feat,
          balanceConfig = bal,
          metrics = testMetrics,
          trainingTimeMs = trainingTime
        )
        allResults = allResults :+ result

        Evaluator.saveMetrics(testMetrics, config.outputPath, clf, s"${feat}_${bal}", spark)
        ModelComparison.logExperiment(result, config.outputPath, spark)

        println(f"  F1-Weighted: ${testMetrics.f1Weighted}%.4f, Time: ${trainingTime / 1000.0}%.2fs")
      }

      val comparison = Evaluator.compareModels(allResults.map(r => (s"${r.modelName}_${r.featureConfig}_${r.balanceConfig}", r.metrics)), spark)
      comparison.show(false)
      comparison.write.mode("overwrite").option("header", "true").csv(s"${config.outputPath}/model_comparison.csv")

      val best = Evaluator.getBestModel(allResults.map(r => (s"${r.modelName}_${r.featureConfig}_${r.balanceConfig}", r.metrics)), "f1_weighted")
      best.foreach { case (name, metrics) =>
        println(s"\n>>> Best Model: $name (F1-Weighted: ${metrics.f1Weighted}%.4f)")
      }

    } catch {
      case e: Exception =>
        println(s"Error: ${e.getMessage}")
        e.printStackTrace()
    } finally {
      spark.stop()
    }
  }

  def main(args: Array[String]): Unit = {
    val config = parseArgs(args)

    if (args.contains("gridsearch") || args.contains("--gridsearch")) {
      runGridSearch(config)
    } else {
      runPipeline(config)
    }
  }
}
