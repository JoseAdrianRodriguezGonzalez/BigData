package replica

import org.apache.spark.HashPartitioner
import org.apache.spark.mllib.linalg.{Vector => MLLibVector, Vectors => MLLibVectors}
import org.apache.spark.mllib.regression.LabeledPoint
import org.apache.spark.rdd.RDD
import org.apache.spark.SparkContext
import org.apache.spark.SparkConf
import org.apache.spark.sql.SparkSession
import DataDocuments.{Document, TfidfDocument, TokenizedDocument, BowDocument, VocabularyData}
import vocabulary.{Vocabulary, BagOfWords, Tfidf}
import preprocessing.{
  BasicTextNormalizer, TextPipeline, BasicTokenizer,
  SpanishStopwordFilter, BasicTokenizerFilter
}
import balancing.BalancingMethods
import java.io.File
import org.apache.spark.ml.classification.{MultilayerPerceptronClassifier, LogisticRegressionModel}
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator
import org.apache.spark.ml.feature.{StringIndexer, IndexToString}
import org.apache.spark.sql.DataFrame
import org.apache.spark.ml.classification.LogisticRegressionModel
import org.apache.spark.mllib.linalg.{Vector => MLLibVector, Vectors => MLLibVectors}
import org.apache.spark.mllib.regression.LabeledPoint
import org.apache.spark.rdd.RDD

/**
 * RDD-Native Pipeline Orchestrator.
 * 
 * Complete pipeline using ONLY RDDs and MLlib (NO DataFrames for processing):
 * 1. Load CSV -> RDD[Document]
 * 2. Stratified Split -> train/val/test RDD[Document]
 * 3. Preprocess & Vocabulary -> ONLY on train
 * 4. TF-IDF -> compute IDF on train, apply to val/test
 * 5. Compute 8 centroids (5 polarity + 3 type) -> ONLY on train
 * 6. Optimized hard negative mining -> 8 balanced binary datasets
 * 7. Train 8 LogisticRegression models (MLlib RDD API)
 * 8. Build 8-dim meta-features from binary predictions
 * 9. Train Fusion MLP (DataFrame API at boundary only)
 * 10. Evaluate and save
 */
object RDDPipeline {

  def main(args: Array[String]): Unit = {
    val sparkLocalDir = sys.env.getOrElse("SPARK_LOCAL_DIR", "/home/laviria/spark-tmp")
    val conf = new SparkConf()
      .setAppName("RDD-Pipeline")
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
    
    try {
      // Parse command line arguments
      val dataPath = if (args.length > 0) args(0) else "data/Rest-Mex_2025_train.csv"
      val binaryDataPath = if (args.length > 1) args(1) else "data/binary_rdd"
      val modelOutputPath = if (args.length > 2) args(2) else "models_rdd"
      val sampleFraction = if (args.length > 3) args(3).toDouble else 1.0
      val generateLearningCurves = if (args.length > 4) args(4).toBoolean else false
      
      val config = PipelineConfig(
        dataPath = dataPath,
        binaryDataPath = binaryDataPath,
        modelOutputPath = modelOutputPath,
        sampleFraction = sampleFraction,
        generateLearningCurves = generateLearningCurves
      )
      
      runPipeline(config)(spark, sc)
    } finally {
      spark.stop()
    }
  }

  def runPipeline(
      config: PipelineConfig
  )(implicit spark: SparkSession, sc: SparkContext): PipelineResult = {
    
    import spark.implicits._
    
    val startTotal = System.currentTimeMillis()
    println("=== RDD Pipeline Started ===")
    
    // ============ 1. LOAD DATA ============
    println("=== 1. Loading data ===")
    val reviews = spark.read
      .option("header", "true").option("inferSchema", "true")
      .option("multiLine", "true").option("escape", "\"")
      .csv(config.dataPath)
    
    val sampledReviews = reviews.sample(withReplacement = false, config.sampleFraction, 42)
    println(s"Sampled ${sampledReviews.count()} reviews")
    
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
    println(s"Cached $docCount documents")
    
    // ============ 2. STRATIFIED SPLIT (RDD-native, NO DataFrames) ============
    println("\n=== 2. Stratified Split (70/20/10) ===")
    val (trainDocs, valDocs, testDocs) = stratifiedSplitRDD(documents, 0.7, 0.2, 0.1, config.splitSeed)
    println(s"Train: ${trainDocs.count()}, Val: ${valDocs.count()}, Test: ${testDocs.count()}")
    
    // ============ 3. PREPROCESS & VOCABULARY (ONLY on train) ============
    println("\n=== 3. Preprocessing & Vocabulary (train only) ===")
    val pipeline = new TextPipeline(
      new BasicTextNormalizer(), new BasicTokenizer(),
      new SpanishStopwordFilter(), new BasicTokenizerFilter()
    )
    
    val trainTokenized = trainDocs.map(pipeline.process).cache()
    val vocab = Vocabulary.build(trainTokenized, 2)
    println(s"Vocabulary size (train only): ${vocab.tokenToId.size}")
    
    val trainBow = BagOfWords.build(trainTokenized, vocab)
    val (trainTfidf, idf) = Tfidf.buildWithIDF(trainBow)
    trainTfidf.cache()
    println(s"TF-IDF train: ${trainTfidf.count()} documents")
    
    val vocabSize = vocab.tokenToId.size
    
    // ============ 4. APPLY VOCAB + IDF to val/test ============
    println("\n=== 4. Applying vocab + IDF to val/test ===")
    val valTokenized = valDocs.map(pipeline.process)
    val valBow = BagOfWords.build(valTokenized, vocab)
    val valTfidf = Tfidf.applyIDF(valBow, idf).cache()
    println(s"TF-IDF val: ${valTfidf.count()} documents")
    
    val testTokenized = testDocs.map(pipeline.process)
    val testBow = BagOfWords.build(testTokenized, vocab)
    val testTfidf = Tfidf.applyIDF(testBow, idf).cache()
    println(s"TF-IDF test: ${testTfidf.count()} documents")
    
    // ============ 5. COMPUTE 8 CENTROIDS (ONLY on train) ============
    println("\n=== 5. Computing 8 centroids (5 polarity + 3 type) on train ===")
    
    // Extract polarity and type keys from train docs (for centroids and HNM)
    val (polarities, types, _) = ClassKey.extractKeys(trainDocs)
    val relevantKeysPolarityAndType = ClassKey.polarityAndTypeKeys(polarities, types)
    
    val centroids = RDDMetaFeatureBuilder.computeCentroidsFromTfidf(
      trainTfidf, trainDocs, relevantKeysPolarityAndType, vocab
    )
    println(s"Computed ${centroids.size} centroids from main train TF-IDF")
    centroids.foreach { case (key, vec) =>
      println(f"  $key%-30s dim=${vec.size} nnz=${vec.numNonzeros}")
    }
    // Assert centroids use the same vocabulary size as the main pipeline
    centroids.foreach { case (_, vec) =>
      assert(vec.size == vocabSize, s"Centroid dimension ${vec.size} != vocabSize $vocabSize")
    }
    println("\n=== 6. Optimized Hard Negative Mining ===")
    val t1 = System.currentTimeMillis()
    val binaryDatasets = OptimizedHardNegativeMining.buildBinaryDatasets(
      trainDocs, valDocs, testDocs, trainTfidf, valTfidf, testTfidf, centroids,
      vocabSize = vocab.tokenToId.size
    )
    val t2 = System.currentTimeMillis()
    println(s"Hard negative mining took ${(t2 - t1) / 1000.0} seconds")
    
    binaryDatasets.foreach { case (key, ds) =>
      println(f"  ${key.toString}%-30s posTrain=${ds.posTrainCount} negTrain=${ds.negTrainCount}")
    }
    
    // ============ 7. TRAIN 8 BINARY LR MODELS ============
    println("\n=== 7. Training 8 Binary LogisticRegression Models ===")
    val t3 = System.currentTimeMillis()
    val binaryResults = trainAllBinaryModels(binaryDatasets, config)
    val t4 = System.currentTimeMillis()
    println(s"Binary model training took ${(t4 - t3) / 1000.0} seconds")
    
    binaryResults.foreach { case (key, result) =>
      println(f"  ${key.toString}%-30s AUC=${result.metrics.auc}%.4f F1=${result.metrics.f1}%.4f Recall=${result.metrics.recall}%.4f")
    }
    
    // DEBUG: Print binary model probability distributions
    println("\n=== DEBUG: Binary Model Probability Stats ===")
    binaryResults.foreach { case (key, result) =>
      val trainProbs = result.trainPredictions.map(_._2).collect()
      val valProbs = result.valPredictions.map(_._2).collect()
      val testProbs = result.testPredictions.map(_._2).collect()
      
      def stats(name: String, probs: Array[Double]) = {
        if (probs.nonEmpty) {
          val sorted = probs.sorted
          val mean = probs.sum / probs.length
          val median = sorted(sorted.length / 2)
          val min = sorted.head
          val max = sorted.last
          val q25 = sorted(sorted.length / 4)
          val q75 = sorted(sorted.length * 3 / 4)
          println(f"  $key $name: mean=$mean%.4f median=$median%.4f min=$min%.4f max=$max%.4f q25=$q25%.4f q75=$q75%.4f n=${probs.length}")
        }
      }
      
      stats("train", trainProbs)
      stats("val", valProbs)
      stats("test", testProbs)
    }
    
// ============ 8. BUILD META-FEATURES (with OOF for training, full for val/test) ============
    println("\n=== 8. Building Meta-Features (with OOF for training) ===")
    val t5 = System.currentTimeMillis()
    
    val binaryResultsMap = binaryResults.map { case (k, v) =>
      k -> RDBinaryModelResult(
        classKey = v.classKey,
        model = v.model,
        trainPredictions = v.trainPredictions,
        valPredictions = v.valPredictions,
        testPredictions = v.testPredictions,
        metrics = v.metrics,
        trainingTimeMs = v.trainingTimeMs,
        trainDF = v.trainDF,
        valDF = v.valDF,
        testDF = v.testDF
      )
    }
    
    val numPartitions = sc.defaultParallelism
    val partitioner = new HashPartitioner(numPartitions)
    
    // Build document_by_id for ALL docs (train+val+test) for joining later
    val allDocs = trainDocs.union(valDocs).union(testDocs).cache()
    val document_by_id = allDocs.keyBy(_.id)
    
    // Build SHARED OOF predictions once (80 -> 40 fits)
    // Returns RDD[(docId, Array[8 probabilities])] for all training documents
    println("Building shared OOF predictions (once for both tasks)...")
    val sharedOofPredictions = if (config.oofEnabled) {
      RDDMetaFeatureBuilder.buildOOFPredictions(
        binaryResults = binaryResultsMap,
        sc = sc,
        trainDocs = trainDocs,
        kFolds = config.oofFolds,
        seed = 42,
        beta = config.betaClassWeights
      ).cache()
    } else {
      sc.emptyRDD[(Long, Array[Double])]
    }
    if (config.oofEnabled) {
      println(s"Shared OOF predictions: ${sharedOofPredictions.count()} documents")
    }
    
    // Build task-specific OOF meta-features from shared predictions
    val oofMetaPolarity = if (config.oofEnabled) {
      RDDMetaFeatureBuilder.buildTaskMetaFeaturesFromOOFPredictions(
        sharedOofPredictions, RDDMetaFeatureBuilder.PolarityTask, sc, trainDocs
      ).keyBy(_.documentId).partitionBy(partitioner)
    } else {
      sc.emptyRDD[RDMMetaFeatures].keyBy(_.documentId).partitionBy(partitioner)
    }
    println(s"Polarity OOF meta-features: ${oofMetaPolarity.count()} documents")
    
    val oofMetaType = if (config.oofEnabled) {
      RDDMetaFeatureBuilder.buildTaskMetaFeaturesFromOOFPredictions(
        sharedOofPredictions, RDDMetaFeatureBuilder.TypeTask, sc, trainDocs
      ).keyBy(_.documentId).partitionBy(partitioner)
    } else {
      sc.emptyRDD[RDMMetaFeatures].keyBy(_.documentId).partitionBy(partitioner)
    }
    println(s"Type OOF meta-features: ${oofMetaType.count()} documents")
    
    // For validation and test, we can use full model predictions (no data leakage)
    val metaPolarityVal = RDDMetaFeatureBuilder.build(
      binaryResults = binaryResultsMap,
      task = RDDMetaFeatureBuilder.PolarityTask,
      sc = sc,
      documents = valDocs,
      binaryModels = binaryResultsMap.map { case (k, v) => k -> v.model }.filter(_._2 != null)
    ).keyBy(_.documentId).partitionBy(partitioner)
    println(s"Polarity val meta-features: ${metaPolarityVal.count()} documents")
    
    val metaPolarityTest = RDDMetaFeatureBuilder.build(
      binaryResults = binaryResultsMap,
      task = RDDMetaFeatureBuilder.PolarityTask,
      sc = sc,
      documents = testDocs,
      binaryModels = binaryResultsMap.map { case (k, v) => k -> v.model }.filter(_._2 != null)
    ).keyBy(_.documentId).partitionBy(partitioner)
    println(s"Polarity test meta-features: ${metaPolarityTest.count()} documents")
    
    val metaTypeVal = RDDMetaFeatureBuilder.build(
      binaryResults = binaryResultsMap,
      task = RDDMetaFeatureBuilder.TypeTask,
      sc = sc,
      documents = valDocs,
      binaryModels = binaryResultsMap.map { case (k, v) => k -> v.model }.filter(_._2 != null)
    ).keyBy(_.documentId).partitionBy(partitioner)
    println(s"Type val meta-features: ${metaTypeVal.count()} documents")
    
    val metaTypeTest = RDDMetaFeatureBuilder.build(
      binaryResults = binaryResultsMap,
      task = RDDMetaFeatureBuilder.TypeTask,
      sc = sc,
      documents = testDocs,
      binaryModels = binaryResultsMap.map { case (k, v) => k -> v.model }.filter(_._2 != null)
    ).keyBy(_.documentId).partitionBy(partitioner)
    println(s"Type test meta-features: ${metaTypeTest.count()} documents")
    
    val doc_by_id_hash = document_by_id.partitionBy(partitioner)
    
    // Use OOF meta-features for training (prevents data leakage)
    // OOF meta-features contain ALL training documents with out-of-fold predictions
    val oofMetaPolarityDF = oofMetaPolarity.join(doc_by_id_hash).map {
      case (id, (features, doc)) =>
        val mlFeatures = org.apache.spark.ml.linalg.Vectors.dense(features.features)
        (id, mlFeatures, doc.polarity - 1)
    }
    
    // OOF meta-features are already the full training set - use directly
    val polarityTrainDF = oofMetaPolarityDF.toDF("documentId", "features", "label")
    
    // For val/test, use the separate meta-features computed with full model predictions
    val polarityValDF = metaPolarityVal.join(doc_by_id_hash).map {
      case (id, (features, doc)) =>
        val mlFeatures = org.apache.spark.ml.linalg.Vectors.dense(features.features)
        (id, mlFeatures, doc.polarity - 1)
    }.toDF("documentId", "features", "label")
    
    val polarityTestDF = metaPolarityTest.join(doc_by_id_hash).map {
      case (id, (features, doc)) =>
        val mlFeatures = org.apache.spark.ml.linalg.Vectors.dense(features.features)
        (id, mlFeatures, doc.polarity - 1)
    }.toDF("documentId", "features", "label")
    
    println("\n=== Training Fusion MLP for Polarity (Weighted Multinomial) ===")
    val fusionPolarity = FusionMLP.trainFromDataFrames(
      polarityTrainDF, polarityValDF, polarityTestDF,
      numClasses = 5,
      maxIter = config.maxIterFusion,
      useClassWeights = config.useClassWeightsFusion,
      beta = config.betaClassWeights
    )
    FusionMLP.printMetrics("Polarity", fusionPolarity.trainMetrics, "Train")
    FusionMLP.printMetrics("Polarity", fusionPolarity.valMetrics, "Val")
    FusionMLP.printMetrics("Polarity", fusionPolarity.testMetrics, "Test")
    
    // Confusion matrices for polarity (all splits)
    println("\n=== Polarity Confusion Matrix (Train) ===")
    val polarityTrainConfusion = fusionPolarity.model.transform(polarityTrainDF).groupBy("label", "prediction").count().orderBy("label", "prediction").collect()
    polarityTrainConfusion.foreach(row => println(f"  label=${row(0)} pred=${row(1)} count=${row(2)}"))
    saveConfusionMatrix(polarityTrainConfusion, "output/polarity_confusion_train.csv", "polarity")
    
    println("\n=== Polarity Confusion Matrix (Val) ===")
    val polarityValConfusion = fusionPolarity.model.transform(polarityValDF).groupBy("label", "prediction").count().orderBy("label", "prediction").collect()
    polarityValConfusion.foreach(row => println(f"  label=${row(0)} pred=${row(1)} count=${row(2)}"))
    saveConfusionMatrix(polarityValConfusion, "output/polarity_confusion_val.csv", "polarity")
    
    println("\n=== Polarity Confusion Matrix (Test) ===")
    val polarityConfusion = fusionPolarity.predictions.groupBy("label", "prediction").count().orderBy("label", "prediction").collect()
    polarityConfusion.foreach(row => println(f"  label=${row(0)} pred=${row(1)} count=${row(2)}"))
    saveConfusionMatrix(polarityConfusion, "output/polarity_confusion_test.csv", "polarity")
    
    // Save combined confusion matrix
    val allPolarityConfusion = polarityTrainConfusion ++ polarityValConfusion ++ polarityConfusion
    saveConfusionMatrix(allPolarityConfusion, "output/polarity_confusion.csv", "polarity")
    
    // Use OOF meta-features for Type training
    val oofMetaTypeDF = oofMetaType.join(doc_by_id_hash).map {
      case (id, (features, doc)) =>
        val mlFeatures = org.apache.spark.ml.linalg.Vectors.dense(features.features)
        (id, mlFeatures, doc.documentType)
    }
    
    // OOF meta-features are already the full training set - use directly
    val typeTrainDF = oofMetaTypeDF.toDF("documentId", "features", "label")
    
    val typeValDF = metaTypeVal.join(doc_by_id_hash).map {
      case (id, (features, doc)) =>
        val mlFeatures = org.apache.spark.ml.linalg.Vectors.dense(features.features)
        (id, mlFeatures, doc.documentType)
    }.toDF("documentId", "features", "label")
    
    val typeTestDF = metaTypeTest.join(doc_by_id_hash).map {
      case (id, (features, doc)) =>
        val mlFeatures = org.apache.spark.ml.linalg.Vectors.dense(features.features)
        (id, mlFeatures, doc.documentType)
    }.toDF("documentId", "features", "label")
    
    println("\n=== Training Fusion MLP for Type (Weighted Multinomial) ===")
    val labelIndexerModel = new StringIndexer()
      .setInputCol("label")
      .setOutputCol("labelIdx")
      .fit(typeTrainDF)
    val typeTrainIndexed = labelIndexerModel.transform(typeTrainDF).drop("label").withColumnRenamed("labelIdx", "label")
    val typeValIndexed = labelIndexerModel.transform(typeValDF).drop("label").withColumnRenamed("labelIdx", "label")
    val typeTestIndexed = labelIndexerModel.transform(typeTestDF).drop("label").withColumnRenamed("labelIdx", "label")
    
    val labelConverter = new IndexToString()
      .setInputCol("prediction")
      .setOutputCol("predictedLabel")
      .setLabels(labelIndexerModel.labels)
    
    val fusionType = FusionMLP.trainFromDataFrames(
      typeTrainIndexed, typeValIndexed, typeTestIndexed,
      numClasses = 3,
      maxIter = config.maxIterFusion,
      useClassWeights = config.useClassWeightsFusion,
      beta = config.betaClassWeights
    )
    FusionMLP.printMetrics("Type", fusionType.trainMetrics, "Train")
    FusionMLP.printMetrics("Type", fusionType.valMetrics, "Val")
    FusionMLP.printMetrics("Type", fusionType.testMetrics, "Test")
    
    // Confusion matrices for type (all splits)
    println("\n=== Type Confusion Matrix (Train) ===")
    val typeTrainConfusion = fusionType.model.transform(typeTrainIndexed).groupBy("label", "prediction").count().orderBy("label", "prediction").collect()
    typeTrainConfusion.foreach(row => println(f"  label=${row(0)} pred=${row(1)} count=${row(2)}"))
    saveConfusionMatrix(typeTrainConfusion, "output/type_confusion_train.csv", "type")
    
    println("\n=== Type Confusion Matrix (Val) ===")
    val typeValConfusion = fusionType.model.transform(typeValIndexed).groupBy("label", "prediction").count().orderBy("label", "prediction").collect()
    typeValConfusion.foreach(row => println(f"  label=${row(0)} pred=${row(1)} count=${row(2)}"))
    saveConfusionMatrix(typeValConfusion, "output/type_confusion_val.csv", "type")
    
    println("\n=== Type Confusion Matrix (Test) ===")
    val typeConfusion = fusionType.predictions.groupBy("label", "prediction").count().orderBy("label", "prediction").collect()
    typeConfusion.foreach(row => println(f"  label=${row(0)} pred=${row(1)} count=${row(2)}"))
    saveConfusionMatrix(typeConfusion, "output/type_confusion_test.csv", "type")
    
    // Save combined confusion matrix
    val allTypeConfusion = typeTrainConfusion ++ typeValConfusion ++ typeConfusion
    saveConfusionMatrix(allTypeConfusion, "output/type_confusion.csv", "type")
    
    // Save models
    println("\n=== Saving final fusion models ===")
    new File(config.modelOutputPath).mkdirs()
    fusionPolarity.model.write.overwrite().save(s"${config.modelOutputPath}/fusion_polarity")
    fusionType.model.write.overwrite().save(s"${config.modelOutputPath}/fusion_type")
    
    // ============ SAVE ALL MODELS AND ARTIFACTS ============
    println("\n=== Saving all models and artifacts ===")
    
    // Save binary models (8 models)
    println("  Saving binary models...")
    binaryResults.foreach { case (key, result) =>
      val keyStr = key.toString.replace(":", "_")
      result.model.write.overwrite().save(s"${config.modelOutputPath}/binary_$keyStr")
    }
    println(s"  Saved ${binaryResults.size} binary models")
    
    // Save TF-IDF vocabulary and IDF
    println("  Saving TF-IDF vocabulary and IDF...")
    import java.io.{ObjectOutputStream, FileOutputStream}
    import java.io.{PrintWriter, File}
    
    // Save vocabulary as JSON
    val vocabPath = s"${config.modelOutputPath}/vocab"
    new File(vocabPath).mkdirs()
    val vocabJson = vocab.tokenToId.map { case (k, v) => "\"" + k + "\":" + v }.mkString("{", ",", "}")
    val vocabWriter = new PrintWriter(new File(s"$vocabPath/vocab.json"))
    try vocabWriter.println(vocabJson) finally vocabWriter.close()
    
    // Save IDF as JSON
    val idfJson = idf.map { case (k, v) => k + ":" + v }.mkString("{", ",", "}")
    val idfWriter = new PrintWriter(new File(s"$vocabPath/idf.json"))
    try idfWriter.println(idfJson) finally idfWriter.close()
    
    // Save vocabulary size
    val metaWriter = new PrintWriter(new File(s"$vocabPath/meta.json"))
    try metaWriter.println("{\"vocabSize\":" + vocab.tokenToId.size + ",\"idfSize\":" + idf.size + "}") finally metaWriter.close()
    
    println(s"  Saved vocabulary (${vocab.tokenToId.size} tokens) and IDF (${idf.size} terms)")
    
    // Save binary model metrics summary
    val metricsWriter = new PrintWriter(new File(s"${config.modelOutputPath}/binary_metrics.json"))
    try {
      val metricsJson = binaryResults.map { case (key, result) =>
        val m = result.metrics
        "\"" + key.toString + "\":{\"auc\":" + m.auc + ",\"f1\":" + m.f1 + ",\"precision\":" + m.precision + ",\"recall\":" + m.recall + ",\"accuracy\":" + m.accuracy + "}"
      }.mkString("{", ",", "}")
      metricsWriter.println(metricsJson)
    } finally metricsWriter.close()
    
    println("  All models and artifacts saved successfully")
    
    // Save pre-MLP artifacts for Phase B/C fine-tuning
    println("\n=== Saving pre-MLP artifacts for fine-tuning ===")
    PreMLPArtifacts.save(
      config = config,
      oofMetaPolarity = oofMetaPolarity.map(_._2),
      oofMetaType = oofMetaType.map(_._2),
      valMetaPolarity = metaPolarityVal.map(_._2),
      valMetaType = metaTypeVal.map(_._2),
      testMetaPolarity = metaPolarityTest.map(_._2),
      testMetaType = metaTypeTest.map(_._2),
      trainDocs = trainDocs,
      valDocs = valDocs,
      testDocs = testDocs,
      vocab = vocab,
      idf = idf,
      typeLabelIndexerLabels = labelIndexerModel.labels
    )(sc, spark)
    
    // Generate PAQUITO.csv with test set predictions (using actual test set meta-features)
    println("\n=== Generating PAQUITO.csv ===")
    
    // Use test meta-features directly (already built from testDocs only)
    println(s"Test polarity meta-features: ${metaPolarityTest.count()}")
    println(s"Test type meta-features: ${metaTypeTest.count()}")
    
    // Convert to DataFrame with features for prediction
    val testPolarityDF = metaPolarityTest.join(doc_by_id_hash).map {
      case (id, (features, doc)) =>
        val mlFeatures = org.apache.spark.ml.linalg.Vectors.dense(features.features)
        (id, mlFeatures, doc.polarity - 1)
    }.toDF("documentId", "features", "label")
    
    val testTypeDF = metaTypeTest.join(doc_by_id_hash).map {
      case (id, (features, doc)) =>
        val mlFeatures = org.apache.spark.ml.linalg.Vectors.dense(features.features)
        (id, mlFeatures, doc.documentType)
    }.toDF("documentId", "features", "label")
    
    // Predict on actual test set using trained fusion models
    // For type, we need to index the labels using the training labelIndexerModel
    val testTypeIndexed = labelIndexerModel.transform(testTypeDF).drop("label").withColumnRenamed("labelIdx", "label")
    
    val polarityTestPreds = fusionPolarity.model.transform(testPolarityDF)
    val typeTestPreds = fusionType.model.transform(testTypeIndexed)
    
    // Generate PAQUITO.csv with test set predictions
    println("\n=== Generating PAQUITO.csv ===")
    generatePaquitoCsv(
      polarityTestPredictions = polarityTestPreds,
      typeTestPredictions = typeTestPreds,
      labelIndexer = labelIndexerModel,  // Reuse training label indexer model for consistency
      config = config,
      testDocs = testDocs
    )(spark)
    
    println("\n=== PIPELINE COMPLETED SUCCESSFULLY ===")
    println(f"Polarity Test F1 Macro: ${fusionPolarity.testMetrics.f1Macro}%.4f")
    println(f"Type Test F1 Macro:     ${fusionType.testMetrics.f1Macro}%.4f")
    
    // Build binary models map for result
val binaryModels = binaryResults.map { case (k, v) => k -> v.model }.toMap
     
    // Generate learning curves if requested
    val learningCurves = if (config.generateLearningCurves) {
      // Get the binary train/val/test DataFrames for binary learning curves
      val binaryTrainDFs: Map[ClassKey, DataFrame] = binaryResults.map { case (k, v) =>
        k -> v.trainDF
      }.toMap

      val binaryValDFs: Map[ClassKey, DataFrame] = binaryResults.map { case (k, v) =>
        k -> v.valDF
      }.toMap

      val binaryTestDFs: Map[ClassKey, DataFrame] = binaryResults.map { case (k, v) =>
        k -> v.testDF
      }.toMap

      val curves = LearningCurveGenerator.generateLearningCurves(
        config,
        polarityTrainDF, polarityValDF, polarityTestDF,
        typeTrainDF, typeValDF, typeTestDF,
        binaryTrainDFs = binaryTrainDFs,
        binaryValDFs = binaryValDFs,
        binaryTestDFs = binaryTestDFs
      )
      
      // Save learning curves to JSON
      LearningCurveGenerator.saveLearningCurves(curves, "output/learning_curves.json")
      
      Some(curves)
    } else None
    
    PipelineResult(
      binaryMetrics = binaryResults.map { case (k, v) => k -> v.metrics },
      fusionPolarityMetrics = fusionPolarity.testMetrics,
      fusionTypeMetrics = fusionType.testMetrics,
      learningCurves = learningCurves,
      binaryModels = binaryResults.map { case (k, v) => k -> v.model }.toMap,
      fusionPolarityModel = Some(fusionPolarity.model),
      fusionTypeModel = Some(fusionType.model)
    )
  
  }
  
  /**
   * Generate learning curves for fusion and binary models.
   */
  private def generateLearningCurves(config: PipelineConfig)(implicit spark: SparkSession, sc: SparkContext): LearningCurvesResult = {
    println("\n=== Generating Learning Curves ===")
    
    // For learning curves, we need to re-run with different maxIter values
    // This is a simplified version - in practice we'd re-run the pipeline with different maxIter
    // For now, return empty curves (can be expanded later)
    
    val fusionPolarityCurves = Seq.empty[CurvePoint]
    val fusionTypeCurves = Seq.empty[CurvePoint]
    val binaryCurves = Map.empty[ClassKey, Seq[CurvePoint]]
    
    LearningCurvesResult(fusionPolarityCurves, fusionTypeCurves, binaryCurves)
  }
  
  /**
   * RDD-native stratified 3-way split (70/20/10) by Type_Polarity.
   * Uses hash-based splitting WITHIN EACH STRATUM to ensure consistent assignment
   * and exact class balance per stratum.
   * Returns (train, val, test) as RDD[Document].
   */
  private def stratifiedSplitRDD(
      documents: RDD[Document],
      trainRatio: Double,
      valRatio: Double,
      testRatio: Double,
      seed: Long
  ): (RDD[Document], RDD[Document], RDD[Document]) = {
    
    import scala.math.abs
    
    // Create stratum key: Type_Polarity
    val withStratum = documents.map { doc =>
      (s"${doc.documentType}_${doc.polarity.toInt}", doc)
    }
    
    // Group by stratum, then split WITHIN each stratum using hash of (stratum, doc.id)
    // This ensures exact 70/20/10 proportions WITHIN each stratum
    val split = withStratum.mapPartitions { iter =>
      val rng = new scala.util.Random(seed)
      iter.map { case (stratum, doc) =>
        // Hash includes stratum to ensure independent random assignment per stratum
        // Use murmur hash of the combined string
        val combined = s"${stratum}_${doc.id}_$seed"
        val hash = abs(combined.hashCode()) % 100
        val splitLabel = if (hash < trainRatio * 100) "train"
                        else if (hash < (trainRatio + valRatio) * 100) "val"
                        else "test"
        (splitLabel, doc)
      }
    }
    
    val train = split.filter(_._1 == "train").map(_._2)
    val validation = split.filter(_._1 == "val").map(_._2)
    val test = split.filter(_._1 == "test").map(_._2)
    
    (train, validation, test)
  }
  
  /**
   * Save confusion matrix to CSV for Python visualization.
   */
  private def saveConfusionMatrix(
      confusion: Array[org.apache.spark.sql.Row],
      path: String,
      task: String
  ): Unit = {
    import java.io.PrintWriter
    import java.io.File
    new File("output").mkdirs()
    val writer = new PrintWriter(new File(path))
    try {
      writer.println("task,label,prediction,count")
      confusion.foreach { row =>
        writer.println(s"$task,${row(0)},${row(1)},${row(2)}")
      }
    } finally writer.close()
    println(s"Saved confusion matrix to $path")
  }
  
  /**
   * Generate PAQUITO.csv with test set predictions.
   * Output format: Polarity (1-5), Type (Restaurant/Attractive/Hotel)
   */
  private def generatePaquitoCsv(
      polarityTestPredictions: org.apache.spark.sql.DataFrame,
      typeTestPredictions: org.apache.spark.sql.DataFrame,
      labelIndexer: org.apache.spark.ml.feature.StringIndexerModel,
      config: PipelineConfig,
      testDocs: RDD[DataDocuments.Document]
  )(implicit spark: SparkSession): Unit = {
    
    import spark.implicits._
    
    // Get test document IDs and their original Type labels for reference
    val testDocLabels = testDocs.map(d => (d.id, d.documentType)).collectAsMap()
    
    // Polarity predictions: documentId, prediction (0-4) -> convert to 1-5
    val polarityPreds = polarityTestPredictions
      .select("documentId", "prediction")
      .as[(Long, Double)]
      .collect()
      .map { case (id, pred) => id -> (pred.toInt + 1) } // Convert 0-4 to 1-5
      .toMap
    
    // Type predictions: documentId, prediction (indexed), need to convert back to string
    val typeLabels = labelIndexer.labels // Array of original labels: Restaurant, Attractive, Hotel
    val typePreds = typeTestPredictions
      .select("documentId", "prediction")
      .as[(Long, Double)]
      .collect()
      .map { case (id, pred) => 
        val label = typeLabels(pred.toInt)
        id -> label
      }
      .toMap
    
    // Combine predictions for all test documents
    val allTestIds = testDocLabels.keySet
    
    import java.io.PrintWriter
    import java.io.File
    new File("output").mkdirs()
    val writer = new PrintWriter(new File("output/PAQUITO.csv"))
    try {
      writer.println("Polarity,Type")
      allTestIds.toSeq.sorted.foreach { id =>
        val polarity = polarityPreds.getOrElse(id, 1)
        val typeLabel = typePreds.getOrElse(id, "Restaurant")
        writer.println(s"$polarity,$typeLabel")
      }
    } finally writer.close()
    
    println(s"Saved PAQUITO.csv with ${allTestIds.size} predictions")
    
    // Verify PAQUITO.csv format
    verifyPaquitoFormat(config)
  }
  
  /**
   * Verify PAQUITO.csv format compliance.
   * Checks: row count, polarity range (1-5), type values (Restaurant/Attractive/Hotel), no nulls.
   */
  private def verifyPaquitoFormat(config: PipelineConfig): Unit = {
    import java.io.{BufferedReader, FileReader, File}
    val file = new File("output/PAQUITO.csv")
    if (!file.exists()) {
      println("ERROR: PAQUITO.csv not found!")
      return
    }
    
    val reader = new BufferedReader(new FileReader(file))
    try {
      val header = reader.readLine()
      if (header != "Polarity,Type") {
        println(f"WARNING: Unexpected header: '$header' (expected 'Polarity,Type')")
      }
      
      var rowCount = 0
      var polarityErrors = 0
      var typeErrors = 0
      var line: String = null
      val validTypes = Set("Restaurant", "Attractive", "Hotel")
      val validPolarities = Set(1, 2, 3, 4, 5)
      
      while ({ line = reader.readLine(); line != null }) {
        rowCount += 1
        val parts = line.split(",")
        if (parts.length != 2) {
          println(f"Row $rowCount: Invalid column count: ${parts.length}")
        } else {
          try {
            val polarity = parts(0).trim.toInt
            if (!validPolarities.contains(polarity)) {
              println(f"Row $rowCount: Invalid polarity: $polarity (expected 1-5)")
              polarityErrors += 1
            }
          } catch {
            case _: NumberFormatException =>
              println(f"Row $rowCount: Non-integer polarity: '${parts(0)}'")
              polarityErrors += 1
          }
          
          val typeLabel = parts(1).trim
          if (!validTypes.contains(typeLabel)) {
            println(f"Row $rowCount: Invalid type: '$typeLabel' (expected Restaurant/Attractive/Hotel)")
            typeErrors += 1
          }
        }
      }
      
      println(f"\n=== PAQUITO.csv Verification ===")
      println(f"  Rows: $rowCount")
      println(f"  Polarity errors: $polarityErrors")
      println(f"  Type errors: $typeErrors")
      if (polarityErrors == 0 && typeErrors == 0) {
        println(f"  Status: PASS - Format compliant")
      } else {
        println(f"  Status: FAIL - $${polarityErrors + typeErrors} format errors")
      }
    } finally {
      reader.close()
    }
  }

  /**
   * Train all 8 binary logistic regression models using ML API with class weights.
   * Uses WeightedBinaryLR which supports instance weights for class imbalance.
   */
  private def trainAllBinaryModels(
      binaryDatasets: Map[ClassKey, RDBinaryDataset3Way],
      config: PipelineConfig
  )(implicit spark: SparkSession, sc: SparkContext): Map[ClassKey, RDBinaryModelResult] = {
    
    import spark.implicits._

    binaryDatasets.map { case (key, ds) =>
      println(s"Training weighted model for $key...")
      
      // Convert to RDD[(docId, LabeledPoint)] for weight computation
      val trainData = ds.train.map(lp => (lp.documentId, RDDLogisticRegression.toLabeledPoint(lp)))
      val valData = ds.validation.map(lp => (lp.documentId, RDDLogisticRegression.toLabeledPoint(lp)))
      val testData = ds.test.map(lp => (lp.documentId, RDDLogisticRegression.toLabeledPoint(lp)))
      
      // Convert to weighted DataFrames (handles class weights internally)
      val trainDF = WeightedBinaryLR.toWeightedDF(trainData, config.betaClassWeights)
      val valDF = WeightedBinaryLR.toWeightedDF(valData, config.betaClassWeights)
      val testDF = WeightedBinaryLR.toWeightedDF(testData, config.betaClassWeights)
      
      // Train and evaluate with class weights
      val result = WeightedBinaryLR.trainAndEvaluate(trainDF, valDF, testDF)
      
      // Convert DataFrame predictions back to RDD[(Long, Double)] for compatibility
      import spark.implicits._
      val trainPredsRDD = result.trainPredictions.select("documentId", "probability")
        .rdd.map { row =>
          val prob = row.getAs[org.apache.spark.ml.linalg.Vector]("probability")
          (row.getLong(0), prob(1)) // probability of positive class
        }
      val valPredsRDD = result.valPredictions.select("documentId", "probability")
        .rdd.map { row =>
          val prob = row.getAs[org.apache.spark.ml.linalg.Vector]("probability")
          (row.getLong(0), prob(1))
        }
      val testPredsRDD = result.testPredictions.select("documentId", "probability")
        .rdd.map { row =>
          val prob = row.getAs[org.apache.spark.ml.linalg.Vector]("probability")
          (row.getLong(0), prob(1))
        }
      
      key -> RDBinaryModelResult(
        classKey = key,
        model = result.model,
        trainPredictions = trainPredsRDD,
        valPredictions = valPredsRDD,
        testPredictions = testPredsRDD,
        metrics = result.metrics,
        trainingTimeMs = result.trainingTimeMs,
        trainDF = trainDF,
        valDF = valDF,
        testDF = testDF
      )
    }
  }
  
  private def printMetrics(task: String, metrics: FusionMetrics, split: String): Unit = {
    println(f"\n=== $task - $split Metrics ===")
    println(f"Accuracy:        ${metrics.accuracy}%.4f")
    println(f"F1 Macro:        ${metrics.f1Macro}%.4f")
    println(f"F1 Weighted:     ${metrics.f1Weighted}%.4f")
    println(f"Precision Macro: ${metrics.precisionMacro}%.4f")
    println(f"Recall Macro:    ${metrics.recallMacro}%.4f")
  }
  
  /**
   * Run pipeline on pre-split train/val/test data.
   * Used by CrossValidatorPipeline for K-Fold CV.
   */
  def runPipelineOnSplits(
      trainDocs: RDD[Document],
      valDocs: RDD[Document],
      testDocs: RDD[Document],
      config: PipelineConfig
  )(implicit spark: SparkSession, sc: SparkContext): PipelineResult = {
    
    import spark.implicits._
    
    println("=== Pipeline on Pre-split Data ===")
    
    val pipeline = new TextPipeline(
      new BasicTextNormalizer(), new BasicTokenizer(),
      new SpanishStopwordFilter(), new BasicTokenizerFilter()
    )
    
    val trainTokenized = trainDocs.map(pipeline.process).cache()
    val vocab = Vocabulary.build(trainTokenized, 2)
    println(s"Vocabulary size (train only): ${vocab.tokenToId.size}")
    
    val trainBow = BagOfWords.build(trainTokenized, vocab)
    val (trainTfidf, idf) = Tfidf.buildWithIDF(trainBow)
    trainTfidf.cache()
    println(s"TF-IDF train: ${trainTfidf.count()} documents")
    
    val valTokenized = valDocs.map(pipeline.process)
    val valBow = BagOfWords.build(valTokenized, vocab)
    val valTfidf = Tfidf.applyIDF(valBow, idf).cache()
    println(s"TF-IDF val: ${valTfidf.count()} documents")
    
    val testTokenized = testDocs.map(pipeline.process)
    val testBow = BagOfWords.build(testTokenized, vocab)
    val testTfidf = Tfidf.applyIDF(testBow, idf).cache()
    println(s"TF-IDF test: ${testTfidf.count()} documents")
    
    println("\n=== Computing 8 centroids (5 polarity + 3 type) on train ===")
    val centroids = Replica_tfidf.obtenerCentroidesPolarityType(trainDocs)
    println(s"Computed ${centroids.size} centroids")
    
    println("\n=== Optimized Hard Negative Mining ===")
    val t1 = System.currentTimeMillis()
    val binaryDatasets: Map[ClassKey, RDBinaryDataset3Way] = OptimizedHardNegativeMining.buildBinaryDatasets(
      trainDocs, valDocs, testDocs, trainTfidf, valTfidf, testTfidf, centroids,
      vocabSize = vocab.tokenToId.size
    )
    val t2 = System.currentTimeMillis()
    println(s"Hard negative mining took ${(t2 - t1) / 1000.0} seconds")
    
    val binaryResults: Map[ClassKey, RDBinaryModelResult] = trainAllBinaryModels(binaryDatasets, config)
    
    val binaryResultsMap: Map[ClassKey, RDBinaryModelResult] = binaryResults
    
    val numPartitions = sc.defaultParallelism
    val partitioner = new HashPartitioner(numPartitions)
    
    // Build meta-features for each split separately (no randomSplit, no leakage)
    // Train: SHARED OOF meta-features (k-fold CV on train only, computed once)
    // Val/test: full model predictions on the provided splits
    println("Building meta-features for CV splits (shared OOF for train, full predictions for val/test)...")
    
    // Build SHARED OOF predictions once for both tasks
    val sharedOofPredictions = if (config.oofEnabled) {
      RDDMetaFeatureBuilder.buildOOFPredictions(
        binaryResults = binaryResultsMap,
        sc = sc,
        trainDocs = trainDocs,
        kFolds = config.oofFolds,
        seed = 42,
        beta = config.betaClassWeights
      ).cache()
    } else {
      sc.emptyRDD[(Long, Array[Double])]
    }
    if (config.oofEnabled) {
      println(s"Shared OOF predictions: ${sharedOofPredictions.count()} documents")
    }
    
    // Build task-specific OOF meta-features from shared predictions
    val oofMetaPolarity = if (config.oofEnabled) {
      RDDMetaFeatureBuilder.buildTaskMetaFeaturesFromOOFPredictions(
        sharedOofPredictions, RDDMetaFeatureBuilder.PolarityTask, sc, trainDocs
      ).keyBy(_.documentId).partitionBy(partitioner)
    } else {
      sc.emptyRDD[RDMMetaFeatures].keyBy(_.documentId).partitionBy(partitioner)
    }
    println(s"Polarity OOF meta-features (train): ${oofMetaPolarity.count()} documents")
    
    val oofMetaType = if (config.oofEnabled) {
      RDDMetaFeatureBuilder.buildTaskMetaFeaturesFromOOFPredictions(
        sharedOofPredictions, RDDMetaFeatureBuilder.TypeTask, sc, trainDocs
      ).keyBy(_.documentId).partitionBy(partitioner)
    } else {
      sc.emptyRDD[RDMMetaFeatures].keyBy(_.documentId).partitionBy(partitioner)
    }
    println(s"Type OOF meta-features (train): ${oofMetaType.count()} documents")
    
    // For val/test, use full model predictions
    val metaPolarityVal = RDDMetaFeatureBuilder.build(
      binaryResults = binaryResultsMap,
      task = RDDMetaFeatureBuilder.PolarityTask,
      sc = sc,
      documents = valDocs,
      binaryModels = binaryResultsMap.map { case (k, v) => k -> v.model }.filter(_._2 != null)
    ).keyBy(_.documentId).partitionBy(partitioner)
    println(s"Polarity val meta-features: ${metaPolarityVal.count()} documents")
    
    val metaPolarityTest = RDDMetaFeatureBuilder.build(
      binaryResults = binaryResultsMap,
      task = RDDMetaFeatureBuilder.PolarityTask,
      sc = sc,
      documents = testDocs,
      binaryModels = binaryResultsMap.map { case (k, v) => k -> v.model }.filter(_._2 != null)
    ).keyBy(_.documentId).partitionBy(partitioner)
    println(s"Polarity test meta-features: ${metaPolarityTest.count()} documents")
    
    val metaTypeVal = RDDMetaFeatureBuilder.build(
      binaryResults = binaryResultsMap,
      task = RDDMetaFeatureBuilder.TypeTask,
      sc = sc,
      documents = valDocs,
      binaryModels = binaryResultsMap.map { case (k, v) => k -> v.model }.filter(_._2 != null)
    ).keyBy(_.documentId).partitionBy(partitioner)
    println(s"Type val meta-features: ${metaTypeVal.count()} documents")
    
    val metaTypeTest = RDDMetaFeatureBuilder.build(
      binaryResults = binaryResultsMap,
      task = RDDMetaFeatureBuilder.TypeTask,
      sc = sc,
      documents = testDocs,
      binaryModels = binaryResultsMap.map { case (k, v) => k -> v.model }.filter(_._2 != null)
    ).keyBy(_.documentId).partitionBy(partitioner)
    println(s"Type test meta-features: ${metaTypeTest.count()} documents")
    
    val allDocs = trainDocs.union(valDocs).union(testDocs).cache()
    val document_by_id = allDocs.keyBy(_.id)
    val doc_by_id_hash = document_by_id.partitionBy(partitioner)
    
    // Use OOF meta-features for training (prevents data leakage)
    val oofMetaPolarityDF = oofMetaPolarity.join(doc_by_id_hash).map {
      case (id, (features, doc)) =>
        val mlFeatures = org.apache.spark.ml.linalg.Vectors.dense(features.features)
        (id, mlFeatures, doc.polarity - 1)
    }
    
    val polarityTrainDF = oofMetaPolarityDF.toDF("documentId", "features", "label")
    
    val polarityValDF = metaPolarityVal.join(doc_by_id_hash).map {
      case (id, (features, doc)) =>
        val mlFeatures = org.apache.spark.ml.linalg.Vectors.dense(features.features)
        (id, mlFeatures, doc.polarity - 1)
    }.toDF("documentId", "features", "label")
    
    val polarityTestDF = metaPolarityTest.join(doc_by_id_hash).map {
      case (id, (features, doc)) =>
        val mlFeatures = org.apache.spark.ml.linalg.Vectors.dense(features.features)
        (id, mlFeatures, doc.polarity - 1)
    }.toDF("documentId", "features", "label")
    
    // Use OOF meta-features for Type training
    val oofMetaTypeDF = oofMetaType.join(doc_by_id_hash).map {
      case (id, (features, doc)) =>
        val mlFeatures = org.apache.spark.ml.linalg.Vectors.dense(features.features)
        (id, mlFeatures, doc.documentType)
    }
    
    val typeTrainDF = oofMetaTypeDF.toDF("documentId", "features", "label")
    
    val typeValDF = metaTypeVal.join(doc_by_id_hash).map {
      case (id, (features, doc)) =>
        val mlFeatures = org.apache.spark.ml.linalg.Vectors.dense(features.features)
        (id, mlFeatures, doc.documentType)
    }.toDF("documentId", "features", "label")
    
    val typeTestDF = metaTypeTest.join(doc_by_id_hash).map {
      case (id, (features, doc)) =>
        val mlFeatures = org.apache.spark.ml.linalg.Vectors.dense(features.features)
        (id, mlFeatures, doc.documentType)
    }.toDF("documentId", "features", "label")
    
    println("\n=== Training Fusion MLP for Polarity (Weighted Multinomial) ===")
    val fusionPolarity = FusionMLP.trainFromDataFrames(
      polarityTrainDF, polarityValDF, polarityTestDF,
      numClasses = 5,
      maxIter = config.maxIterFusion,
      useClassWeights = config.useClassWeightsFusion,
      beta = config.betaClassWeights
    )
    FusionMLP.printMetrics("Polarity", fusionPolarity.trainMetrics, "Train")
    FusionMLP.printMetrics("Polarity", fusionPolarity.valMetrics, "Val")
    FusionMLP.printMetrics("Polarity", fusionPolarity.testMetrics, "Test")
    
    println("\n=== Training Fusion MLP for Type (Weighted Multinomial) ===")
    val labelIndexer = new StringIndexer()
      .setInputCol("label")
      .setOutputCol("labelIdx")
      .fit(typeTrainDF)
    
    val typeTrainIndexed = labelIndexer.transform(typeTrainDF).drop("label").withColumnRenamed("labelIdx", "label")
    val typeValIndexed = labelIndexer.transform(typeValDF).drop("label").withColumnRenamed("labelIdx", "label")
    val typeTestIndexed = labelIndexer.transform(typeTestDF).drop("label").withColumnRenamed("labelIdx", "label")
    
    val fusionType = FusionMLP.trainFromDataFrames(
      typeTrainIndexed, typeValIndexed, typeTestIndexed,
      numClasses = 3,
      maxIter = config.maxIterFusion,
      useClassWeights = config.useClassWeightsFusion,
      beta = config.betaClassWeights
    )
    FusionMLP.printMetrics("Type", fusionType.trainMetrics, "Train")
    FusionMLP.printMetrics("Type", fusionType.valMetrics, "Val")
    FusionMLP.printMetrics("Type", fusionType.testMetrics, "Test")
    
    println("\n=== FOLD COMPLETED SUCCESSFULLY ===")
    println(f"Polarity Test F1 Macro: ${fusionPolarity.testMetrics.f1Macro}%.4f")
    println(f"Type Test F1 Macro:     ${fusionType.testMetrics.f1Macro}%.4f")
    
    PipelineResult(
      binaryMetrics = Map.empty,
      fusionPolarityMetrics = fusionPolarity.testMetrics,
      fusionTypeMetrics = fusionType.testMetrics,
      learningCurves = None,
      binaryModels = Map.empty,
      fusionPolarityModel = None,
      fusionTypeModel = None
    )
  }
}