package replica

import org.apache.spark.mllib.linalg.{Vector => MLLibVector}
import org.apache.spark.mllib.regression.LabeledPoint
import org.apache.spark.rdd.RDD
import org.apache.spark.SparkContext
import org.apache.spark.SparkConf
import org.apache.spark.sql.SparkSession
import DataDocuments.{Document, TfidfDocument}
import vocabulary.{Vocabulary, BagOfWords, Tfidf}
import preprocessing.{
  BasicTextNormalizer, TextPipeline, BasicTokenizer,
  SpanishStopwordFilter, BasicTokenizerFilter
}
import balancing.BalancingMethods
import java.io.File

/**
 * RDD-Native Pipeline Orchestrator.
 * 
 * Complete pipeline using ONLY RDDs and MLlib (NO DataFrames for processing):
 * 1. Load CSV → RDD[Document]
 * 2. Preprocess → RDD[TokenizedDocument]
 * 3. TF-IDF → RDD[TfidfDocument]
 * 4. Compute 8 centroids (5 polarity + 3 type)
 * 5. Optimized hard negative mining → 8 balanced binary datasets
 * 6. Train 8 LogisticRegression models (MLlib RDD API)
 * 7. Build 8-dim meta-features from binary predictions
 * 8. Train Fusion MLP (MLlib MultilayerPerceptron)
 * 9. Evaluate and save
 */
object RDDPipeline {

  def main(args: Array[String]): Unit = {
    val conf = new SparkConf()
      .setAppName("RDD-Pipeline")
      .setMaster("local[*]")
      .set("spark.sql.shuffle.partitions", "8")
      .set("spark.default.parallelism", "8")
    
    val spark = SparkSession.builder().config(conf).getOrCreate()
    val sc = spark.sparkContext
    
    try {
      runPipeline()(spark, sc)
    } finally {
      spark.stop()
    }
  }

  def runPipeline(
      dataPath: String = "data/Rest-Mex_2025_train.csv",
      binaryDataPath: String = "data/binary_rdd",
      modelOutputPath: String = "models_rdd",
      sampleFraction: Double = 0.01
  )(implicit spark: SparkSession, sc: SparkContext): Unit = {
    
    import spark.implicits._
    
    val startTotal = System.currentTimeMillis()
    println("=== RDD Pipeline Started ===")
    
    // ============ 1. LOAD DATA ============
    println("=== 1. Loading data ===")
    val reviews = spark.read
      .option("header", "true").option("inferSchema", "true")
      .option("multiLine", "true").option("escape", "\"")
      .csv(dataPath)
    
    val sampledReviews = reviews.sample(withReplacement = false, sampleFraction, 42)
    println(s"Sampled ${sampledReviews.count()} reviews")
    
    val documents = sampledReviews.rdd.zipWithIndex().map { case (row, idx) =>
      Document(
        id = idx,
        title = row.getAs[String]("Title"),
        text = row.getAs[String]("Review"),
        polarity = row.getAs[Double]("Polarity"),
        town = "",
        region = "",
        documentType = row.getAs[String]("Type")
      )
    }.cache()
    
    val docCount = documents.count()
    println(s"Cached $docCount documents")
    
    // ============ 2. PREPROCESS & TF-IDF ============
    println("\n=== 2. Preprocessing & TF-IDF ===")
    val pipeline = new TextPipeline(
      new BasicTextNormalizer(), new BasicTokenizer(),
      new SpanishStopwordFilter(), new BasicTokenizerFilter()
    )
    
    val tokenized = documents.map(pipeline.process)
    val vocab = Vocabulary.build(tokenized, 2)
    println(s"Vocabulary size: ${vocab.tokenToId.size}")
    
    val bow = BagOfWords.build(tokenized, vocab)
    val tfidf = Tfidf.build(bow).cache()
    println(s"TF-IDF computed for ${tfidf.count()} documents")
    
    // ============ 3. COMPUTE 8 CENTROIDS ============
    println("\n=== 3. Computing 8 centroids (5 polarity + 3 type) ===")
    val centroids = Replica_tfidf.obtenerCentroidesPolarityType(documents)
    println(s"Computed ${centroids.size} centroids")
    centroids.foreach { case (key, vec) =>
      println(f"  $key%-30s dim=${vec.size} nnz=${vec.numNonzeros}")
    }
    
    // ============ 4. HARD NEGATIVE MINING ============
    println("\n=== 4. Optimized Hard Negative Mining ===")
    val t1 = System.currentTimeMillis()
    val binaryDatasets = OptimizedHardNegativeMining.buildBinaryDatasets(
      documents, tfidf, centroids, 0.7, 0.2, 0.1, 42
    )
    val t2 = System.currentTimeMillis()
    println(s"Hard negative mining took ${(t2 - t1) / 1000.0} seconds")
    
    binaryDatasets.foreach { case (key, ds) =>
      println(f"  ${key.toString}%-30s posTrain=${ds.posTrainCount} negTrain=${ds.negTrainCount}")
    }
    
    // ============ 5. TRAIN 8 BINARY LR MODELS ============
    println("\n=== 5. Training 8 Binary LogisticRegression Models ===")
    val t3 = System.currentTimeMillis()
    val binaryResults = trainAllBinaryModels(binaryDatasets)
    val t4 = System.currentTimeMillis()
    println(s"Binary model training took ${(t4 - t3) / 1000.0} seconds")
    
    binaryResults.foreach { case (key, result) =>
      println(f"  ${key.toString}%-30s AUC=${result.metrics.auc}%.4f F1=${result.metrics.f1}%.4f")
    }
    
    // ============ 6. BUILD META-FEATURES ============
    println("\n=== 6. Building Meta-Features ===")
    val t5 = System.currentTimeMillis()
    
    // Convert binary results to format expected by MetaFeatureBuilder
    val binaryResultsMap = binaryResults.map { case (k, v) =>
      k -> RDBinaryModelResult(
        classKey = v.classKey,
        model = v.model,
        trainPredictions = v.trainPredictions,
        valPredictions = v.valPredictions,
        testPredictions = v.testPredictions,
        metrics = v.metrics,
        trainingTimeMs = v.trainingTimeMs
      )
    }
    
    // Build meta-features for polarity
    val metaPolarity = RDDMetaFeatureBuilder.build(binaryResultsMap, RDDMetaFeatureBuilder.PolarityTask, sc)
    println(s"Polarity meta-features: ${metaPolarity.count()} documents")
    
    // Build meta-features for type
    val metaType = RDDMetaFeatureBuilder.build(binaryResultsMap, RDDMetaFeatureBuilder.TypeTask, sc)
    println(s"Type meta-features: ${metaType.count()} documents")
    
    val t6 = System.currentTimeMillis()
    println(s"Meta-feature building took ${(t6 - t5) / 1000.0} seconds")
    
    // ============ 7. TRAIN FUSION MLP ============
    println("\n=== 7. Training Fusion MLP ===")
    val t7 = System.currentTimeMillis()
    
    // Convert meta-features to LabeledPoint for MLP
    val polarityTrain = RDDMultilayerPerceptron.toLabeledPoints(
      RDDMetaFeatureBuilder.split(metaPolarity, 0.7, 0.2, 0.1, 42)._1
    )
    val polarityVal = RDDMultilayerPerceptron.toLabeledPoints(
      RDDMetaFeatureBuilder.split(metaPolarity, 0.7, 0.2, 0.1, 42)._2
    )
    val polarityTest = RDDMultilayerPerceptron.toLabeledPoints(
      RDDMetaFeatureBuilder.split(metaPolarity, 0.7, 0.2, 0.1, 42)._3
    )
    
val fusionPolarity = RDDMultilayerPerceptron.trainAndEvaluate(
      polarityTrain, polarityVal, polarityTest, numClasses = 5
  )
  
  val typeTrain = RDDMultilayerPerceptron.toLabeledPoints(
    RDDMetaFeatureBuilder.split(metaType, 0.7, 0.2, 0.1, 42)._1
  )
  val typeVal = RDDMultilayerPerceptron.toLabeledPoints(
    RDDMetaFeatureBuilder.split(metaType, 0.7, 0.2, 0.1, 42)._2
  )
  val typeTest = RDDMultilayerPerceptron.toLabeledPoints(
    RDDMetaFeatureBuilder.split(metaType, 0.7, 0.2, 0.1, 42)._3
  )
  
  val fusionType = RDDMultilayerPerceptron.trainAndEvaluate(
    typeTrain, typeVal, typeTest, numClasses = 3
  )
    
    val t8 = System.currentTimeMillis()
    println(s"Fusion MLP training took ${(t8 - t7) / 1000.0} seconds")
    
    // ============ 8. RESULTS ============
    println("\n=== RESULTS ===")
    println("Polarity Fusion MLP:")
    printMetrics("Polarity", fusionPolarity._2, "Train")
    printMetrics("Polarity", fusionPolarity._3, "Val")
    printMetrics("Polarity", fusionPolarity._4, "Test")
    
    println("\nType Fusion MLP:")
    printMetrics("Type", fusionType._2, "Train")
    printMetrics("Type", fusionType._3, "Val")
    printMetrics("Type", fusionType._4, "Test")
    
    // Save models
    println("\n=== Saving Models ===")
    new File(modelOutputPath).mkdirs()
    fusionPolarity._1.save(sc, s"$modelOutputPath/fusion_polarity")
    fusionType._1.save(sc, s"$modelOutputPath/fusion_type")
    
    // Save binary models
    binaryResults.foreach { case (key, result) =>
      val keyStr = key.toString.replace(":", "_")
      result.model.save(sc, s"$modelOutputPath/binary/$keyStr")
    }
    
    val totalTime = (System.currentTimeMillis() - startTotal) / 1000.0
    println(f"\n=== PIPELINE COMPLETED IN $totalTime%.1f seconds ===")
    println(f"Polarity Test F1 Macro: ${fusionPolarity._4.f1Macro}%.4f")
    println(f"Type Test F1 Macro:     ${fusionType._4.f1Macro}%.4f")
  }
  
  /**
   * Train all 8 binary logistic regression models using MLlib RDD API.
   */
  private def trainAllBinaryModels(
      binaryDatasets: Map[ClassKey, RDBinaryDataset3Way]
  )(implicit sc: SparkContext): Map[ClassKey, RDBinaryModelResult] = {
    
    binaryDatasets.map { case (key, ds) =>
      println(s"Training model for $key...")
      
      // Convert to MLlib LabeledPoint
      val trainData = RDDLogisticRegression.toLabeledPoints(ds.train)
      val valData = RDDLogisticRegression.toLabeledPoints(ds.validation)
      val testData = RDDLogisticRegression.toLabeledPoints(ds.test)
      
      // Train and evaluate
      val (model, trainPreds, valPreds, testPreds, metrics, trainingTime) = 
        RDDLogisticRegression.trainAndEvaluate(trainData, valData, testData)
      
      // Convert predictions to (docId, probability) format
      // Note: We use label as docId which is a simplification
      val trainPredsWithId = trainPreds.map { case (docId, prob) => (docId, prob) }
      val valPredsWithId = valPreds.map { case (docId, prob) => (docId, prob) }
      val testPredsWithId = testPreds.map { case (docId, prob) => (docId, prob) }
      
      key -> RDBinaryModelResult(
        classKey = key,
        model = model,
        trainPredictions = trainPredsWithId,
        valPredictions = valPredsWithId,
        testPredictions = testPredsWithId,
        metrics = metrics,
        trainingTimeMs = 0L
      )
    }
  }
  
  private def printMetrics(task: String, metrics: RDFusionMetrics, split: String): Unit = {
    println(f"\n=== $task - $split Metrics ===")
    println(f"Accuracy:        ${metrics.accuracy}%.4f")
    println(f"F1 Macro:        ${metrics.f1Macro}%.4f")
    println(f"F1 Weighted:     ${metrics.f1Weighted}%.4f")
    println(f"Precision Macro: ${metrics.precisionMacro}%.4f")
    println(f"Recall Macro:    ${metrics.recallMacro}%.4f")
  }
}