package replica
import org.apache.spark.HashPartitioner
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
import org.apache.spark.ml.classification.MultilayerPerceptronClassifier
import org.apache.spark.mllib.evaluation.MulticlassMetrics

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
      .set("spark.driver.memory", "16g")
      .set("spark.executor.memory", "16g")
    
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
      sampleFraction: Double = 1.0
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
        town = row.getAs[String]("Town"),
        region = row.getAs[String]("Region"),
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
    val document_by_id = documents.keyBy(_.id)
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
      println(f"  ${key.toString}%-30s AUC=${result.metrics.auc}%.4f F1=${result.metrics.f1}%.4f Recall=${result.metrics.recall}%.4f")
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

    val numPartitions = sc.defaultParallelism
    val partitioner = new HashPartitioner(numPartitions)

    
    // Build meta-features for polarity
    val metaPolarity = RDDMetaFeatureBuilder.build(binaryResultsMap, RDDMetaFeatureBuilder.PolarityTask, sc).keyBy(_.documentId).partitionBy(partitioner)
    println(s"Polarity meta-features: ${metaPolarity.count()} documents")
    
    // Build meta-features for type
    //val metaType = RDDMetaFeatureBuilder.build(binaryResultsMap, RDDMetaFeatureBuilder.TypeTask, sc).keyBy(_.documentId)
    //println(s"Type meta-features: ${metaType.count()} documents")

//    val real_meta_features = metaPolarity.join(metaType).map{
  //    case (id, (p, t)) =>
    //    val documentId = id
      //  val features = org.apache.spark.ml.linalg.Vectors.dense(p.features.toArray ++ t.features.toArray)
        //(
          //id,
          //features
        //)
    //}
    val doc_by_id_hash = document_by_id.partitionBy(partitioner)
    
    val meta_df = metaPolarity.join(doc_by_id_hash).map{
      case (id, (features, doc)) => 
      val mlFeatures =org.apache.spark.ml.linalg.Vectors.dense(features.features.toArray)
        (
          id,
          mlFeatures,
          doc.polarity,
          doc.documentType
        )
    }

    val meta_df_splits = meta_df.randomSplit(Array(0.7, 0.2, 0.1))
    val meta_train = meta_df_splits(0)
    val meta_test = meta_df_splits(1)
    val meta_val = meta_df_splits(2)

    val train_df = meta_train.toDF(
      "documentId",
      "features",
      "polarity",
      "type"
    )
    train_df.select("polarity").distinct().show()
    val test_df = meta_test.toDF(
      "documentId",
      "features",
      "polarity",
      "type"
    )
    train_df.select("polarity").distinct().show()
    val val_df = meta_val.toDF(
      "documentId",
      "features",
      "polarity",
      "type"
    )
    val_df.select("polarity").distinct().show()

    val input_layers = Array(8)
    val HIDDEN_LAYERS = Array.fill(10)(10)
    val output_classes_polarity = Array(5)
    val output_classes_type = Array(3)

    /*
    val layers_polarity = input_layers ++ HIDDEN_LAYERS ++ output_classes_polarity
    //val layers_type = input_layers ++ HIDDEN_LAYERS ++ output_classes_type

    val model_polarity = new MultilayerPerceptronClassifier()
    .setLayers(layers_polarity)
    .setMaxIter(100)
    .setBlockSize(128)
    .setSeed(42)
    .setFeaturesCol("features")
    .setLabelCol("polarity")
    .setPredictionCol("prediction")
    .setSolver("l-bfgs")

    val fit_model_polarity = model_polarity.fit(train_df)

    val test_pred_polarity = fit_model_polarity.transform(test_df)
    val val_pred_polarity = fit_model_polarity.transform(val_df)
    //test_pred_polarity.select("polarity", "prediction").show(30, false)

val predictionAndLabelsTest = test_pred_polarity
  .select("prediction", "polarity")
  .rdd
  .map(row => (row.getDouble(0), row.getDouble(1)))

val predictionAndLabelsVal = val_pred_polarity
  .select("prediction", "polarity")
  .rdd
  .map(row => (row.getDouble(0), row.getDouble(1)))

// Crear métricas
val metricsTest = new MulticlassMetrics(predictionAndLabelsTest)
val metricsVal = new MulticlassMetrics(predictionAndLabelsVal)

// F1-score
//val evaluacion_test_polarity = metricsTest.weightedFMeasure
//val evaluacion_val_polarity = metricsVal.weightedFMeasure

println(metricsTest.confusionMatrix)
*/

    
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
      val trainData = ds.train
      val valData = ds.validation
      val testData = ds.test
      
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