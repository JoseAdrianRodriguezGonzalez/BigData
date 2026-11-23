package replica

import org.apache.spark.mllib.linalg.{Vector => MLLibVector, Vectors => MLLibVectors}
import org.apache.spark.rdd.RDD
import org.apache.spark.SparkContext
import org.apache.spark.sql.DataFrame
import org.apache.spark.ml.classification.LogisticRegressionModel
import org.apache.spark.ml.feature.StringIndexer
import org.apache.spark.sql.functions._
import org.apache.spark.mllib.linalg.{Vector => MLLibVector, Vectors => MLLibVectors}
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.SparkSession
import org.apache.spark.storage.StorageLevel
import vocabulary.Vocabulary
import DataDocuments.{VocabularyData, TfidfDocument, TokenizedDocument}
import scala.util.Random
import scala.math.abs

/**
 * RDD-based Meta-Feature Builder.
 * 
 * Takes predictions from 8 binary models and builds 8-dimensional meta-features
 * for each document. Pure RDD implementation - NO DataFrames.
 * 
 * Supports both full predictions and Out-of-Fold (OOF) predictions for training.
 */
object RDDMetaFeatureBuilder {

  /**
   * Build meta-features from binary model predictions.
   * 
   * @param binaryResults Map of ClassKey -> binary model results (with predictions)
   * @param task Target task: Polarity (5 classes) or Type (3 classes)
   * @param sc SparkContext
   * @param documents RDD of original documents for true labels
   * @param binaryModels Map of ClassKey -> trained binary models (for OOF predictions)
   * @param trainDocs Training documents (for OOF predictions)
   * @param kFolds Number of folds for OOF predictions (default 5)
   * @param seed Random seed for fold assignment
   * @param beta Beta for Effective Number class weights
   * @param vocab Vocabulary (required for OOF to avoid recomputation)
   * @param idf IDF map (required for OOF to avoid recomputation)
   * @return RDD of (documentId, 8-dim feature vector, label)
   */
  def build(
      binaryResults: Map[ClassKey, RDBinaryModelResult],
      task: TargetTask,
      sc: SparkContext,
      documents: RDD[DataDocuments.Document],
      binaryModels: Map[ClassKey, LogisticRegressionModel] = Map.empty,
      trainDocs: RDD[DataDocuments.Document] = null,
      kFolds: Int = 5,
      seed: Long = 42,
      beta: Double = 0.99,
      vocab: VocabularyData = null,
      idf: Map[Int, Double] = null
  )(implicit spark: SparkSession): RDD[RDMMetaFeatures] = {
    
    // Get relevant keys for this task (polarity: 5 keys, type: 3 keys)
    val relevantKeys = binaryResults.keys.toSeq.sortBy(_.toString)
    
    println(s"MetaFeatureBuilder: Using ${relevantKeys.size} binary models")
    
    // Get all unique document IDs from first model's predictions
val allDocIds = relevantKeys
  .map { key =>
    binaryResults(key).trainPredictions
      .union(binaryResults(key).valPredictions)
      .union(binaryResults(key).testPredictions)
      .map { case (id, valor) => id }
  }
  .reduce(_.union(_))
  .distinct()
  .cache()
    
    if (useOOF && trainDocs != null) {
      println(s"MetaFeatureBuilder: Using OOF predictions with ${relevantKeys.size} binary models (${kFolds}-fold CV)")
      // Build shared OOF predictions once, then filter for this task
      val oofPredictions = buildOOFPredictions(
        binaryResults, sc, trainDocs, kFolds, seed, beta
      )
      buildTaskMetaFeaturesFromOOFPredictions(oofPredictions, task, sc, documents)
    } else {
      println(s"MetaFeatureBuilder: Using full model predictions with ${relevantKeys.size} binary models")
      buildFullPredictionsMetaFeatures(
        binaryResults = binaryResults,
        task = task,
        sc = sc,
        documents = documents,
        relevantKeys = relevantKeys.toSeq
      )
    }
  }
  
  /**
   * Build meta-features using full model predictions (for val/test sets, or when OOF not available).
   */
  private def buildFullPredictionsMetaFeatures(
      binaryResults: Map[ClassKey, RDBinaryModelResult],
      task: TargetTask,
      sc: SparkContext,
      documents: RDD[DataDocuments.Document],
      relevantKeys: Seq[ClassKey]
  ): RDD[RDMMetaFeatures] = {
    
    println(s"MetaFeatureBuilder: Using full model predictions with ${relevantKeys.size} binary models")
    
    // Build label lookup from original documents (TRUE labels, not inferred)
    val labelLookup = task match {
      case PolarityTask =>
        documents.map(d => (d.id, (d.polarity - 1).toString)).collectAsMap()
      case TypeTask =>
        documents.map(d => (d.id, d.documentType)).collectAsMap()
    }
    val labelLookupBC = sc.broadcast(labelLookup)
    
    // Get document IDs that should have meta-features (only those in the provided documents RDD)
    val targetDocIds = documents.map(_.id).collect().toSet
    val targetDocIdsBC = sc.broadcast(targetDocIds)
    
    // Get all unique document IDs from ALL binary model predictions (fix: use all classifiers)
    val allDocIds = relevantKeys.map { key =>
      binaryResults(key).trainPredictions
        .union(binaryResults(key).valPredictions)
        .union(binaryResults(key).testPredictions)
        .map(_._1)
    }.reduce(_ union _).distinct()
      // Filter to only include document IDs that are in the provided documents RDD
      .filter(targetDocIdsBC.value.contains)
      .cache()
    
    println(s"Total unique docIds (filtered to target documents): ${allDocIds.count()}")
    println(s"Sample docIds: ${allDocIds.take(5).mkString(", ")}")
    
    // Build probability maps for each binary model
    val probMaps = relevantKeys.map { key =>
      val result = binaryResults(key)
      val allPreds = result.trainPredictions
        .union(result.valPredictions)
        .union(result.testPredictions)
        .collectAsMap()
      (key, allPreds)
    }.toMap
    
    // For each document, build the 8-dim feature vector and get TRUE label from original data
    val metaFeatures = allDocIds.mapPartitions { iter =>
      val labels = labelLookupBC.value
      iter.map { docId =>
        // Build 8-dim feature vector from binary model probabilities
        val features = relevantKeys.map { key =>
          probMaps(key).getOrElse(docId, 0.0)
        }.toArray
        
        // Get TRUE label from original documents
        val trueLabel = labels.getOrElse(docId, "0")
        
        RDMMetaFeatures(
          documentId = docId,
          features = features,
          label = trueLabel
        )
      }
    }
    
    // DEBUG: Print meta-feature statistics
    println(s"\n=== DEBUG: Meta-feature stats for $task ===")
    val sampleFeatures = metaFeatures.take(1000)
    if (sampleFeatures.nonEmpty) {
      val featArrays = sampleFeatures.map(_.features.toArray)
      val numFeats = featArrays(0).length
      for (i <- 0 until numFeats) {
        val vals = featArrays.map(_(i))
        val mean = vals.sum / vals.length
        val min = vals.min
        val max = vals.max
        val sorted = vals.sorted
        val median = sorted(sorted.length / 2)
        println(f"  Feature $i (${relevantKeys(i)}): mean=$mean%.4f median=$median%.4f min=$min%.4f max=$max%.4f")
      }
      // Show first few full vectors
      println("  Sample vectors:")
      sampleFeatures.take(5).foreach { mf =>
        println(f"    ${mf.documentId} -> [${mf.features.toArray.map(v => f"$v%.4f").mkString(", ")}] label=${mf.label}")
      }
    }
    
    metaFeatures
  }
  
  /**
   * Build OOF meta-features for ALL 8 binary models at once (task-agnostic).
   * Returns RDD[(docId, Array[8 probabilities])] for all training documents.
   * This is called ONCE and shared between polarity and type tasks.
   * 
   * NO LEAKAGE: Each fold computes its own vocab/IDF from K-1 training folds.
   */
  def buildOOFPredictions(
      binaryResults: Map[ClassKey, RDBinaryModelResult],
      sc: SparkContext,
      trainDocs: RDD[DataDocuments.Document],
      kFolds: Int = 5,
      seed: Long = 42,
      beta: Double = 0.99
  )(implicit spark: SparkSession): RDD[(Long, Array[Double])] = {
    
    val allKeys = binaryResults.keys.toSeq.sortBy(_.toString)
    println(s"Building OOF predictions for ${allKeys.size} binary models with ${kFolds}-fold CV on ${trainDocs.count()} training documents")
    
    // Create K folds from training documents using hash-based partitioning
    val withFold = trainDocs.map { doc =>
      val fold = abs((doc.id + seed).toLong.hashCode()) % kFolds
      (doc, fold)
    }.cache()
    
    val trainDocsCount = trainDocs.count()
    println(s"Created folds for ${trainDocsCount} training documents")
    
    // For each fold, train on K-1 folds, predict on held-out fold
    val foldPredictionsRDDs = (0 until kFolds).map { foldIdx =>
      println(s"  Training fold ${foldIdx + 1}/$kFolds for OOF predictions...")
      
      // Train docs = all except current fold
      val trainFold = withFold.filter { case (_, fold) => fold != foldIdx }.map(_._1).persist(StorageLevel.MEMORY_AND_DISK_SER)
      val valFold = withFold.filter { case (_, fold) => fold == foldIdx }.map(_._1).persist(StorageLevel.MEMORY_AND_DISK_SER)
      
      println(s"    Fold $foldIdx: trainFold count = ${trainFold.count()}, valFold count = ${valFold.count()}")
      
      if (trainFold.isEmpty() || valFold.isEmpty()) {
        trainFold.unpersist()
        valFold.unpersist()
        sc.emptyRDD[(Long, Array[Double])]
      } else {
        // NO LEAKAGE: Compute vocab/IDF from K-1 training folds ONLY
        println(s"    Fold $foldIdx: Computing vocab/IDF from ${trainFold.count()} training documents...")
        val pipeline = new preprocessing.TextPipeline(
          new preprocessing.BasicTextNormalizer(), new preprocessing.BasicTokenizer(),
          new preprocessing.SpanishStopwordFilter(), new preprocessing.BasicTokenizerFilter()
        )
        
        val trainTokenized = trainFold.map(pipeline.process).persist(StorageLevel.MEMORY_AND_DISK_SER)
        val foldVocab = vocabulary.Vocabulary.build(trainTokenized, 2)
        println(s"      Fold $foldIdx: vocab size = ${foldVocab.tokenToId.size}")
        
        val trainBow = vocabulary.BagOfWords.build(trainTokenized, foldVocab)
        val (trainTfidf, foldIdf) = vocabulary.Tfidf.buildWithIDF(trainBow)
        trainTfidf.persist(StorageLevel.MEMORY_AND_DISK_SER)
        println(s"      Fold $foldIdx: IDF size = ${foldIdf.size}")
        
        // Train binary models on trainFold using FOLD-SPECIFIC vocab/IDF
        val foldBinaryModels = trainBinaryModelsOnSubset(
          trainSubset = trainFold,
          relevantKeys = allKeys,
          vocab = foldVocab,
          idf = foldIdf,
          foldIdx = foldIdx,
          beta = beta,
          trainOnly = true  // FAST MODE: no threshold tuning, no val/test evaluation
        )(sc, spark)
        
        // Broadcast models for prediction
        val broadcastModels = sc.broadcast(foldBinaryModels)
        
        // Prepare validation data using FOLD-SPECIFIC vocab/IDF
        val valWithTfidf = prepareValidationData(valFold, foldVocab, foldIdf)(sc)
          .persist(StorageLevel.MEMORY_AND_DISK_SER)
        println(s"    Fold $foldIdx: valWithTfidf count = ${valWithTfidf.count()}")
        
        // Return (docId, probabilities) for this fold
        val foldPredictions = valWithTfidf.map { case (docId, features) =>
          val probs = allKeys.map { key =>
            val model = broadcastModels.value(key)
            val mlFeatures = VectorConverter.mllibToMl(features)
            model.predict(mlFeatures)
          }.toArray
          (docId, probs)
        }
        
        // Cleanup
        valWithTfidf.unpersist()
        trainTfidf.unpersist()
        trainTokenized.unpersist()
        trainFold.unpersist()
        valFold.unpersist()
        
        foldPredictions
      }
    }
    
    withFold.unpersist()
    
    // Union all fold predictions into single RDD
    val oofPredictionsRDD = sc.union(foldPredictionsRDDs)
    
    oofPredictionsRDD
  }
  
  /**
   * Build task-specific meta-features from shared OOF predictions.
   * Takes the shared RDD[(docId, Array[8 probabilities])] and adds task-specific labels.
   */
  def buildTaskMetaFeaturesFromOOFPredictions(
      oofPredictions: RDD[(Long, Array[Double])],
      task: TargetTask,
      sc: SparkContext,
      documents: RDD[DataDocuments.Document]
  ): RDD[RDMMetaFeatures] = {
    
    // Build label lookup from original documents (TRUE labels)
    val labelLookup = task match {
      case PolarityTask =>
        documents.map(d => (d.id, (d.polarity - 1).toString)).collectAsMap()
      case TypeTask =>
        documents.map(d => (d.id, d.documentType)).collectAsMap()
    }
    val labelLookupBC = sc.broadcast(labelLookup)
    
    // Build meta-features from OOF predictions
    oofPredictions.mapPartitions { iter =>
      val labels = labelLookupBC.value
      iter.map { case (docId, probs) =>
        RDMMetaFeatures(
          documentId = docId,
          features = probs,
          label = labels.getOrElse(docId, "0")
        )
      }
    }
  }
  
  /**
   * Train binary models on a subset of data.
   * This replicates the training logic from RDDPipeline.trainAllBinaryModels
   * but trains on the provided trainSubset instead of the full dataset.
   * Uses precomputed vocabulary and IDF for consistency.
   */
  private def trainBinaryModelsOnSubset(
      trainSubset: RDD[DataDocuments.Document],
      relevantKeys: Seq[ClassKey],
      vocab: VocabularyData,
      idf: Map[Int, Double],
      foldIdx: Int,
      beta: Double = 0.99,
      trainOnly: Boolean = false
  )(implicit sc: SparkContext, spark: SparkSession): Map[ClassKey, LogisticRegressionModel] = {
    
    import spark.implicits._
    
    println(s"    Training binary models on fold $foldIdx subset (${trainSubset.count()} docs)...")
    println(s"    Vocab size for training: ${vocab.tokenToId.size}")
    
    // Use the FULL trainSubset for training (this is the K-1 folds for OOF)
    // trainSubset is already persisted by caller (buildOOFMetaFeatures)
    val trainForModel = trainSubset
    
    if (trainOnly) {
      // FAST MODE: Only train on trainFold, no val/test datasets needed
      // Train binary models directly on train data
      return trainBinaryModelsTrainOnly(trainForModel, relevantKeys, vocab, idf, beta)
    }
    
    // FULL MODE: Create dummy val/test for compatibility with WeightedBinaryLR.trainAndEvaluate
    val valForModel = trainSubset.take(1).toSeq
    val testForModel = trainSubset.take(2).drop(1).toSeq
    val valForModelRDD = sc.parallelize(valForModel).persist(StorageLevel.MEMORY_AND_DISK_SER)
    val testForModelRDD = sc.parallelize(testForModel).persist(StorageLevel.MEMORY_AND_DISK_SER)
    
    // Preprocess using PRECOMPUTED vocab and IDF
    val pipeline = new preprocessing.TextPipeline(
      new preprocessing.BasicTextNormalizer(), new preprocessing.BasicTokenizer(),
      new preprocessing.SpanishStopwordFilter(), new preprocessing.BasicTokenizerFilter()
    )
    
    val trainTokenized = trainForModel.map(pipeline.process).persist(StorageLevel.MEMORY_AND_DISK_SER)
    
    val trainBow = vocabulary.BagOfWords.build(trainTokenized, vocab)
    val trainTfidf = vocabulary.Tfidf.applyIDF(trainBow, idf)
    trainTfidf.persist(StorageLevel.MEMORY_AND_DISK_SER)
    
    // Apply to val/test using same vocab/IDF
    val valTokenized = valForModelRDD.map(pipeline.process)
    val valBow = vocabulary.BagOfWords.build(valTokenized, vocab)
    val valTfidf = vocabulary.Tfidf.applyIDF(valBow, idf).persist(StorageLevel.MEMORY_AND_DISK_SER)
    
    val testTokenized = testForModelRDD.map(pipeline.process)
    val testBow = vocabulary.BagOfWords.build(testTokenized, vocab)
    val testTfidf = vocabulary.Tfidf.applyIDF(testBow, idf).persist(StorageLevel.MEMORY_AND_DISK_SER)
    
    // Compute centroids using PRECOMPUTED TF-IDF (not building new vocabulary)
    val centroids = computeCentroidsFromTfidf(trainTfidf, trainForModel, relevantKeys, vocab)
    
    // Build binary datasets using the same logic as OptimizedHardNegativeMining
    val binaryDatasets = OptimizedHardNegativeMining.buildBinaryDatasets(
      trainForModel, valForModelRDD, testForModelRDD,
      trainTfidf, valTfidf, testTfidf, centroids,
      vocabSize = vocab.tokenToId.size
    )
    
    val fullVocabSize = vocab.tokenToId.size
    
    // Train binary models using the same logic as RDDPipeline.trainAllBinaryModels
    val models = binaryDatasets.map { case (key, ds) =>
      // Convert to RDD[(docId, LabeledPoint)] for weight computation
      val trainData = ds.train.map(lp => (lp.documentId, RDDLogisticRegression.toLabeledPoint(lp)))
      val valData = ds.validation.map(lp => (lp.documentId, RDDLogisticRegression.toLabeledPoint(lp)))
      val testData = ds.test.map(lp => (lp.documentId, RDDLogisticRegression.toLabeledPoint(lp)))
      
      // Convert to weighted DataFrames (handles class weights internally)
      val trainDF = WeightedBinaryLR.toWeightedDF(trainData, beta)
      val valDF = WeightedBinaryLR.toWeightedDF(valData, beta)
      val testDF = WeightedBinaryLR.toWeightedDF(testData, beta)
      
      // Train and evaluate with class weights
      val result = WeightedBinaryLR.trainAndEvaluate(trainDF, valDF, testDF)
      
      key -> result.model
    }
    
    // Cleanup
    trainTokenized.unpersist()
    trainTfidf.unpersist()
    valTfidf.unpersist()
    testTfidf.unpersist()
    valForModelRDD.unpersist()
    testForModelRDD.unpersist()
    
    models
  }
  
  /**
   * Train binary models in trainOnly mode (FAST - no val/test, no threshold tuning).
   * Used for OOF where we only need the trained models, not evaluation.
   */
  private def trainBinaryModelsTrainOnly(
      trainSubset: RDD[DataDocuments.Document],
      relevantKeys: Seq[ClassKey],
      vocab: VocabularyData,
      idf: Map[Int, Double],
      beta: Double
  )(implicit sc: SparkContext, spark: SparkSession): Map[ClassKey, LogisticRegressionModel] = {
    
    import spark.implicits._
    
    // Preprocess using PRECOMPUTED vocab and IDF
    val pipeline = new preprocessing.TextPipeline(
      new preprocessing.BasicTextNormalizer(), new preprocessing.BasicTokenizer(),
      new preprocessing.SpanishStopwordFilter(), new preprocessing.BasicTokenizerFilter()
    )
    
    val trainTokenized = trainSubset.map(pipeline.process).persist(StorageLevel.MEMORY_AND_DISK_SER)
    val trainBow = vocabulary.BagOfWords.build(trainTokenized, vocab)
    val trainTfidf = vocabulary.Tfidf.applyIDF(trainBow, idf).persist(StorageLevel.MEMORY_AND_DISK_SER)
    
    // Compute centroids using PRECOMPUTED TF-IDF
    val centroids = computeCentroidsFromTfidf(trainTfidf, trainSubset, relevantKeys, vocab)
    
    // Build binary datasets - train only (no val/test)
    val binaryDatasets = OptimizedHardNegativeMining.buildBinaryDatasetsTrainOnly(
      trainSubset, trainTfidf, centroids,
      vocabSize = vocab.tokenToId.size
    )
    
    // Train binary models using trainOnly (no threshold tuning)
    val models = binaryDatasets.map { case (key, (trainPos, trainNeg)) =>
      val trainData = trainPos.union(trainNeg).map(lp => (lp.documentId, RDDLogisticRegression.toLabeledPoint(lp)))
      val trainDF = WeightedBinaryLR.toWeightedDF(trainData, beta)
      val model = WeightedBinaryLR.trainOnly(trainDF)
      key -> model
    }
    
    // Cleanup
    trainTokenized.unpersist()
    trainTfidf.unpersist()
    
    models
  }
  
  /**
   * Compute centroids from precomputed TF-IDF using the provided vocabulary.
   * This avoids building a new vocabulary and ensures consistency.
   */
  def computeCentroidsFromTfidf(
      trainTfidf: RDD[TfidfDocument],
      trainDocs: RDD[DataDocuments.Document],
      relevantKeys: Seq[ClassKey],
      vocab: VocabularyData
  ): Map[ClassKey, org.apache.spark.ml.linalg.Vector] = {
    
    val vocabSize = vocab.tokenToId.size
    val numPartitions = trainDocs.getNumPartitions
    
    // Join documents with TF-IDF
    val docsById = trainDocs.keyBy(_.id)
    val tfidfById = trainTfidf.keyBy(_.id)
    val joined = docsById.join(tfidfById).values.cache()
    
    // Broadcast relevant keys for matching
    val keyToIdx = relevantKeys.zipWithIndex.toMap
    val broadcastKeyMap = trainDocs.sparkContext.broadcast(keyToIdx)
    val broadcastKeys = trainDocs.sparkContext.broadcast(relevantKeys.toArray)
    
    // Map each document to its matching class indices
    val docClassIdxs = joined.map { case (doc, tfidf) =>
      val matched: Seq[Int] = broadcastKeys.value.flatMap { k =>
        if (ClassKey.matches(doc, k)) Some(broadcastKeyMap.value(k)) else None
      }
      (doc.id, matched)
    }.collectAsMap()
    
    // Sum weights per class per word
    val classWordWeights = joined.flatMap { case (doc, tfidf) =>
      val classIdxs: Seq[Int] = docClassIdxs.getOrElse(doc.id, Seq.empty)
      classIdxs.flatMap { classIdx =>
        tfidf.weights.map { case (wordId, weight) => ((classIdx, wordId), weight) }
      }
    }
    
    val sumWeights = classWordWeights.reduceByKey(_ + _).collectAsMap()
    
    // Count documents per class
    val classCounts = joined.flatMap { case (doc, _) =>
      docClassIdxs.getOrElse(doc.id, Seq.empty)
    }.map(k => (k, 1L)).reduceByKey(_ + _).collectAsMap()
    
    joined.unpersist()
    
    // Build centroids
    relevantKeys.map { key =>
      val classIdx = keyToIdx(key)
      val count = classCounts.getOrElse(classIdx, 0L)
      
      if (count == 0) {
        key -> org.apache.spark.ml.linalg.Vectors.sparse(vocabSize, Array.empty[Int], Array.empty[Double])
      } else {
        val centroidPairs = sumWeights
          .filter { case ((cIdx, _), _) => cIdx == classIdx }
          .map { case ((_, wordId), sumWeight) => (wordId, sumWeight / count) }
          .toSeq
          .sortBy(_._1)
        
        val indices = centroidPairs.map(_._1).toArray
        val values = centroidPairs.map(_._2).toArray
        key -> org.apache.spark.ml.linalg.Vectors.sparse(vocabSize, indices, values)
      }
    }.toMap
  }
  
  /**
   * Compute vocabulary and IDF from training documents.
   * Returns (vocab, idf) for use in both training and validation.
   */
  private def computeVocabAndIDF(
      trainDocs: RDD[DataDocuments.Document]
  ): (VocabularyData, Map[Int, Double]) = {
    
    val pipeline = new preprocessing.TextPipeline(
      new preprocessing.BasicTextNormalizer(), new preprocessing.BasicTokenizer(),
      new preprocessing.SpanishStopwordFilter(), new preprocessing.BasicTokenizerFilter()
    )
    
    val trainTokenized = trainDocs.map(pipeline.process).cache()
    val vocab = vocabulary.Vocabulary.build(trainTokenized, 2)
    
    val trainBow = vocabulary.BagOfWords.build(trainTokenized, vocab)
    val (_, idf) = vocabulary.Tfidf.buildWithIDF(trainBow)
    
    trainTokenized.unpersist()
    
    (vocab, idf)
  }
  
  /**
   * Prepare validation data by applying the same preprocessing pipeline (vocab + IDF)
   * used during training.
   */
  private def prepareValidationData(
      valDocs: RDD[DataDocuments.Document],
      vocab: VocabularyData,
      idf: Map[Int, Double]
  )(implicit sc: SparkContext): RDD[(Long, org.apache.spark.mllib.linalg.Vector)] = {
    
    import org.apache.spark.sql.SparkSession
    val spark = SparkSession.builder().getOrCreate()
    import spark.implicits._
    
    // Use the same preprocessing pipeline as training
    val pipeline = new preprocessing.TextPipeline(
      new preprocessing.BasicTextNormalizer(), new preprocessing.BasicTokenizer(),
      new preprocessing.SpanishStopwordFilter(), new preprocessing.BasicTokenizerFilter()
    )
    
    // Apply to validation docs
    val valTokenized = valDocs.map(pipeline.process)
    val valBow = vocabulary.BagOfWords.build(valTokenized, vocab)
    val valTfidf = vocabulary.Tfidf.applyIDF(valBow, idf)
    
    val vocabSize = vocab.tokenToId.size
    
    // Convert to (docId, MLLib vector) using FULL vocabulary size for consistency
    val result = valTfidf.map { doc =>
      val weights = doc.weights
      val indices = weights.keys.toArray.sorted
      val values = indices.map(weights)
      val mllibVec = org.apache.spark.mllib.linalg.Vectors.sparse(vocabSize, indices, values)
      (doc.id, mllibVec)
    }
    
    result
  }
  
  /**
   * Split meta-features into train/val/test
   */
  def split(
      metaFeatures: RDD[RDMMetaFeatures],
      trainRatio: Double = 0.7,
      valRatio: Double = 0.2,
      testRatio: Double = 0.1,
      seed: Long = 42
  ): (RDD[RDMMetaFeatures], RDD[RDMMetaFeatures], RDD[RDMMetaFeatures]) = {
    
    val splits = metaFeatures.randomSplit(Array(trainRatio, valRatio, testRatio), seed)
    (splits(0).cache(), splits(1).cache(), splits(2).cache())
  }
  
  /**
   * Target task for meta-feature building
   */
  sealed trait TargetTask
  case object PolarityTask extends TargetTask
  case object TypeTask extends TargetTask
}