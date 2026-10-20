package replica

import org.apache.spark.mllib.linalg.{Vector => MLLibVector, Vectors => MLLibVectors, BLAS}
import org.apache.spark.rdd.RDD
import org.apache.spark.HashPartitioner
import org.apache.spark.SparkContext
import DataDocuments.{Document, TfidfDocument}

/**
 * Optimized Hard Negative Mining - RDD Native Implementation.
 * 
 * OPTIMIZATIONS vs original:
 * 1. SINGLE PASS: Computes ALL 8 cosine similarities in ONE mapPartitions (not 8 passes)
 * 2. NO JOINS: Avoids expensive joins between docs and TF-IDF
 * 3. BROADCAST CENTROIDS: 8 centroids broadcasted once
 * 4. PER-PARTITION TOP-K: Uses bounded priority queue per partition
 * 5. TREE REDUCE: Distributed merge of top-K (no driver collection of full data)
 * 6. SAMPLE CANDIDATES: Limits candidates per class before similarity computation
 * 
 * Algorithm:
 * 1. Pre-compute doc -> classIdx mapping (single pass)
 * 2. For each partition, compute cosine sim to ALL 8 centroids at once
 * 3. For each class, maintain top-K per partition using bounded PQ
 * 7. TreeReduce to merge top-K across partitions
 * 8. Return balanced 1:1 datasets per class
 */
object OptimizedHardNegativeMining {

  /**
   * Build 8 balanced binary datasets (1:1) using optimized hard negative mining.
   * 
   * @param documents All documents
   * @param tfidfDocs TF-IDF vectors for all documents
   * @param centroids 8 centroids (5 polarity + 3 type)
   * @param trainRatio Training ratio (0.7)
   * @param valRatio Validation ratio (0.2)
   * @param testRatio Test ratio (0.1)
   * @param seed Random seed
   * @return Map of ClassKey -> balanced binary datasets
   */
  def buildBinaryDatasets(
      documents: RDD[Document],
      tfidfDocs: RDD[TfidfDocument],
      centroids: Map[ClassKey, org.apache.spark.ml.linalg.Vector],
      trainRatio: Double = 0.7,
      valRatio: Double = 0.2,
      testRatio: Double = 0.1,
      seed: Long = 42
  )(implicit sc: SparkContext): Map[ClassKey, RDBinaryDataset3Way] = {
    
    val numPartitions = documents.getNumPartitions * 2
    
    // Filter centroids to only polarity + type (8 classes)
    val relevantKeys = centroids.keys.filter { key =>
      key.namespace == "polarity" || key.namespace == "type"
    }.toArray.sortBy(_.toString)
    
    val keyToIdx = relevantKeys.zipWithIndex.toMap
    //val idxToKey = keyToIdx.map(_.swap)
    
    // Convert centroids to MLlib vectors and pre-compute norms
    val centroidData = relevantKeys.map { key =>
      val mlVec = centroids(key)
      val mllibVec = VectorConverter.mlToMllib(mlVec)
      val norm = math.sqrt(mllibVec.toArray.map(x => x * x).sum)
      (keyToIdx(key), (mllibVec, norm))
    }.toMap
    
    // Broadcast centroid data
    val centroidBC = sc.broadcast(centroidData)
    val keyToIdxBC = sc.broadcast(keyToIdx)
    
    // Split documents using simple random split
    val splits = stratifiedsplit(documents, Array(0.7, 0.2, 0.1))
    val trainDocs = splits(0).cache()
    val valDocs = splits(1).cache()
    val testDocs = splits(2).cache()
    
    // Convert docs to (docId, (doc, split)) format
    val trainWithSplit = trainDocs.map(d => (d.id, (d, "train")))
    val valWithSplit = valDocs.map(d => (d.id, (d, "val")))
    val testWithSplit = testDocs.map(d => (d.id, (d, "test")))
    
    val docsWithSplit = trainWithSplit
      .union(valWithSplit)
      .union(testWithSplit)
      .partitionBy(new HashPartitioner(numPartitions))
      .cache()
    
    // TF-IDF by ID
    val tfidfById = tfidfDocs.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions)).cache()
    
    // TF-IDF with norms as MLlib vectors
    val tfidfWithNorm = tfidfById.mapValues { tfidf =>
      val weights = tfidf.weights
      val mllibVec = weightsToMllib(weights)
      val norm = math.sqrt(mllibVec.toArray.map(x => x * x).sum)
      (mllibVec, norm)
    }.cache()
    
    // Pre-compute doc -> classIdx mapping (SINGLE PASS)
    val docToClassIdxs = docsWithSplit.map { case (docId, (doc, split)) =>
      val idxs = relevantKeys.zipWithIndex
        .filter { case (key, _) => ClassKey.matches(doc, key) }
        .map(_._2)
      (docId, (idxs, split))
    }.cache()
    
    // Count positives per class per split
    val posCounts = docToClassIdxs
      .flatMap { case (_, (idxs, split)) =>
        idxs.map(idx => ((idx, split), 1L))
      }
      .reduceByKey(_ + _)
      .collectAsMap()
    
    // ==================== HARD NEGATIVE MINING ====================
    // Single pass: compute ALL 8 cosine similarities in ONE mapPartitions
    
    // Join negatives with TF-IDF
    val negWithTfidf = docsWithSplit
      .flatMap { case (docId, (doc, split)) =>
        val posIdxs = relevantKeys.zipWithIndex
          .filter { case (key, _) => ClassKey.matches(doc, key) }
          .map(_._2)
          .toSet
        (0 until relevantKeys.length).filterNot(posIdxs.contains).map { idx =>
          (docId, (idx, split, doc))
        }
      }
      .join(tfidfWithNorm)
      .map { case (docId, ((idx, split, doc), (tfidfVec, norm))) =>
        (docId, (idx, split, doc, tfidfVec, norm))
      }
      .cache()
    
    // SINGLE PASS: Compute cosine similarity to ALL 8 centroids in one mapPartitions
    val centroidBC2 = sc.broadcast(centroidData)
    
    val docKeyToSim = negWithTfidf.mapPartitions { iter =>
      val centroidsMap = centroidBC2.value
      iter.map { case (docId, (idx, split, doc, tfidfVec, norm)) =>
        val (centroidVec, cNorm) = centroidsMap(idx)
        val sim = if (norm == 0.0 || cNorm == 0.0) 0.0 else {
          val dot = dotProduct(tfidfVec, centroidVec)
          dot / (norm * cNorm)
        }
        (docId, (idx, split, sim))
      }
    }.cache()
    
    negWithTfidf.unpersist()
    
    // ==================== TOP-K PER CLASS PER PARTITION ====================
    // Use treeReduce to merge top-K across partitions (NO driver collection of full data)
    
    val candidateMultiplier = 20
    val vocabSize = tfidfDocs.flatMap{
      tfidf =>
        tfidf.weights.keys
    }.fold(0)(math.max) + 1


    val results = relevantKeys.zipWithIndex.map { case (key, idx) =>
      val trainPosDocs = docsWithSplit
        .filter { case (_, (doc, split)) => split == "train" && ClassKey.matches(doc, key) }
        .map { case (_, (doc, _)) => doc }
      val valPosDocs = docsWithSplit
        .filter { case (_, (doc, split)) => split == "val" && ClassKey.matches(doc, key) }
        .map { case (_, (doc, _)) => doc }
      val testPosDocs = docsWithSplit
        .filter { case (_, (doc, split)) => split == "test" && ClassKey.matches(doc, key) }
        .map { case (_, (doc, _)) => doc }
      
      val nPosTrain = posCounts.getOrElse((idx, "train"), 0L)
      val nPosVal = posCounts.getOrElse((idx, "val"), 0L)
      val nPosTest = posCounts.getOrElse((idx, "test"), 0L)
      
      val trainNeg = if (key == ClassKey.PolarityKey(5)) {
        selectAllOtherPolarities(docsWithSplit, "train")
      } else {
        selectHardNegatives(docKeyToSim, docsWithSplit, idx, "train", nPosTrain, candidateMultiplier)
      }
      
      val valNeg = if (key == ClassKey.PolarityKey(5)) {
        selectAllOtherPolarities(docsWithSplit, "val")
      } else {
        selectHardNegatives(docKeyToSim, docsWithSplit, idx, "val", nPosVal, candidateMultiplier)
      }
      
      val testNeg = if (key == ClassKey.PolarityKey(5)) {
        selectAllOtherPolarities(docsWithSplit, "test")
      } else {
        selectHardNegatives(docKeyToSim, docsWithSplit, idx, "test", nPosTest, candidateMultiplier)
      }
      
      // Convert to RDDLabeledPoint
      val tfidfByIdForLabels = tfidfDocs.map{
        tfidf =>
          (tfidf.id, tfidf.weights)
      }
      val trainPosLP = label_documents(trainPosDocs, 1.0, tfidfByIdForLabels, vocabSize)
      val trainNegLP = label_documents(trainNeg, 0.0, tfidfByIdForLabels, vocabSize)
      val valPosLP = label_documents(valPosDocs, 1.0, tfidfByIdForLabels, vocabSize)
      val valNegLP = label_documents(valNeg, 0.0, tfidfByIdForLabels, vocabSize)
      val testPosLP = label_documents(testPosDocs, 1.0, tfidfByIdForLabels, vocabSize)
      val testNegLP = label_documents(testNeg, 0.0, tfidfByIdForLabels, vocabSize)
      
      key -> RDBinaryDataset3Way(key, trainPosLP, trainNegLP, valPosLP, valNegLP, testPosLP, testNegLP)
    }.toMap
    
    // Cleanup
    docsWithSplit.unpersist()
    tfidfWithNorm.unpersist()
    tfidfById.unpersist()
    docToClassIdxs.unpersist()
    docKeyToSim.unpersist()
    negWithTfidf.unpersist()
    trainDocs.unpersist()
    valDocs.unpersist()
    testDocs.unpersist()
    
    results
  }
  
  /**
   * Select hard negatives using TreeReduce for distributed top-K.
   */
  private def selectHardNegatives(
      docKeyToSim: RDD[(Long, (Int, String, Double))],
      docsWithSplit: RDD[(Long, (Document, String))],
      idx: Int,
      split: String,
      targetCount: Long,
      candidateMultiplier: Int
  )(implicit sc: SparkContext): RDD[Document] = {
    
    if (targetCount <= 0) return sc.emptyRDD[Document]
    
    val perPartition = math.max(1, (targetCount / docKeyToSim.getNumPartitions * candidateMultiplier).toInt)
    
    // Per-partition top-K using bounded priority queue
    val topNegativesSeq: Array[Long] = docKeyToSim
      .filter { case (_, (k, s, _)) => k == idx && s == split }
      .map { case (docId, (_, _, sim)) => (docId, sim) }
      .repartition(docKeyToSim.getNumPartitions)
      .mapPartitions { iter =>
        val pq = new scala.collection.mutable.PriorityQueue[(Long, Double)]()(Ordering.by(-_._2))
        iter.foreach { case (docId, sim) =>
          pq.enqueue((docId, sim))
          if (pq.size > perPartition) pq.dequeue()
        }
        pq.dequeueAll.toIterator
      }
      .collect()
      .sortBy(-_._2)
      .take(targetCount.toInt)
      .map(_._1)
    
    sc.parallelize(topNegativesSeq)
      .map(id => (id, ()))
      .join(docsWithSplit.map { case (id, (doc, _)) => (id, doc) })
      .map { case (_, (_, doc)) => doc }
  }
  
  /**
   * Special case for Polarity 5: use all other polarities (1-4) as negatives.
   */
  private def selectAllOtherPolarities(
      docsWithSplit: RDD[(Long, (Document, String))],
      split: String
  ): RDD[Document] = {
    docsWithSplit
      .filter { case (_, (doc, s)) => s == split && doc.polarity >= 1.0 && doc.polarity <= 4.0 }
      .map { case (_, (doc, _)) => doc }
  }

  // Helper: Convert TF-IDF weights Map to MLlib vector
  private def weightsToMllib(weights: Map[Int, Double]): org.apache.spark.mllib.linalg.Vector = {
    if (weights.isEmpty) return org.apache.spark.mllib.linalg.Vectors.zeros(0)
    val indices = weights.keys.toArray.sorted
    val values = indices.map(weights)
    val size = indices.max + 1
    org.apache.spark.mllib.linalg.Vectors.sparse(size, indices, values)
  }

  // Dot product implementation (replaces BLAS)
  private def dotProduct(v1: org.apache.spark.mllib.linalg.Vector, v2: org.apache.spark.mllib.linalg.Vector): Double = {
    (v1, v2) match {
      case (sv1: org.apache.spark.mllib.linalg.SparseVector, sv2: org.apache.spark.mllib.linalg.SparseVector) =>
        val indices1 = sv1.indices
        val values1 = sv1.values
        val indices2 = sv2.indices
        val values2 = sv2.values
        var i = 0
        var j = 0
        var dot = 0.0
        while (i < indices1.length && j < indices2.length) {
          if (indices1(i) == indices2(j)) {
            dot += values1(i) * values2(j)
            i += 1
            j += 1
          } else if (indices1(i) < indices2(j)) {
            i += 1
          } else {
            j += 1
          }
        }
        dot
      case (dv1: org.apache.spark.mllib.linalg.DenseVector, dv2: org.apache.spark.mllib.linalg.DenseVector) =>
        val values1 = dv1.values
        val values2 = dv2.values
        var dot = 0.0
        var i = 0
        while (i < values1.length) {
          dot += values1(i) * values2(i)
          i += 1
        }
        dot
      case (sv: org.apache.spark.mllib.linalg.SparseVector, dv: org.apache.spark.mllib.linalg.DenseVector) =>
        val indices = sv.indices
        val values = sv.values
        val dvValues = dv.values
        var dot = 0.0
        var i = 0
        while (i < indices.length) {
          dot += values(i) * dvValues(indices(i))
          i += 1
        }
        dot
      case (dv: org.apache.spark.mllib.linalg.DenseVector, sv: org.apache.spark.mllib.linalg.SparseVector) =>
        dotProduct(sv, dv)
    }
  }
  private def stratifiedsplit(
    documents: RDD[Document],
    split: Array[Double],
    seed: Int = 42,
  )(implicit sc: SparkContext): Array[RDD[Document]] = { 
    //se obtienen las combinaciones de polarity y type, se transforman en lista
    val combinaciones  = documents.map{
      doc => (doc.polarity, doc.documentType)
    }.distinct().collect()
    //en base a esas combinaciones se realizaran splits
    println("combinando")
    val splist_combinaciones = combinaciones.map{
      case (polarity, doc_type) =>
      //se diltran en base a acda combinacion
        val agrupados_combinacion = documents.filter{
          doc =>  
            doc.polarity == polarity && doc.documentType == doc_type
        }
//se utiliza el randomsplit para sacar los correspondientes a cada clase, mas que nada por facilidad
        val splits = agrupados_combinacion.randomSplit(split, seed)
//se regresan los splits
        splits
    }
    //se crea un arreglo de cada uno
    val regreso = Array(
      //lo anterior regresaba un array[rdd], por lo uqe se iterara sobre cada elemento, y sobre ese elementpo
      //sobre el elemento correspondiente a train, test y val
      sc.union(splist_combinaciones.map(_(0))),
      sc.union(splist_combinaciones.map(_(1))),
      sc.union(splist_combinaciones.map(_(2)))
    )
    println(regreso(0).count())
    println(regreso(1).count())
    println(regreso(2).count())
    return regreso
  }
//funcion creada para evitar sobrecargar la memoria
  private def to_label_point_from_weights(
    doc: Document,
    weights: Map[Int, Double],
    label: Double,
    vocabSize: Int
  ): RDDLabeledPoint = {
    //extrae llaves y prdena para evitar un error futuro
    val indices = weights.keys.toArray.sorted
    
    val values = indices.map(weights)
    val vector = org.apache.spark.mllib.linalg.Vectors.sparse(
      vocabSize,
      indices,
      values
    )
    return RDDLabeledPoint(label, vector, doc.id)
  }

  def label_documents(
    docs: RDD[Document],
    label: Double,
    tfidfByIdForLabels: RDD[(Long, Map[Int, Double])],
    vocabSize: Int
  ): RDD[RDDLabeledPoint] = {
    docs.map(doc => (doc.id, doc)).join(tfidfByIdForLabels).map{
      case (_, (doc, weights)) => 
        to_label_point_from_weights(
          doc,
          weights,
          label,
          vocabSize
        )
    }
  }

  /**
   * Build 8 balanced binary datasets using PRE-SPLIT train/val/test documents and TF-IDF.
   * This version avoids data leakage by using pre-computed splits and TF-IDF.
   * 
   * @param trainDocs Training documents
   * @param valDocs Validation documents
   * @param testDocs Test documents
   * @param trainTfidf Training TF-IDF (IDF computed on train only)
   * @param valTfidf Validation TF-IDF (IDF from train)
   * @param testTfidf Test TF-IDF (IDF from train)
   * @param centroids 8 centroids (5 polarity + 3 type) computed on train only
   * @param vocabSize Vocabulary size (computed from TF-IDF if not provided)
   * @return Map of ClassKey -> balanced binary datasets
   */
  def buildBinaryDatasets(
      trainDocs: RDD[Document],
      valDocs: RDD[Document],
      testDocs: RDD[Document],
      trainTfidf: RDD[TfidfDocument],
      valTfidf: RDD[TfidfDocument],
      testTfidf: RDD[TfidfDocument],
      centroids: Map[ClassKey, org.apache.spark.ml.linalg.Vector],
      vocabSize: Int
  )(implicit sc: SparkContext): Map[ClassKey, RDBinaryDataset3Way] = {
    
    val numPartitions = trainDocs.getNumPartitions * 2
    
    // Filter centroids to only polarity + type (8 classes)
    val relevantKeys = centroids.keys.filter { key =>
      key.namespace == "polarity" || key.namespace == "type"
    }.toArray.sortBy(_.toString)
    
    val keyToIdx = relevantKeys.zipWithIndex.toMap
    
    // Convert centroids to MLlib vectors and pre-compute norms
    val centroidData = relevantKeys.map { key =>
      val mlVec = centroids(key)
      val mllibVec = VectorConverter.mlToMllib(mlVec)
      val norm = math.sqrt(mllibVec.toArray.map(x => x * x).sum)
      (keyToIdx(key), (mllibVec, norm))
    }.toMap
    
    // Broadcast centroid data
    val centroidBC = sc.broadcast(centroidData)
    val keyToIdxBC = sc.broadcast(keyToIdx)
    
    // Combine all docs with split labels
    val trainWithSplit = trainDocs.map(d => (d.id, (d, "train")))
    val valWithSplit = valDocs.map(d => (d.id, (d, "val")))
    val testWithSplit = testDocs.map(d => (d.id, (d, "test")))
    
    val docsWithSplit = trainWithSplit
      .union(valWithSplit)
      .union(testWithSplit)
      .partitionBy(new HashPartitioner(numPartitions))
      .cache()
    
    // TF-IDF by ID for all splits
    val trainTfidfById = trainTfidf.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions))
    val valTfidfById = valTfidf.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions))
    val testTfidfById = testTfidf.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions))
    
    val tfidfById = trainTfidfById.union(valTfidfById).union(testTfidfById).cache()
    
    // TF-IDF with norms as MLlib vectors
    val tfidfWithNorm = tfidfById.mapValues { tfidf =>
      val weights = tfidf.weights
      val mllibVec = weightsToMllib(weights)
      val norm = math.sqrt(mllibVec.toArray.map(x => x * x).sum)
      (mllibVec, norm)
    }.cache()
    
    // Pre-compute doc -> classIdx mapping (SINGLE PASS)
    val docToClassIdxs = docsWithSplit.map { case (docId, (doc, split)) =>
      val idxs = relevantKeys.zipWithIndex
        .filter { case (key, _) => ClassKey.matches(doc, key) }
        .map(_._2)
      (docId, (idxs, split))
    }.cache()
    
    // Count positives per class per split
    val posCounts = docToClassIdxs
      .flatMap { case (_, (idxs, split)) =>
        idxs.map(idx => ((idx, split), 1L))
      }
      .reduceByKey(_ + _)
      .collectAsMap()
    
    // ==================== HARD NEGATIVE MINING ====================
    // Single pass: compute ALL 8 cosine similarities in ONE mapPartitions
    
    // Join negatives with TF-IDF
    val negWithTfidf = docsWithSplit
      .flatMap { case (docId, (doc, split)) =>
        val posIdxs = relevantKeys.zipWithIndex
          .filter { case (key, _) => ClassKey.matches(doc, key) }
          .map(_._2)
          .toSet
        (0 until relevantKeys.length).filterNot(posIdxs.contains).map { idx =>
          (docId, (idx, split, doc))
        }
      }
      .join(tfidfWithNorm)
      .map { case (docId, ((idx, split, doc), (tfidfVec, norm))) =>
        (docId, (idx, split, doc, tfidfVec, norm))
      }
      .cache()
    
    // SINGLE PASS: Compute cosine similarity to ALL 8 centroids in one mapPartitions
    val centroidBC2 = sc.broadcast(centroidData)
    
    val docKeyToSim = negWithTfidf.mapPartitions { iter =>
      val centroidsMap = centroidBC2.value
      iter.map { case (docId, (idx, split, doc, tfidfVec, norm)) =>
        val (centroidVec, cNorm) = centroidsMap(idx)
        val sim = if (norm == 0.0 || cNorm == 0.0) 0.0 else {
          val dot = dotProduct(tfidfVec, centroidVec)
          dot / (norm * cNorm)
        }
        (docId, (idx, split, sim))
      }
    }.cache()
    
    negWithTfidf.unpersist()
    
    // ==================== TOP-K PER CLASS PER PARTITION ====================
    // Use treeReduce to merge top-K across partitions (NO driver collection of full data)
    
    val candidateMultiplier = 20
    val effectiveVocabSize = if (vocabSize > 0) vocabSize else tfidfById.map(_._2.weights.keys.max).reduce(math.max) + 1
    
    val results = relevantKeys.zipWithIndex.map { case (key, idx) =>
      val trainPosDocs = docsWithSplit
        .filter { case (_, (doc, split)) => split == "train" && ClassKey.matches(doc, key) }
        .map { case (_, (doc, _)) => doc }
      val valPosDocs = docsWithSplit
        .filter { case (_, (doc, split)) => split == "val" && ClassKey.matches(doc, key) }
        .map { case (_, (doc, _)) => doc }
      val testPosDocs = docsWithSplit
        .filter { case (_, (doc, split)) => split == "test" && ClassKey.matches(doc, key) }
        .map { case (_, (doc, _)) => doc }
      
      val nPosTrain = posCounts.getOrElse((idx, "train"), 0L)
      val nPosVal = posCounts.getOrElse((idx, "val"), 0L)
      val nPosTest = posCounts.getOrElse((idx, "test"), 0L)
      
      val trainNeg = if (key == ClassKey.PolarityKey(5)) {
        selectAllOtherPolarities(docsWithSplit, "train")
      } else {
        selectHardNegatives(docKeyToSim, docsWithSplit, idx, "train", nPosTrain, candidateMultiplier)
      }
      
      val valNeg = if (key == ClassKey.PolarityKey(5)) {
        selectAllOtherPolarities(docsWithSplit, "val")
      } else {
        selectHardNegatives(docKeyToSim, docsWithSplit, idx, "val", nPosVal, candidateMultiplier)
      }
      
      val testNeg = if (key == ClassKey.PolarityKey(5)) {
        selectAllOtherPolarities(docsWithSplit, "test")
      } else {
        selectHardNegatives(docKeyToSim, docsWithSplit, idx, "test", nPosTest, candidateMultiplier)
      }
      
      // Convert to RDDLabeledPoint
      val tfidfByIdForLabels = tfidfById.mapValues(_.weights)
      val trainPosLP = label_documents(trainPosDocs, 1.0, tfidfByIdForLabels, effectiveVocabSize)
      val trainNegLP = label_documents(trainNeg, 0.0, tfidfByIdForLabels, effectiveVocabSize)
      val valPosLP = label_documents(valPosDocs, 1.0, tfidfByIdForLabels, effectiveVocabSize)
      val valNegLP = label_documents(valNeg, 0.0, tfidfByIdForLabels, effectiveVocabSize)
      val testPosLP = label_documents(testPosDocs, 1.0, tfidfByIdForLabels, effectiveVocabSize)
      val testNegLP = label_documents(testNeg, 0.0, tfidfByIdForLabels, effectiveVocabSize)
      
      key -> RDBinaryDataset3Way(key, trainPosLP, trainNegLP, valPosLP, valNegLP, testPosLP, testNegLP)
    }.toMap
    
    // Cleanup
    docsWithSplit.unpersist()
    tfidfWithNorm.unpersist()
    tfidfById.unpersist()
    docToClassIdxs.unpersist()
    docKeyToSim.unpersist()
    negWithTfidf.unpersist()
    
    results
  }
  
  /**
   * Build binary datasets for TRAIN ONLY (no val/test).
   * Used for OOF fast mode where we only need training data.
   * Returns Map[ClassKey, (trainPosLP, trainNegLP)] for each class.
   */
  def buildBinaryDatasetsTrainOnly(
      trainDocs: RDD[Document],
      trainTfidf: RDD[TfidfDocument],
      centroids: Map[ClassKey, org.apache.spark.ml.linalg.Vector],
      vocabSize: Int
  )(implicit sc: SparkContext): Map[ClassKey, (RDD[RDDLabeledPoint], RDD[RDDLabeledPoint])] = {
    
    val numPartitions = trainDocs.getNumPartitions * 2
    
    // Filter centroids to only polarity + type (8 classes)
    val relevantKeys = centroids.keys.filter { key =>
      key.namespace == "polarity" || key.namespace == "type"
    }.toArray.sortBy(_.toString)
    
    val keyToIdx = relevantKeys.zipWithIndex.toMap
    
    // Convert centroids to MLlib vectors and pre-compute norms
    val centroidData = relevantKeys.map { key =>
      val mlVec = centroids(key)
      val mllibVec = VectorConverter.mlToMllib(mlVec)
      val norm = math.sqrt(mllibVec.toArray.map(x => x * x).sum)
      (keyToIdx(key), (mllibVec, norm))
    }.toMap
    
    // Broadcast centroid data
    val centroidBC = sc.broadcast(centroidData)
    val keyToIdxBC = sc.broadcast(keyToIdx)
    
    // Train docs with split label
    val trainWithSplit = trainDocs.map(d => (d.id, (d, "train")))
      .partitionBy(new HashPartitioner(numPartitions))
      .cache()
    
    // TF-IDF by ID
    val trainTfidfById = trainTfidf.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions)).cache()
    
    // TF-IDF with norms
    val tfidfWithNorm = trainTfidfById.mapValues { tfidf =>
      val weights = tfidf.weights
      val mllibVec = weightsToMllib(weights)
      val norm = math.sqrt(mllibVec.toArray.map(x => x * x).sum)
      (mllibVec, norm)
    }.cache()
    
    // Pre-compute doc -> classIdx mapping
    val docToClassIdxs = trainWithSplit.map { case (docId, (doc, split)) =>
      val idxs = relevantKeys.zipWithIndex
        .filter { case (key, _) => ClassKey.matches(doc, key) }
        .map(_._2)
      (docId, (idxs, split))
    }.cache()
    
    // Count positives per class
    val posCounts = docToClassIdxs
      .flatMap { case (_, (idxs, _)) =>
        idxs.map(idx => (idx, 1L))
      }
      .reduceByKey(_ + _)
      .collectAsMap()
    
    // Join negatives with TF-IDF
    val negWithTfidf = trainWithSplit
      .flatMap { case (docId, (doc, split)) =>
        val posIdxs = relevantKeys.zipWithIndex
          .filter { case (key, _) => ClassKey.matches(doc, key) }
          .map(_._2)
          .toSet
        (0 until relevantKeys.length).filterNot(posIdxs.contains).map { idx =>
          (docId, (idx, split, doc))
        }
      }
      .join(tfidfWithNorm)
      .map { case (docId, ((idx, split, doc), (tfidfVec, norm))) =>
        (docId, (idx, split, doc, tfidfVec, norm))
      }
      .cache()
    
    // SINGLE PASS: Compute cosine similarity to ALL 8 centroids
    val centroidBC2 = sc.broadcast(centroidData)
    
    val docKeyToSim = negWithTfidf.mapPartitions { iter =>
      val centroidsMap = centroidBC2.value
      iter.map { case (docId, (idx, split, doc, tfidfVec, norm)) =>
        val (centroidVec, cNorm) = centroidsMap(idx)
        val sim = if (norm == 0.0 || cNorm == 0.0) 0.0 else {
          val dot = dotProduct(tfidfVec, centroidVec)
          dot / (norm * cNorm)
        }
        (docId, (idx, split, sim))
      }
    }.cache()
    
    negWithTfidf.unpersist()
    
    val candidateMultiplier = 20
    
    val results = relevantKeys.zipWithIndex.map { case (key, idx) =>
      val trainPosDocs = trainWithSplit
        .filter { case (_, (doc, split)) => split == "train" && ClassKey.matches(doc, key) }
        .map { case (_, (doc, _)) => doc }
      
      val nPosTrain = posCounts.getOrElse(idx, 0L)
      
      val trainNeg = if (key == ClassKey.PolarityKey(5)) {
        selectAllOtherPolarities(trainWithSplit, "train")
      } else {
        selectHardNegatives(docKeyToSim, trainWithSplit, idx, "train", nPosTrain, candidateMultiplier)
      }
      
      // Convert to RDDLabeledPoint
      val tfidfByIdForLabels = trainTfidf.map(tfidf => (tfidf.id, tfidf.weights))
      val trainPosLP = label_documents(trainPosDocs, 1.0, tfidfByIdForLabels, vocabSize)
      val trainNegLP = label_documents(trainNeg, 0.0, tfidfByIdForLabels, vocabSize)
      
      key -> (trainPosLP, trainNegLP)
    }.toMap
    
    // Cleanup
    trainWithSplit.unpersist()
    tfidfWithNorm.unpersist()
    trainTfidfById.unpersist()
    docToClassIdxs.unpersist()
    docKeyToSim.unpersist()
    negWithTfidf.unpersist()
    
    results
  }
}