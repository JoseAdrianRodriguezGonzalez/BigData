package replica

import org.apache.spark.rdd.RDD
import org.apache.spark.HashPartitioner
import org.apache.spark.ml.linalg.{Vector => MLVector, Vectors}
import vocabulary.{Vocabulary, BagOfWords, Tfidf}
import DataDocuments.{Document, TfidfDocument}
import preprocessing.{
  BasicTextNormalizer,
  TextPipeline,
  BasicTokenizer,
  SpanishStopwordFilter,
  BasicTokenizerFilter
}

object Replica_tfidf {

  def obtenerCentroidesTodasClases(
      documents: RDD[Document]
  ): Map[ClassKey, MLVector] = {
    val (polarities, types, towns) = ClassKey.extractKeys(documents)
    val keys = ClassKey.allKeys(polarities, types, towns)
    computeCentroids(documents, keys)
  }

  def obtenerCentroidesPolarityType(
      documents: RDD[Document]
  ): Map[ClassKey, MLVector] = {
    System.err.println("  [Replica_tfidf] Extracting keys...")
    val (polarities, types, _) = ClassKey.extractKeys(documents)
    System.err.println(s"  [Replica_tfidf] Keys extracted: ${polarities.size} polarities, ${types.size} types")
    val keys = ClassKey.polarityAndTypeKeys(polarities, types)
    System.err.println(s"  [Replica_tfidf] Computing centroids for ${keys.size} keys...")
    computeCentroids(documents, keys)
  }

  def obtenerCentroidesPolarityType(
      documents: RDD[Document],
      polarities: Seq[Int],
      types: Seq[String]
  ): Map[ClassKey, MLVector] = {
    System.err.println(s"  [Replica_tfidf] Using pre-extracted keys: ${polarities.size} polarities, ${types.size} types")
    val keys = ClassKey.polarityAndTypeKeys(polarities, types)
    System.err.println(s"  [Replica_tfidf] Computing centroids for ${keys.size} keys...")
    computeCentroids(documents, keys)
  }

  def computeCentroids(
      documents: RDD[Document],
      keys: Seq[ClassKey]
  ): Map[ClassKey, MLVector] = {

    System.err.println(s"  [computeCentroids] Building pipeline...")
    val normalizer = new BasicTextNormalizer()
    val tokenizer = new BasicTokenizer()
    val stopwords = new SpanishStopwordFilter()
    val filterTokens = new BasicTokenizerFilter()
    val pipeline = new TextPipeline(normalizer, tokenizer, stopwords, filterTokens)

    System.err.println(s"  [computeCentroids] Tokenizing documents...")
    val tokenizedDocs = documents.map(pipeline.process)
    System.err.println(s"  [computeCentroids] Building vocabulary...")
    val vocabulary = Vocabulary.build(tokenizedDocs, 2)
    System.err.println(s"  [computeCentroids] Vocabulary size: ${vocabulary.tokenToId.size}")
    val bagOfWordsDocs = BagOfWords.build(tokenizedDocs, vocabulary)
    System.err.println(s"  [computeCentroids] Building TF-IDF...")
    val tfidfDocs = Tfidf.build(bagOfWordsDocs)

    val vocabSize = vocabulary.tokenToId.size
    val numPartitions = documents.getNumPartitions

    val tfidfById = tfidfDocs.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions))
    val docsById = documents.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions))

    System.err.println(s"  [computeCentroids] Joining documents with TF-IDF...")
    val joined = docsById.join(tfidfById).values.cache()
    System.err.println(s"  [computeCentroids] Joined and cached, count=${joined.count()}")

    val classKeyToIdx = keys.zipWithIndex.toMap
    val broadcastKeyMap = documents.sparkContext.broadcast(classKeyToIdx)
    val broadcastKeys = documents.sparkContext.broadcast(keys.toArray)

    val docClassIdxs = joined.map { case (doc, _) =>
      val matched: Seq[Int] = broadcastKeys.value.flatMap { k =>
        if (ClassKey.matches(doc, k)) Some(broadcastKeyMap.value(k)) else None
      }
      (doc.id, matched)
    }.collectAsMap()

    val classWordWeights = joined.flatMap { case (doc, tfidf) =>
      val classIdxs: Seq[Int] = docClassIdxs.getOrElse(doc.id, Seq.empty)
      classIdxs.flatMap { classIdx =>
        tfidf.weights.map { case (wordId, weight) => ((classIdx, wordId), weight) }
      }
    }

    val sumWeights = classWordWeights.reduceByKey(_ + _).collectAsMap()

    val classCounts = joined.flatMap { case (doc, _) =>
      docClassIdxs.getOrElse(doc.id, Seq.empty)
    }.map(k => (k, 1L)).reduceByKey(_ + _).collectAsMap()

    joined.unpersist()

    keys.map { key =>
      val classIdx = classKeyToIdx(key)
      val count = classCounts.getOrElse(classIdx, 0L)

      if (count == 0) {
        key -> Vectors.sparse(vocabSize, Array.empty[Int], Array.empty[Double])
      } else {
        val centroidPairs = sumWeights
          .filter { case ((cIdx, _), _) => cIdx == classIdx }
          .map { case ((_, wordId), sumWeight) => (wordId, sumWeight / count) }
          .toSeq
          .sortBy(_._1)

        val indices = centroidPairs.map(_._1).toArray
        val values = centroidPairs.map(_._2).toArray
        key -> Vectors.sparse(vocabSize, indices, values)
      }
    }.toMap
  }

  def computeCentroid(
      positiveDocs: RDD[Document],
      tfidfById: RDD[(Long, TfidfDocument)],
      vocabSize: Int
  ): MLVector = {

    val positiveIds = positiveDocs.map(_.id)
    val count = positiveIds.count()

    if (count == 0) {
      return Vectors.sparse(vocabSize, Array.empty[Int], Array.empty[Double])
    }

    val positiveIdsKeyed = positiveIds.map(id => (id, ()))
    val tfidfPositive = tfidfById.join(positiveIdsKeyed).map { case (_, (tfidf, _)) => tfidf }

    val sumWeights = tfidfPositive
      .flatMap(_.weights.toSeq)
      .reduceByKey(_ + _)

    val centroidPairs = sumWeights
      .mapValues(_ / count)
      .sortBy(_._1)
      .collect()

    val indices = centroidPairs.map(_._1)
    val values = centroidPairs.map(_._2)

    Vectors.sparse(vocabSize, indices, values)
  }

  def magnitud_de_vector(doc: RDD[(Int, Double)]): Double = {
    math.sqrt(doc.map { case (_, valor) => valor * valor }.sum())
  }

  def producto_punto(doc1: RDD[(Int, Double)], doc2: RDD[(Int, Double)]): Double = {
    doc1.join(doc2).map { case (_, (v1, v2)) => v1 * v2 }.sum()
  }
}