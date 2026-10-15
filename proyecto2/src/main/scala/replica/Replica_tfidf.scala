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
    computeCentroids(documents, ClassKey.allKeys)
  }

  def obtenerCentroidesPolarityType(
      documents: RDD[Document]
  ): Map[ClassKey, MLVector] = {
    computeCentroids(documents, ClassKey.polarityAndTypeKeys)
  }

  private def computeCentroids(
      documents: RDD[Document],
      keyExtractor: RDD[Document] => Seq[ClassKey]
  ): Map[ClassKey, MLVector] = {

    val normalizer = new BasicTextNormalizer()
    val tokenizer = new BasicTokenizer()
    val stopwords = new SpanishStopwordFilter()
    val filterTokens = new BasicTokenizerFilter()
    val pipeline = new TextPipeline(normalizer, tokenizer, stopwords, filterTokens)

    val tokenizedDocs = documents.map(pipeline.process)
    val vocabulary = Vocabulary.build(tokenizedDocs, 2)
    val bagOfWordsDocs = BagOfWords.build(tokenizedDocs, vocabulary)
    val tfidfDocs = Tfidf.build(bagOfWordsDocs)

    val vocabSize = vocabulary.tokenToId.size
    val numPartitions = documents.getNumPartitions

    val tfidfById = tfidfDocs.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions))
    val docsById = documents.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions))

    val joined = docsById.join(tfidfById).values

    val keys = keyExtractor(documents)
    val classKeyToIdx = keys.zipWithIndex.toMap
    val idxToKey = classKeyToIdx.map(_.swap)
    val numClasses = keys.length

    val broadcastKeyMap = documents.sparkContext.broadcast(classKeyToIdx)

    val classWordWeights = joined.flatMap { case (doc, tfidf) =>
      val docClassIdxs = keys.filter(k => ClassKey.matches(doc, k)).map(broadcastKeyMap.value)
      docClassIdxs.flatMap { classIdx =>
        tfidf.weights.map { case (wordId, weight) => ((classIdx, wordId), weight) }
      }
    }

    val sumWeights = classWordWeights.reduceByKey(_ + _).collectAsMap()
    val classCounts = joined
      .flatMap { case (doc, _) =>
        keys.filter(k => ClassKey.matches(doc, k)).map(broadcastKeyMap.value)
      }
      .map(k => (k, 1L))
      .reduceByKey(_ + _)
      .collectAsMap()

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