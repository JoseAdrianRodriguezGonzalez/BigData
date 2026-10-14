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

    val allKeys = ClassKey.allKeys(documents)

    val centroids = allKeys.map { key =>
      val positiveDocs = docsById.filter { case (_, doc) => ClassKey.matches(doc, key) }.values
      val centroid = computeCentroid(positiveDocs, tfidfById, vocabSize)
      key -> centroid
    }.toMap

    centroids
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