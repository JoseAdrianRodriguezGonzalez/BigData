package vocabulary
import DataDocuments.{BowDocument, TfidfDocument}
import org.apache.spark.rdd.RDD
import org.apache.spark.mllib.linalg.{Vector, Vectors}

object Tfidf {

  def build(documents: RDD[BowDocument]): RDD[TfidfDocument] = {
    val (tfidfDocs, _) = buildWithIDF(documents)
    tfidfDocs
  }

  def buildWithIDF(documents: RDD[BowDocument]): (RDD[TfidfDocument], Map[Int, Double]) = {
    val totalDocuments = documents.count()
    val documentFrequency = documents
      .flatMap { document =>
        document.counts.keys.map { wordId => (wordId, 1L) }
      }
      .reduceByKey(_ + _)
    val idf = documentFrequency.mapValues { df =>
      math.log(totalDocuments.toDouble / df.toDouble)
    }.collectAsMap().toMap

    val tfidfDocs = applyIDF(documents, idf)
    (tfidfDocs, idf)
  }

  def applyIDF(documents: RDD[BowDocument], idf: Map[Int, Double]): RDD[TfidfDocument] = {
    val tf = documents.flatMap { document =>
      document.counts.map { case (wordId, frequency) =>
        (wordId, (document.id, frequency.toDouble))
      }
    }
    val tfidf = tf.map { case (wordId, (documentId, termFrequency)) =>
      val idfValue = idf.getOrElse(wordId, 0.0)
      (documentId, (wordId, termFrequency * idfValue))
    }
    tfidf.groupByKey().map { case (documentId, weights) =>
      TfidfDocument(id = documentId, weights = weights.toMap)
    }
  }

  def idfToVector(idf: Map[Int, Double], vocabSize: Int): Vector = {
    val indices = idf.keys.toArray.sorted
    val values = indices.map(idf)
    Vectors.sparse(vocabSize, indices, values)
  }

  def vectorToIDF(vector: Vector): Map[Int, Double] = {
    vector match {
      case sv: org.apache.spark.mllib.linalg.SparseVector =>
        sv.indices.zip(sv.values).toMap
      case dv: org.apache.spark.mllib.linalg.DenseVector =>
        dv.values.zipWithIndex.filter(_._1 != 0.0).map(_.swap).toMap
    }
  }
}
