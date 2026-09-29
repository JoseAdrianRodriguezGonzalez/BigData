package vocabulary
import DataDocuments.{BowDocument, TfidfDocument}
import org.apache.spark.rdd.RDD
import javax.print.Doc
object Tfidf {
  def build(Documents: RDD[BowDocument]): RDD[TfidfDocument] = {
    val totalDocuments = Documents.count() // contamos el total
    // Inicializamos el calulo de frecuencia para los documentos y con
    // reduceByKey hacemos el conteo
    val documentFrequency = Documents
      .flatMap { document =>
        document.counts.keys.map { wordId =>
          (wordId, 1L)
        }
      }
      .reduceByKey(_ + _)
    val idf = documentFrequency.mapValues { df =>
      math.log(totalDocuments.toDouble / df.toDouble)
    }
    val tf = Documents.flatMap { document =>
      document.counts.map { case (wordId, frequency) =>
        (wordId, (document.id, frequency.toDouble))
      }
    }
    val tfidf = tf.join(idf).map {
      case (wordId, ((documentId, termFrequency), inverseDocumentFrequency)) =>
        (documentId, (wordId, termFrequency * inverseDocumentFrequency))
    }
    tfidf.groupByKey().map { case (documenId, weights) =>
      TfidfDocument(id = documenId, weights = weights.toMap)
    }
  }
}
