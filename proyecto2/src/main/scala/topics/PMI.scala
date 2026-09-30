//Pointwise mutual information, este metodo o algoritmo permite calcular
//que tanto una bigrama pertenece a cierto topico
package topics
import DataDocuments.BowDocument
import org.apache.spark.rdd.RDD
object PMI {
  def build(
      documents: RDD[BowDocument],
      coOccurrences: RDD[((Int, Int), Long)]
  ): RDD[((Int, Int), Double)] = {
    val totalDocuments = documents.count()

    val documentFrequency = documents
      .flatMap { document =>
        document.counts.keys.map { wordId =>
          (wordId, 1L)
        }
      }
      .reduceByKey(_ + _)

    val wordProbabilities =
      documentFrequency.mapValues { df =>
        df.toDouble / totalDocuments.toDouble
      }

    val pairProbabilities =
      coOccurrences.mapValues { count =>
        count.toDouble / totalDocuments.toDouble
      }

    val pairWithWordProbabilities =
      coOccurrences
        .map { case ((word1, word2), count) =>
          (word1, (word2, count))
        }
        .join(wordProbabilities)

    val withSecondWord =
      pairWithWordProbabilities
        .map { case (word1, ((word2, count), probability1)) =>
          (word2, (word1, count, probability1))
        }
        .join(wordProbabilities)

    withSecondWord.map {
      case (word2, ((word1, count, probability1), probability2)) =>

        val probabilityPair =
          count.toDouble / totalDocuments.toDouble

        val pmi =
          math.log(
            probabilityPair /
              (probability1 * probability2)
          )

        ((word1, word2), pmi)
    }
  }
}
