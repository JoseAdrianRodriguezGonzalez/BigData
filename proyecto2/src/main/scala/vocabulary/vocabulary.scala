package vocabulary
import DataDocuments.TokenizedDocument
import DataDocuments.VocabularyData
import org.apache.spark.rdd.RDD
object Vocabulary {
  def build(
      documents: RDD[TokenizedDocument],
      minFrequency: Long = 1
  ): VocabularyData = {
    val termFrequencies = documents
      .flatMap(_.tokens)
      .map(token => (token, 1L))
      .reduceByKey(_ + _)
      .filter { case (_, frequency) =>
        frequency >= minFrequency
      }
    val terms =
      termFrequencies
        .sortBy { case (token, frequency) =>
          (-frequency, token)
        }
        .keys
        .collect()
    val tokenToId = terms.zipWithIndex.map { case (token, index) =>
      token -> index.toInt
    }.toMap
    val idToToken = tokenToId.map { case (token, id) =>
      id -> token
    }
    VocabularyData(
      tokenToId = tokenToId,
      idToToken = idToToken
    )
  }
}
