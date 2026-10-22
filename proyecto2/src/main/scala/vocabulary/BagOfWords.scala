package vocabulary
import DataDocuments.{BowDocument, TokenizedDocument, VocabularyData}
import org.apache.spark.rdd.RDD
object BagOfWords {
  def build(
      documents: RDD[TokenizedDocument],
      vocabulary: VocabularyData
  ): RDD[BowDocument] = {
    documents.map { document =>
      val counts = document.tokens
        .flatMap(vocabulary.tokenToId.get)
        .groupBy(identity)
        .view
        .map { case (id, occurences) =>
          id -> occurences.size
        }
        .toMap
      BowDocument(
        id = document.id,
        counts = counts
      )
    }
  }
}
