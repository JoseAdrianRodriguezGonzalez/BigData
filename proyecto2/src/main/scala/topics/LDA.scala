package topics

import DataDocuments.BowDocument
import org.apache.spark.mllib.clustering.LDA
import org.apache.spark.mllib.linalg.Vectors
import org.apache.spark.rdd.RDD

object LDAModel {

  def build(
      documents: RDD[BowDocument],
      vocabularySize: Int,
      numTopics: Int = 10,
      maxIterations: Int = 20
  ) = {

    val ldaDocuments = documents.map { document =>
      val indices =
        document.counts.keys.toArray.sorted

      val values =
        indices.map { wordId =>
          document.counts(wordId).toDouble
        }

      val vector =
        Vectors.sparse(
          vocabularySize,
          indices,
          values
        )

      (document.id, vector)
    }

    val lda =
      new LDA()
        .setK(numTopics)
        .setMaxIterations(maxIterations)

    lda.run(ldaDocuments)
  }
}
