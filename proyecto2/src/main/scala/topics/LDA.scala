package topics

import DataDocuments.BowDocument
import org.apache.spark.mllib.clustering.LDA
import org.apache.spark.mllib.linalg.Vectors
import org.apache.spark.rdd.RDD
import DataDocuments.VocabularyData
import DataDocuments.Topic

object LDAModel {

  def build(
      documents: RDD[BowDocument],
      vocabularySize: Int,
      numTopics: Int = 10,
      maxIterations: Int = 20
  ) = {

    val ldaDocuments = documents.map { document =>
      val indices = document.counts.keys.toArray.sorted

      val values = indices.map { wordId =>
        document.counts(wordId).toDouble
      }

      val vector = Vectors.sparse(vocabularySize, indices, values)
      (document.id, vector)
    }

    val lda = new LDA().setK(numTopics).setMaxIterations(maxIterations)

    lda.run(ldaDocuments)
  }
  def extractTopics(
      model: org.apache.spark.mllib.clustering.LDAModel,
      vocabulary: VocabularyData,
      wordsPerTopic: Int
  ): Seq[Topic] = {
    model
      .describeTopics(wordsPerTopic)
      .zipWithIndex
      .map { case ((wordsId, weights), topicId) =>
        val words = wordsId.zip(weights).map { case (wordId, weight) =>
          vocabulary.idToToken(wordId) -> weight
        }
        Topic(id = topicId, words = words)
      }
      .toSeq

  }
}
