package topics

import org.apache.spark.rdd.RDD
import DataDocuments.TfidfDocument
import DataDocuments.DocumentCluster
import DataDocuments.BowDocument
import DataDocuments.VocabularyData
import DataDocuments.Topic
object BertfreeEmbedding {
  def build(
      tfidfDocument: RDD[TfidfDocument],
      vocabularySize: Int,
      dimensions: Int = 100,
      numClusters: Int = 10
  ) = {
    val reduced = SVD.build(tfidfDocument, vocabularySize, dimensions)
    val clustered = Clustering.build(reduced, numClusters)
    clustered
  }
  def extractTopics(
      clusters: RDD[DocumentCluster],
      bowDocuments: RDD[BowDocument],
      vocabulary: VocabularyData,
      wordsPerTopic: Int = 10
  ): Seq[Topic] = {
    TopicExtraction.cTfidf(clusters, bowDocuments, vocabulary, wordsPerTopic)
  }
}
