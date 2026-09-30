package topics
import org.apache.spark.rdd.RDD
import DataDocuments.{BowDocument, DocumentCluster, Topic, VocabularyData}
object TopicExtraction {
  def cTfidf(
      clusters: RDD[DocumentCluster],
      documents: RDD[BowDocument],
      vocabulary: VocabularyData,
      wordsPerTopic: Int = 10
  ): Seq[Topic] = {
    val documentsWithClusters = clusters
      .map(cluster => (cluster.documentId, cluster.clusterId))
      .join(documents.map(document => (document.id, document.counts)))
    val clusterWordCounts = documentsWithClusters
      .flatMap { case (_, (clusterId, counts)) =>
        counts.map { case (wordId, count) =>
          ((clusterId, wordId), count.toLong)
        }
      }
      .reduceByKey(_ + _)
    val clusterTotal = clusterWordCounts
      .map { case ((clusterId, _), count) =>
        (clusterId, count)
      }
      .reduceByKey(_ + _)
    val clusterDocumentFrequency = clusterWordCounts
      .map { case ((clusterId, wordId), _) =>
        (wordId, 1L)
      }
      .reduceByKey(_ + _)
    val numberOfClusters = clusters.map(_.clusterId).distinct().count()
    val idf = clusterDocumentFrequency.mapValues { df =>
      math.log(numberOfClusters.toDouble / df.toDouble)
    }
    val scores = clusterWordCounts
      .map { case ((clusterId, wordId), count) =>
        (clusterId, (wordId, count))
      }
      .join(clusterTotal)
      .map { case (clusterId, ((wordId, count), total)) =>
        (wordId, (clusterId, count.toDouble / total.toDouble))
      }
      .join(idf)
      .map { case (wordId, ((clusterId, ctf), inverseDocumentFrequency)) =>
        (clusterId, (wordId, ctf * inverseDocumentFrequency))
      }

    // palabras principales
    scores.groupByKey().map { case (clusterId, words) =>
      val topWords =
        words.toSeq.sortBy { case (_, score) => -score }.take(wordsPerTopic)
      Topic(
        id = clusterId,
        words = topWords.map { case (wordId, score) =>
          vocabulary.idToToken(wordId) -> score
        }
      )
    }
  }.collect().toSeq

}
