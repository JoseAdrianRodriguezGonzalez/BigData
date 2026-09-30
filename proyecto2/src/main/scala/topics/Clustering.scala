package topics
import DataDocuments.{DocumentCluster, ReducedDocument}
import org.apache.spark.mllib.clustering.KMeans
import org.apache.spark.rdd.RDD
object Clustering {
  def build(
      documents: RDD[ReducedDocument],
      numCluster: Int = 10,
      maxIterations: Int = 20
  ): RDD[DocumentCluster] = {
    val model =
      KMeans.train(documents.map(_.features), numCluster, maxIterations)
    documents.map { document =>
      DocumentCluster(
        documentId = document.id,
        clusterId = model.predict(document.features)
      )
    }
  }
}
