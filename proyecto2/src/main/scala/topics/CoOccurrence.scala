  //Calculo de coocurrencia entre dos palabras o bigramas
package topics
import DataDocuments.TfidfDocument
import org.apache.spark.rdd.RDD
object CoOccurrence {

  def build(documents: RDD[TfidfDocument],topK: Int = 20): RDD[((Int, Int), Long)] = {

    documents.flatMap { document =>

      val words =
        document.weights.toSeq
          .sortBy { case (_, weight) => -weight }
          .take(topK)
          .map(_._1)
          .sorted

      for {
        i <- words.indices
        j <- (i + 1) until words.length
      } yield {
        ((words(i), words(j)), 1L)
      }
    }
    .reduceByKey(_ + _)
  }
}
