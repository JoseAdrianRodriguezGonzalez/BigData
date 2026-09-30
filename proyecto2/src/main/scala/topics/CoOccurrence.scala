package topics 
import DataDocuments.BowDocument
import org.apache.spark.rdd.RDD
object CoOccurrence{
  def build (documents:RDD[BowDocument]):RDD[((Int,Int),Long)]={
    documents.flatMap { document=> 
      val words =document.counts.keys.toSeq.sorted 
      for

    }
  }
}
