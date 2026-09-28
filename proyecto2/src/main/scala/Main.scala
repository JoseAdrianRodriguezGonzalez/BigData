import org.apache.spark.sql.SparkSession
import DataDocuments.Document
import preprocessing.BasicTextNormalizer
import preprocessing.TextPipeline 
object Main {
  def main(args: Array[String]): Unit = {
    //configruaicon inicial de spark 
    val spark = SparkSession.builder().appName("TopicModelling").master("local[*]").getOrCreate()
    val reviews = spark.read.option("header","true").option("MultiLine","true").option("inferSchema","true")
    .csv("data/restmex.csv")
    val documents =reviews.rdd.zipWithIndex().map{
      case(row,index)=>
        Document(
          id=index,
          title =row.getAs[String]("Title"),
          text = row.getAs[String]("Review"),
          polarity = row.getAs[String]("Polarity").toDouble,
          town = row.getAs[String]("Town"),
          region = row.getAs[String]("Region"),
          documentType = row.getAs[String]("Type")
        )
    }

    documents.take(10).foreach(println)
    val normalizer =new BasicTextNormalizer()
    val pipeline =new TextPipeline(normalizer)
    val processedDocuments=documents.map(pipeline.process)
    processedDocuments.take(10).foreach(println)
    spark.stop()
  }
  
}
