import org.apache.spark.sql.SparkSession
import DataDocuments.Document
import preprocessing.{
  BasicTextNormalizer,
  TextPipeline,
  BasicTokenizer,
  SpanishStopwordFilter,
  BasicTokenizerFilter
}
import vocabulary.Vocabulary
object Main {
  def main(args: Array[String]): Unit = {
    // configruaicon inicial de spark
    val spark = SparkSession
      .builder()
      .appName("TopicModelling")
      .master("local[*]")
      .getOrCreate()
    val reviews = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .option("multiLine", "true")
      .option("escape", "\"")
      .csv("data/restmex.csv")
    reviews.printSchema()

    val documents = reviews.rdd.zipWithIndex().map { case (row, index) =>
      Document(
        id = index,
        title = row.getAs[String]("Title"),
        text = row.getAs[String]("Review"),
        polarity = row.getAs[Double]("Polarity"),
        town = row.getAs[String]("Town"),
        region = row.getAs[String]("Region"),
        documentType = row.getAs[String]("Type")
      )
    }
    // Lee y formate a RDD
    documents.take(10).foreach(println)
    // Aplica una peque;a normalizacion
    // Tokenizacion
    val normalizer = new BasicTextNormalizer()
    val tokenizer = new BasicTokenizer()
    val stopwords = new SpanishStopwordFilter()
    val filterTokens = new BasicTokenizerFilter()
    val pipeline =
      new TextPipeline(normalizer, tokenizer, stopwords, filterTokens)
    val tokenizedDocuments = documents.map(pipeline.process)
    tokenizedDocuments.take(10).foreach(println)
    val vocabulary = Vocabulary.build(tokenizedDocuments, 2)
    println(s"Vocabulary size ${vocabulary.tokenToId.size}")
    vocabulary.tokenToId.toSeq.sortBy(_._2).take(20).foreach {
      case (token, id) => println(s"$id ->$token")
    }

    spark.stop()
  }

}
