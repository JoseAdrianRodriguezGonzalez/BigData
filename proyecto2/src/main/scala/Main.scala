import org.apache.spark.sql.SparkSession
import DataDocuments.Document
import topics.LDAModel
import preprocessing.{
  BasicTextNormalizer,
  TextPipeline,
  BasicTokenizer,
  SpanishStopwordFilter,
  BasicTokenizerFilter
}
import vocabulary.{Vocabulary, BagOfWords, Tfidf}
import topics.BertfreeEmbedding
import replica.{Replica_tfidf, ClassKey}
import org.apache.spark.broadcast.Broadcast

object Main {
  def main(args: Array[String]): Unit = {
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
      .csv("data/Rest-Mex_2025_train.csv")
    reviews.printSchema()

    val sc = spark.sparkContext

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

    val normalizer = new BasicTextNormalizer()
    val tokenizer = new BasicTokenizer()
    val stopwords = new SpanishStopwordFilter()
    val filterTokens = new BasicTokenizerFilter()
    val pipeline = new TextPipeline(normalizer, tokenizer, stopwords, filterTokens)
    val tokenizedDocuments = documents.map(pipeline.process)

    val vocabulary = Vocabulary.build(tokenizedDocuments, 2)
    println(s"Vocabulary size ${vocabulary.tokenToId.size}")
    vocabulary.tokenToId.toSeq.sortBy(_._2).take(20).foreach {
      case (token, id) => println(s"$id ->$token")
    }
    val bowDocuments = BagOfWords.build(tokenizedDocuments, vocabulary)
    val tfidf = Tfidf.build(bowDocuments)
    tfidf.take(5).foreach(println)

    println("\n=== Computing 48-class centroids ===")
    val centroids = Replica_tfidf.obtenerCentroidesTodasClases(documents)
    println(s"Computed ${centroids.size} centroids")
    centroids.foreach { case (key, vec) =>
      println(f"  $key%-30s dim=${vec.size} nnz=${vec.numNonzeros} norm=${math.sqrt(vec.toArray.map(v => v*v).sum)}%.4f")
    }

    val centroidsBC = sc.broadcast(centroids)

    println("\n=== Bertfree Embedding ===")
    val clusters = BertfreeEmbedding.build(
      tfidf,
      vocabulary.tokenToId.size,
      dimensions = 100,
      numClusters = 10
    )
    val topics = BertfreeEmbedding.extractTopics(
      clusters,
      bowDocuments,
      vocabulary,
      wordsPerTopic = 10
    )
    topics.foreach { topic =>
      println(s"\nTopic ${topic.id}")
      topic.words.foreach { case (word, score) =>
        println(f" $word%-20s $score%.4f")
      }
    }

    spark.stop()
  }
}