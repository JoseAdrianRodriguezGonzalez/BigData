package replica

import org.apache.spark.sql.SparkSession
import DataDocuments.{Document, TfidfDocument}
import vocabulary.{Vocabulary, BagOfWords, Tfidf}
import preprocessing.{
  BasicTextNormalizer,
  TextPipeline,
  BasicTokenizer,
  SpanishStopwordFilter,
  BasicTokenizerFilter
}
import org.apache.spark.rdd.RDD

object ReplicationPipeline {

  def main(args: Array[String]): Unit = {
    val spark = SparkSession
      .builder()
      .appName("ReplicationPipeline")
      .master("local[*]")
      .getOrCreate()

    try {
      runFullPipeline()(spark)
    } finally {
      spark.stop()
    }
  }

  def runFullPipeline(
      dataPath: String = "data/Rest-Mex_2025_train.csv",
      outputPath: String = "data/binary"
  )(implicit spark: SparkSession): Map[ClassKey, BinaryDataset] = {

    import spark.implicits._

    println("=== Reading data ===")
    val reviews = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .option("multiLine", "true")
      .option("escape", "\"")
      .csv(dataPath)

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

    println("=== Preprocessing ===")
    val normalizer = new BasicTextNormalizer()
    val tokenizer = new BasicTokenizer()
    val stopwords = new SpanishStopwordFilter()
    val filterTokens = new BasicTokenizerFilter()
    val pipeline = new TextPipeline(normalizer, tokenizer, stopwords, filterTokens)

    val tokenizedDocs = documents.map(pipeline.process)
    val vocabulary = Vocabulary.build(tokenizedDocs, 2)
    println(s"Vocabulary size: ${vocabulary.tokenToId.size}")

    val bowDocuments = BagOfWords.build(tokenizedDocs, vocabulary)
    val tfidfDocs = Tfidf.build(bowDocuments)

    println("=== Computing 48-class centroids (Issue #30) ===")
    val centroids = Replica_tfidf.obtenerCentroidesTodasClases(documents)
    println(s"Computed ${centroids.size} centroids")
    centroids.foreach { case (key, vec) =>
      println(f"  $key%-30s dim=${vec.size} nnz=${vec.numNonzeros} norm=${math.sqrt(vec.toArray.map(v => v*v).sum)}%.4f")
    }

    println("=== Building binary datasets with hard negative mining (Issue #31) ===")
    val binaryDatasets = NegativeSubsampling.buildBinaryDatasets(
      documents, tfidfDocs, centroids
    )

    println("=== Binary dataset statistics ===")
    binaryDatasets.foreach { case (key, ds) =>
      println(f"  $key%-30s trainPos=${ds.posTrainCount} trainNeg=${ds.negTrainCount} testPos=${ds.testPos.count()} testNeg=${ds.testNeg.count()}")
    }

    println("=== Persisting binary datasets ===")
    import java.io.File
    new File(outputPath).mkdirs()

    binaryDatasets.foreach { case (key, ds) =>
      val keyStr = key.toString.replace(":", "_")
      val trainPath = s"$outputPath/$keyStr/train"
      val testPath = s"$outputPath/$keyStr/test"

      ds.train.map(lp => (lp.label, lp.features, lp.documentId))
        .toDF("label", "features", "documentId")
        .write.mode("overwrite").parquet(trainPath)

      ds.test.map(lp => (lp.label, lp.features, lp.documentId))
        .toDF("label", "features", "documentId")
        .write.mode("overwrite").parquet(testPath)

      println(f"  Saved $keyStr to $trainPath and $testPath")
    }

    println("=== Pipeline completed successfully ===")
    binaryDatasets
  }
}