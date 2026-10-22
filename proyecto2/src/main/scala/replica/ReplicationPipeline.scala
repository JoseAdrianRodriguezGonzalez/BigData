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
import java.io.File

object ReplicationPipeline {

  def main(args: Array[String]): Unit = {
    val spark = SparkSession
      .builder()
      .appName("ReplicationPipeline")
      .master("local[*]")
      .getOrCreate()
spark.sparkContext.setLogLevel("WARN")
    try {
      runFullPipeline()(spark)
    } finally {
      spark.stop()
    }
  }

  def runFullPipeline(
      dataPath: String = "data/Rest-Mex_2025_train.csv",
      outputPath: String = "data/binary"
  )(implicit spark: SparkSession): Map[ClassKey, BinaryDataset3Way] = {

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

    println("=== Computing 8 centroids (polarity + type only) ===")
    val centroids = Replica_tfidf.obtenerCentroidesPolarityType(documents)
    println(s"Computed ${centroids.size} centroids")
    centroids.foreach { case (key, vec) =>
      println(f"  $key%-30s dim=${vec.size} nnz=${vec.numNonzeros} norm=${math.sqrt(vec.toArray.map(v => v*v).sum)}%.4f")
    }

    println("=== Building binary datasets with hard negative mining (70/20/10) ===")
    val binaryDatasets = NegativeSubsampling.buildBinaryDatasets(
      documents, tfidfDocs, centroids, 0.7, 0.2, 0.1, 42
    )

    println("=== Binary dataset statistics ===")
    binaryDatasets.foreach { case (key, ds) =>
      println(f"  ${key.toString}%-30s trainPos=${ds.posTrainCount} trainNeg=${ds.negTrainCount} valPos=${ds.posValCount} valNeg=${ds.negValCount} testPos=${ds.posTestCount} testNeg=${ds.negTestCount}")
    }

    println("=== Persisting binary datasets ===")
    new File(outputPath).mkdirs()

    binaryDatasets.foreach { case (key, ds) =>
      val keyStr = key.toString.replace(":", "_")
      val trainPath = s"$outputPath/$keyStr/train"
      val valPath = s"$outputPath/$keyStr/val"
      val testPath = s"$outputPath/$keyStr/test"

      ds.train.map(lp => (lp.label, lp.features, lp.documentId))
        .toDF("label", "features", "documentId")
        .write.mode("overwrite").parquet(trainPath)

      ds.validation.map(lp => (lp.label, lp.features, lp.documentId))
        .toDF("label", "features", "documentId")
        .write.mode("overwrite").parquet(valPath)

      ds.test.map(lp => (lp.label, lp.features, lp.documentId))
        .toDF("label", "features", "documentId")
        .write.mode("overwrite").parquet(testPath)

      println(f"  Saved $keyStr to $trainPath, $valPath, $testPath")
    }

    println("=== Pipeline completed successfully ===")
    binaryDatasets
  }
}
