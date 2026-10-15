package replica

import org.apache.spark.sql.SparkSession
import DataDocuments.Document
import vocabulary.{Vocabulary, BagOfWords, Tfidf}
import preprocessing.{
  BasicTextNormalizer, TextPipeline, BasicTokenizer,
  SpanishStopwordFilter, BasicTokenizerFilter
}
import org.apache.spark.ml.feature.IndexToString
import org.apache.spark.rdd.RDD
import java.io.File

object TestPipeline {

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("TestPipeline")
      .master("local[*]")
      .getOrCreate()

    try {
      runTestPipeline(sampleFraction = 0.01)(spark)
    } finally {
      spark.stop()
    }
  }

  def runTestPipeline(
      dataPath: String = "data/Rest-Mex_2025_train.csv",
      binaryDataPath: String = "data/binary_test",
      modelOutputPath: String = "models_test",
      sampleFraction: Double = 0.01
  )(implicit spark: SparkSession): Unit = {

    import spark.implicits._

    println(s"=== Loading data (sampling ${sampleFraction * 100}%) ===")
    val reviews = spark.read
      .option("header", "true").option("inferSchema", "true")
      .option("multiLine", "true").option("escape", "\"")
      .csv(dataPath)

    val sampledReviews = reviews.sample(withReplacement = false, sampleFraction, 42)
    println(s"Sampled ${sampledReviews.count()} reviews")

    val documents = sampledReviews.rdd.zipWithIndex().map { case (row, idx) =>
      Document(
        id = idx,
        title = row.getAs[String]("Title"),
        text = row.getAs[String]("Review"),
        polarity = row.getAs[Double]("Polarity"),
        town = "",
        region = "",
        documentType = row.getAs[String]("Type")
      )
    }.cache()

    println(s"Cached ${documents.count()} documents")

    val pipeline = new TextPipeline(
      new BasicTextNormalizer(), new BasicTokenizer(),
      new SpanishStopwordFilter(), new BasicTokenizerFilter()
    )

    val tokenized = documents.map(pipeline.process)
    val vocab = Vocabulary.build(tokenized, 2)
    println(s"Vocabulary size: ${vocab.tokenToId.size}")

    val bow = BagOfWords.build(tokenized, vocab)
    val tfidf = Tfidf.build(bow)

    println("=== Computing 8 centroids (5 polarity + 3 type) ===")
    val centroids = Replica_tfidf.obtenerCentroidesPolarityType(documents)
    println(s"Computed ${centroids.size} centroids:")
    centroids.foreach { case (key, vec) =>
      println(f"  $key%-30s dim=${vec.size} nnz=${vec.numNonzeros} norm=${math.sqrt(vec.toArray.map(v => v*v).sum)}%.4f")
    }

    println("=== Building binary datasets (70/20/10) with hard negative mining ===")
    val binaryDatasets = NegativeSubsampling.buildBinaryDatasets(
      documents, tfidf, centroids, 0.7, 0.2, 0.1, 42
    )

    println("=== Binary dataset statistics ===")
    binaryDatasets.foreach { case (key, ds) =>
      println(f"  ${key.toString}%-30s trainPos=${ds.posTrainCount} trainNeg=${ds.negTrainCount} valPos=${ds.posValCount} valNeg=${ds.negValCount} testPos=${ds.posTestCount} testNeg=${ds.negTestCount}")
    }

    println("=== Persisting binary datasets ===")
    new File(binaryDataPath).mkdirs()
    binaryDatasets.foreach { case (key, ds) =>
      val keyStr = key.toString.replace(":", "_")
      val trainPath = s"$binaryDataPath/$keyStr/train"
      val valPath = s"$binaryDataPath/$keyStr/val"
      val testPath = s"$binaryDataPath/$keyStr/test"

      ds.train.map(lp => (lp.label, lp.features, lp.documentId))
        .toDF("label", "features", "documentId")
        .write.mode("overwrite").parquet(trainPath)

      ds.validation.map(lp => (lp.label, lp.features, lp.documentId))
        .toDF("label", "features", "documentId")
        .write.mode("overwrite").parquet(valPath)

      ds.test.map(lp => (lp.label, lp.features, lp.documentId))
        .toDF("label", "features", "documentId")
        .write.mode("overwrite").parquet(testPath)

      println(f"  Saved $keyStr")
    }

    println("=== Training 8 binary LogisticRegression models ===")
    val binaryResults = BinaryModelTrainer.trainAll(binaryDataPath)

    println("=== Persisting binary models and predictions ===")
    BinaryModelTrainer.persistModels(binaryResults, s"$modelOutputPath/binary")
    BinaryModelTrainer.persistPredictions(binaryResults, s"predictions/binary_test")

    val docsDF = documentsToDataFrame(documents)

    println("\n=== Building meta-features for Polarity (5 classes) ===")
    val metaPolarity = MetaFeatureBuilder.build(binaryResults, docsDF, MetaFeatureBuilder.PolarityTask)
    println(s"Polarity meta-features: train=${metaPolarity.train.count()}, val=${metaPolarity.validation.count()}, test=${metaPolarity.test.count()}")

    println("\n=== Training Fusion MLP for Polarity [8, 10x10, 5] ===")
    val fusionPolarity = FusionMLP.train(metaPolarity, numClasses = 5)
    FusionMLP.printMetrics("Polarity", fusionPolarity.trainMetrics, "Train")
    FusionMLP.printMetrics("Polarity", fusionPolarity.valMetrics, "Val")
    FusionMLP.printMetrics("Polarity", fusionPolarity.testMetrics, "Test")

    println("\n=== Building meta-features for Type (3 classes) ===")
    val metaType = MetaFeatureBuilder.build(binaryResults, docsDF, MetaFeatureBuilder.TypeTask)
    println(s"Type meta-features: train=${metaType.train.count()}, val=${metaType.validation.count()}, test=${metaType.test.count()}")

    println("\n=== Training Fusion MLP for Type [8, 10x10, 3] ===")
    val labelConverter = metaType.labelIndexer.map { idx =>
      new IndexToString()
        .setInputCol("prediction")
        .setOutputCol("predictedLabel")
        .setLabels(idx.labels)
    }.get
    val fusionType = FusionMLP.trainWithLabelConverter(metaType, numClasses = 3, labelConverter)
    FusionMLP.printMetrics("Type", fusionType.trainMetrics, "Train")
    FusionMLP.printMetrics("Type", fusionType.valMetrics, "Val")
    FusionMLP.printMetrics("Type", fusionType.testMetrics, "Test")

    println("\n=== Saving final fusion models ===")
    new File(modelOutputPath).mkdirs()
    fusionPolarity.model.write.overwrite().save(s"$modelOutputPath/fusion_polarity")
    fusionType.model.write.overwrite().save(s"$modelOutputPath/fusion_type")

    println("\n=== TEST PIPELINE COMPLETED SUCCESSFULLY ===")
    println(f"Polarity Test F1 Macro: ${fusionPolarity.testMetrics.f1Macro}%.4f")
    println(f"Type Test F1 Macro:     ${fusionType.testMetrics.f1Macro}%.4f")
  }

  private def documentsToDataFrame(documents: RDD[Document])(implicit spark: SparkSession) = {
    import spark.implicits._
    documents.map { doc =>
      (doc.id, doc.title, doc.text, doc.polarity, doc.documentType)
    }.toDF("documentId", "Title", "Review", "Polarity", "Type")
  }
}