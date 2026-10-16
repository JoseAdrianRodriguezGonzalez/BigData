package replica

import org.apache.spark.ml.classification.{LogisticRegression, LogisticRegressionModel}
import org.apache.spark.ml.evaluation.BinaryClassificationEvaluator
import org.apache.spark.ml.linalg.Vector
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._

case class BinaryModelResult(
    classKey: ClassKey,
    model: LogisticRegressionModel,
    trainPredictions: DataFrame,
    valPredictions: DataFrame,
    testPredictions: DataFrame,
    metrics: BinaryMetrics,
    trainingTimeMs: Long
)

case class BinaryMetrics(
    auc: Double,
    f1: Double,
    precision: Double,
    recall: Double,
    accuracy: Double
)

object BinaryModelTrainer {

  def trainAll(
      binaryDataPath: String = "data/binary",
      maxIter: Int = 100,
      regParam: Double = 0.01,
      tol: Double = 1e-6
  )(implicit spark: SparkSession): Map[ClassKey, BinaryModelResult] = {

    val classKeys = discoverClassKeys(binaryDataPath)

    classKeys.map { key =>
      key -> trainSingle(key, binaryDataPath, maxIter, regParam, tol)
    }.toMap
  }

  private def trainSingle(
      key: ClassKey,
      binaryDataPath: String,
      maxIter: Int,
      regParam: Double,
      tol: Double
  )(implicit spark: SparkSession): BinaryModelResult = {

    import spark.implicits._
    val keyStr = key.toString.replace(":", "_")

    val trainDF = spark.read.parquet(s"$binaryDataPath/$keyStr/train")
    val valDF = spark.read.parquet(s"$binaryDataPath/$keyStr/val")
    val testDF = spark.read.parquet(s"$binaryDataPath/$keyStr/test")

    val lr = new LogisticRegression()
      .setMaxIter(maxIter)
      .setRegParam(regParam)
      .setTol(tol)
      .setElasticNetParam(0.0)
      .setStandardization(true)
      .setFitIntercept(true)
      .setFeaturesCol("features")
      .setLabelCol("label")
      .setProbabilityCol("probability")
      .setRawPredictionCol("rawPrediction")
      .setPredictionCol("prediction")

    val startTime = System.currentTimeMillis()
    val model = lr.fit(trainDF)
    val trainingTimeMs = System.currentTimeMillis() - startTime

    val trainPreds = model.transform(trainDF)
      .select("documentId", "label", "probability", "rawPrediction", "prediction")

    val valPreds = model.transform(valDF)
      .select("documentId", "label", "probability", "rawPrediction", "prediction")

    val testPreds = model.transform(testDF)
      .select("documentId", "label", "probability", "rawPrediction", "prediction")

    println(s"  [$keyStr] trainPreds columns: ${trainPreds.columns.mkString(", ")}")
    println(s"  [$keyStr] valPreds columns: ${valPreds.columns.mkString(", ")}")
    println(s"  [$keyStr] testPreds columns: ${testPreds.columns.mkString(", ")}")

    val metrics = evaluateBinary(valPreds)

    println(f"  $keyStr%-30s AUC=${metrics.auc}%.4f F1=${metrics.f1}%.4f Acc=${metrics.accuracy}%.4f (${trainingTimeMs}ms)")

    BinaryModelResult(key, model, trainPreds, valPreds, testPreds, metrics, trainingTimeMs)
  }

  private def evaluateBinary(preds: DataFrame)(implicit spark: SparkSession): BinaryMetrics = {
    import spark.implicits._

    val aucEval = new BinaryClassificationEvaluator()
      .setLabelCol("label")
      .setRawPredictionCol("rawPrediction")
      .setMetricName("areaUnderROC")

    val f1Eval = new org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator()
      .setLabelCol("label")
      .setPredictionCol("prediction")
      .setMetricName("f1")

    val precEval = f1Eval.setMetricName("precisionByLabel")
    val recEval = f1Eval.setMetricName("recallByLabel")
    val accEval = f1Eval.setMetricName("accuracy")

    BinaryMetrics(
      auc = aucEval.evaluate(preds),
      f1 = f1Eval.evaluate(preds),
      precision = precEval.evaluate(preds),
      recall = recEval.evaluate(preds),
      accuracy = accEval.evaluate(preds)
    )
  }

  private def discoverClassKeys(path: String): Seq[ClassKey] = {
    import java.io.File
    val dir = new File(path)
    if (!dir.exists()) {
      println(s"Warning: Binary data path $path does not exist")
      return Seq.empty
    }
    val keys = dir.listFiles()
      .filter(_.isDirectory)
      .map(f => ClassKey.fromString(f.getName.replace("_", ":")))
      .toSeq
      .sortBy(_.toString)
    println(s"Discovered class keys from $path: ${keys.map(_.toString)}")
    keys
  }

  def persistModels(
      results: Map[ClassKey, BinaryModelResult],
      outputPath: String = "models/binary"
  ): Unit = {
    import java.io.File
    new File(outputPath).mkdirs()

    results.foreach { case (key, result) =>
      val keyStr = key.toString.replace(":", "_")
      result.model.write.overwrite().save(s"$outputPath/$keyStr")
    }
  }

  def persistPredictions(
      results: Map[ClassKey, BinaryModelResult],
      outputPath: String = "predictions/binary"
  ): Unit = {
    import java.io.File
    new File(outputPath).mkdirs()

    results.foreach { case (key, result) =>
      val keyStr = key.toString.replace(":", "_")
      result.trainPredictions.write.mode("overwrite").parquet(s"$outputPath/$keyStr/train")
      result.valPredictions.write.mode("overwrite").parquet(s"$outputPath/$keyStr/val")
      result.testPredictions.write.mode("overwrite").parquet(s"$outputPath/$keyStr/test")
    }
  }
}