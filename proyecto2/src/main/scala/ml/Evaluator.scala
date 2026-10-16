package ml

import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator
import org.apache.spark.mllib.evaluation.MulticlassMetrics
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types._
import org.apache.spark.rdd.RDD
import org.apache.spark.rdd.RDD.rddToPairRDDFunctions

object Evaluator {

  case class MetricResult(
    accuracy: Double,
    f1Weighted: Double,
    f1Macro: Double,
    precisionWeighted: Double,
    precisionMacro: Double,
    recallWeighted: Double,
    recallMacro: Double,
    f1PerClass: Map[Double, Double],
    precisionPerClass: Map[Double, Double],
    recallPerClass: Map[Double, Double],
    confusionMatrix: Array[Array[Long]]
  )

  case class EvaluationConfig(
    labelCol: String = "label",
    predictionCol: String = "prediction",
    probabilityCol: String = "probability",
    metrics: Seq[String] = Seq("accuracy", "f1", "weightedPrecision", "weightedRecall", "precision", "recall")
  )

  def evaluate(
      predictions: DataFrame,
      config: EvaluationConfig = EvaluationConfig()
  ): Map[String, Double] = {
    val results = config.metrics.map { metric =>
      val evaluator = new MulticlassClassificationEvaluator()
        .setLabelCol(config.labelCol)
        .setPredictionCol(config.predictionCol)
        .setMetricName(metric)
      metric -> evaluator.evaluate(predictions)
    }.toMap
    results
  }

  def evaluateDetailed(
      predictions: DataFrame,
      config: EvaluationConfig = EvaluationConfig()
  ): MetricResult = {
    val spark = predictions.sparkSession
    import spark.implicits._

    val labelCol = config.labelCol
    val predictionCol = config.predictionCol

    val evaluator = new MulticlassClassificationEvaluator()
      .setLabelCol(labelCol)
      .setPredictionCol(predictionCol)

    val accuracy = evaluator.setMetricName("accuracy").evaluate(predictions)
    val f1Weighted = evaluator.setMetricName("f1").evaluate(predictions)
    val precisionWeighted = evaluator.setMetricName("weightedPrecision").evaluate(predictions)
    val recallWeighted = evaluator.setMetricName("weightedRecall").evaluate(predictions)

    val predictionAndLabels = predictions
      .select(predictionCol, labelCol)
      .as[(Double, Double)]
      .rdd
      .map { case (pred, label) => (pred, label) }

    val metrics = new MulticlassMetrics(predictionAndLabels)

    val labels = metrics.labels
    val f1PerClass = labels.map(l => l -> metrics.fMeasure(l)).toMap
    val precisionPerClass = labels.map(l => l -> metrics.precision(l)).toMap
    val recallPerClass = labels.map(l => l -> metrics.recall(l)).toMap

    // Compute macro averages manually
    val f1Macro = if (f1PerClass.nonEmpty) f1PerClass.values.sum / f1PerClass.size else 0.0
    val precisionMacro = if (precisionPerClass.nonEmpty) precisionPerClass.values.sum / precisionPerClass.size else 0.0
    val recallMacro = if (recallPerClass.nonEmpty) recallPerClass.values.sum / recallPerClass.size else 0.0

    val confusionMatrix = labels.map { actual =>
      labels.map { predicted =>
        metrics.confusionMatrix.apply(actual.toInt, predicted.toInt).toLong
      }
    }

    MetricResult(
      accuracy = accuracy,
      f1Weighted = f1Weighted,
      f1Macro = f1Macro,
      precisionWeighted = precisionWeighted,
      precisionMacro = precisionMacro,
      recallWeighted = recallWeighted,
      recallMacro = recallMacro,
      f1PerClass = f1PerClass,
      precisionPerClass = precisionPerClass,
      recallPerClass = recallPerClass,
      confusionMatrix = confusionMatrix
    )
  }

  /**
   * Extracts (prediction, target) pairs back into an RDD for custom RDD-based
   * metrics evaluation, alongside the standard MulticlassClassificationEvaluator.
   */
  def predictionAndLabelsRDD(
      predictions: DataFrame,
      config: EvaluationConfig = EvaluationConfig()
  ): RDD[(Double, Double)] = {
    predictions.select(config.predictionCol, config.labelCol).rdd.map { row =>
      (row.getDouble(0), row.getDouble(1))
    }
  }

  /**
   * Custom RDD-based metrics computed from an RDD[(Double, Double)] of
   * (prediction, target) tuples: builds the confusion matrix via reduceByKey
   * and derives per-class / macro / weighted precision, recall and F1.
   */
  def computeRDDBasedMetrics(
      predictionAndLabels: RDD[(Double, Double)]
  ): Map[String, Double] = {
    val total = predictionAndLabels.count()
    if (total == 0) return Map[String, Double]()

    val correct = predictionAndLabels.filter { case (p, l) => p == l }.count()
    val accuracy = correct.toDouble / total

    // Confusion counts keyed by (predictedInt, actualInt), built with Pair RDD reduceByKey
    val cm = predictionAndLabels
      .map { case (p, l) => ((p.toInt, l.toInt), 1L) }
      .reduceByKey(_ + _)
      .collectAsMap()

    val labels = cm.keySet.flatMap { case (p, l) => Seq(p, l) }.toSeq.sorted

    var tpMap = Map[Int, Long]()
    var fpMap = Map[Int, Long]()
    var fnMap = Map[Int, Long]()
    labels.foreach { c =>
      val tp = cm.getOrElse((c, c), 0L)
      val fp = labels.filter(_ != c).map(l => cm.getOrElse((c, l), 0L)).sum
      val fn = labels.filter(_ != c).map(p => cm.getOrElse((p, c), 0L)).sum
      tpMap += (c -> tp)
      fpMap += (c -> fp)
      fnMap += (c -> fn)
    }

    val f1PerClass = labels.map { c =>
      val tp = tpMap(c).toDouble
      val fp = fpMap(c).toDouble
      val fn = fnMap(c).toDouble
      val prec = if (tp + fp > 0) tp / (tp + fp) else 0.0
      val rec = if (tp + fn > 0) tp / (tp + fn) else 0.0
      c -> (if (prec + rec > 0) 2 * prec * rec / (prec + rec) else 0.0)
    }.toMap
    val precisionPerClass = labels.map { c =>
      val tp = tpMap(c).toDouble
      val fp = fpMap(c).toDouble
      c -> (if (tp + fp > 0) tp / (tp + fp) else 0.0)
    }.toMap
    val recallPerClass = labels.map { c =>
      val tp = tpMap(c).toDouble
      val fn = fnMap(c).toDouble
      c -> (if (tp + fn > 0) tp / (tp + fn) else 0.0)
    }.toMap

    val support = labels.map(c => c -> (tpMap(c) + fnMap(c)).toDouble).toMap
    val f1Macro = f1PerClass.values.sum / f1PerClass.size
    val precisionMacro = precisionPerClass.values.sum / precisionPerClass.size
    val recallMacro = recallPerClass.values.sum / recallPerClass.size
    val f1Weighted = labels.map(c => f1PerClass(c) * support(c)).sum / total
    val precisionWeighted = labels.map(c => precisionPerClass(c) * support(c)).sum / total
    val recallWeighted = labels.map(c => recallPerClass(c) * support(c)).sum / total

    Map[String, Double](
      "accuracy" -> accuracy,
      "f1_macro" -> f1Macro,
      "f1_weighted" -> f1Weighted,
      "precision_macro" -> precisionMacro,
      "precision_weighted" -> precisionWeighted,
      "recall_macro" -> recallMacro,
      "recall_weighted" -> recallWeighted
    )
  }

  def printMetrics(metrics: MetricResult, labelMapping: Option[Map[Double, String]] = None): Unit = {
    println("\n=== Model Evaluation Metrics ===")
    println(f"Accuracy:           ${metrics.accuracy}%.4f")
    println(f"F1-Score (Weighted): ${metrics.f1Weighted}%.4f")
    println(f"F1-Score (Macro):    ${metrics.f1Macro}%.4f")
    println(f"Precision (Weighted):${metrics.precisionWeighted}%.4f")
    println(f"Precision (Macro):   ${metrics.precisionMacro}%.4f")
    println(f"Recall (Weighted):   ${metrics.recallWeighted}%.4f")
    println(f"Recall (Macro):      ${metrics.recallMacro}%.4f")

    println("\n--- Per-Class Metrics ---")
    println("%-10s %-20s %-10s %-12s %-10s".format("Class", "Label", "F1", "Precision", "Recall"))
    metrics.f1PerClass.toSeq.sortBy(_._1).foreach { case (cls, f1) =>
      val label = labelMapping.flatMap(_.get(cls)).getOrElse(cls.toString)
      val prec = metrics.precisionPerClass.getOrElse(cls, 0.0)
      val rec = metrics.recallPerClass.getOrElse(cls, 0.0)
      println("%-10d %-20s %-10.4f %-12.4f %-10.4f".format(cls.toInt, label, f1, prec, rec))
    }

    println("\n--- Confusion Matrix ---")
    val labels = metrics.confusionMatrix.indices
    val header = "Actual\\Pred" + labels.map(l => f"${l}%10d").mkString("")
    println(header)
    labels.foreach { i =>
      val row = labels.map(j => f"${metrics.confusionMatrix(i)(j)}%10d").mkString("")
      println(f"$i%10d $row")
    }
  }

  def saveMetrics(
      metrics: MetricResult,
      outputPath: String,
      modelName: String,
      configName: String,
      spark: SparkSession
  ): Unit = {
    import spark.implicits._
    import java.io.File

    // Ensure output directory exists
    new File(outputPath).mkdirs()

    val summary = Seq(
      ("accuracy", metrics.accuracy),
      ("f1_weighted", metrics.f1Weighted),
      ("f1_macro", metrics.f1Macro),
      ("precision_weighted", metrics.precisionWeighted),
      ("precision_macro", metrics.precisionMacro),
      ("recall_weighted", metrics.recallWeighted),
      ("recall_macro", metrics.recallMacro)
    ).toDF("metric", "value")

    val perClass = metrics.f1PerClass.toSeq.map { case (cls, f1) =>
      (cls.toInt, f1,
        metrics.precisionPerClass.getOrElse(cls, 0.0),
        metrics.recallPerClass.getOrElse(cls, 0.0))
    }.toDF("class", "f1", "precision", "recall")

    try {
      summary.write.mode("overwrite").option("header", "true").csv(s"$outputPath/${modelName}_${configName}_summary.csv")
      perClass.write.mode("overwrite").option("header", "true").csv(s"$outputPath/${modelName}_${configName}_per_class.csv")
    } catch {
      case e: Exception =>
        println(s"Warning: Could not save metrics: ${e.getMessage}")
    }
    perClass.write.mode("overwrite").option("header", "true").csv(s"$outputPath/${modelName}_${configName}_per_class.csv")
  }

  def compareModels(
      results: Seq[(String, MetricResult)],
      spark: SparkSession
  ): DataFrame = {
    import spark.implicits._

    val rows = results.flatMap { case (name, metrics) =>
      Seq(
        (name, "accuracy", metrics.accuracy),
        (name, "f1_weighted", metrics.f1Weighted),
        (name, "f1_macro", metrics.f1Macro),
        (name, "precision_weighted", metrics.precisionWeighted),
        (name, "precision_macro", metrics.precisionMacro),
        (name, "recall_weighted", metrics.recallWeighted),
        (name, "recall_macro", metrics.recallMacro)
      )
    }

    rows.toDF("model", "metric", "value")
  }

  def getBestModel(
      results: Seq[(String, MetricResult)],
      metric: String = "f1_weighted"
  ): Option[(String, MetricResult)] = {
    if (results.isEmpty) None
    else {
      val best = results.reduceLeft { (a, b) =>
        val aScore = metric match {
          case "accuracy" => a._2.accuracy
          case "f1_weighted" => a._2.f1Weighted
          case "f1_macro" => a._2.f1Macro
          case "precision_weighted" => a._2.precisionWeighted
          case "precision_macro" => a._2.precisionMacro
          case "recall_weighted" => a._2.recallWeighted
          case "recall_macro" => a._2.recallMacro
          case _ => a._2.f1Weighted
        }
        val bScore = metric match {
          case "accuracy" => b._2.accuracy
          case "f1_weighted" => b._2.f1Weighted
          case "f1_macro" => b._2.f1Macro
          case "precision_weighted" => b._2.precisionWeighted
          case "precision_macro" => b._2.precisionMacro
          case "recall_weighted" => b._2.recallWeighted
          case "recall_macro" => b._2.recallMacro
          case _ => b._2.f1Weighted
        }
        if (aScore >= bScore) a else b
      }
      Some(best)
    }
  }
}

object ModelComparison {
  import Evaluator._

  case class ExperimentResult(
    modelName: String,
    featureConfig: String,
    balanceConfig: String,
    metrics: MetricResult,
    trainingTimeMs: Long,
    timestamp: String = java.time.LocalDateTime.now.toString
  )

  def logExperiment(result: ExperimentResult, outputPath: String, spark: SparkSession): Unit = {
    import spark.implicits._
    import java.io.File

    // Ensure output directory exists
    new File(outputPath).mkdirs()

    val summary = Seq(
      ("model", result.modelName),
      ("features", result.featureConfig),
      ("balancing", result.balanceConfig),
      ("accuracy", result.metrics.accuracy.toString),
      ("f1_weighted", result.metrics.f1Weighted.toString),
      ("f1_macro", result.metrics.f1Macro.toString),
      ("precision_weighted", result.metrics.precisionWeighted.toString),
      ("precision_macro", result.metrics.precisionMacro.toString),
      ("recall_weighted", result.metrics.recallWeighted.toString),
      ("recall_macro", result.metrics.recallMacro.toString),
      ("training_time_ms", result.trainingTimeMs.toString),
      ("timestamp", result.timestamp)
    ).toDF("parameter", "value")

    try {
      summary.write.mode("append").option("header", "true").csv(s"$outputPath/experiment_log.csv")
      println(s"Experiment logged to $outputPath/experiment_log.csv")
    } catch {
      case e: Exception =>
        println(s"Warning: Could not write experiment log: ${e.getMessage}")
    }
  }

  def loadExperimentLog(path: String, spark: SparkSession): DataFrame = {
    spark.read.option("header", "true").csv(path)
  }
}