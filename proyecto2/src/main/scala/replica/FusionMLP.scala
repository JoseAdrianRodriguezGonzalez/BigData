package replica

import org.apache.spark.ml.classification.{MultilayerPerceptronClassifier, MultilayerPerceptronClassificationModel}
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator
import org.apache.spark.ml.feature.IndexToString
import org.apache.spark.sql.{DataFrame, SparkSession}

case class FusionResult(
    model: MultilayerPerceptronClassificationModel,
    trainMetrics: FusionMetrics,
    valMetrics: FusionMetrics,
    testMetrics: FusionMetrics,
    predictions: DataFrame,
    labelConverter: Option[IndexToString]
)

case class FusionMetrics(
    accuracy: Double,
    f1Macro: Double,
    f1Weighted: Double,
    precisionMacro: Double,
    recallMacro: Double
)

object FusionMLP {

  private val HIDDEN_LAYERS = Array.fill(10)(10)

  def train(
      metaFeatures: MetaFeatureMatrix,
      numClasses: Int,
      maxIter: Int = 10,
      seed: Long = 42
  )(implicit spark: SparkSession): FusionResult = {

    val layers = Array(8) ++ HIDDEN_LAYERS ++ Array(numClasses)

    val mlp = new MultilayerPerceptronClassifier()
      .setLayers(layers)
      .setMaxIter(maxIter)
      .setBlockSize(128)
      .setSeed(seed)
      .setSolver("l-bfgs")
      .setStepSize(0.03)
      .setTol(1e-6)
      .setFeaturesCol("metaFeatures")
      .setLabelCol("label")
      .setPredictionCol("prediction")
      .setProbabilityCol("probability")

    println(s"Training MLP with architecture: ${layers.mkString(" → ")}")
    val startTime = System.currentTimeMillis()
    val model = mlp.fit(metaFeatures.train)
    val trainingTimeMs = System.currentTimeMillis() - startTime
    println(s"Training completed in ${trainingTimeMs}ms")

    val trainMetrics = evaluate(model, metaFeatures.train)
    val valMetrics = evaluate(model, metaFeatures.validation)
    val testMetrics = evaluate(model, metaFeatures.test)

    val predictions = model.transform(metaFeatures.test)

    FusionResult(model, trainMetrics, valMetrics, testMetrics, predictions, None)
  }

  def trainWithLabelConverter(
      metaFeatures: MetaFeatureMatrix,
      numClasses: Int,
      labelConverter: IndexToString,
      maxIter: Int = 10,
      seed: Long = 42
  )(implicit spark: SparkSession): FusionResult = {
    val result = train(metaFeatures, numClasses, maxIter, seed)
    result.copy(labelConverter = Some(labelConverter))
  }

  private def evaluate(
      model: MultilayerPerceptronClassificationModel,
      df: DataFrame
  ): FusionMetrics = {

    val preds = model.transform(df)

    val accEval = new MulticlassClassificationEvaluator()
      .setLabelCol("label")
      .setPredictionCol("prediction")
      .setMetricName("accuracy")

    val f1MacroEval = accEval.setMetricName("f1")
    val f1WeightedEval = accEval.setMetricName("weightedFMeasure")
    val precMacroEval = accEval.setMetricName("precision")
    val recMacroEval = accEval.setMetricName("recall")

    FusionMetrics(
      accuracy = accEval.evaluate(preds),
      f1Macro = f1MacroEval.evaluate(preds),
      f1Weighted = f1WeightedEval.evaluate(preds),
      precisionMacro = precMacroEval.evaluate(preds),
      recallMacro = recMacroEval.evaluate(preds)
    )
  }

  def printMetrics(taskName: String, metrics: FusionMetrics, split: String): Unit = {
    println(f"\n=== $taskName - $split Metrics ===")
    println(f"Accuracy:        ${metrics.accuracy}%.4f")
    println(f"F1 Macro:        ${metrics.f1Macro}%.4f")
    println(f"F1 Weighted:     ${metrics.f1Weighted}%.4f")
    println(f"Precision Macro: ${metrics.precisionMacro}%.4f")
    println(f"Recall Macro:    ${metrics.recallMacro}%.4f")
  }
}