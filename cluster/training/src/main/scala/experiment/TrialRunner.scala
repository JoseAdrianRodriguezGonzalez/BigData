package experiment

import org.apache.spark.sql.DataFrame
import model.{LinearSVMTrainer, MLPTrainer}
import evaluation.ClassificationMetrics

object TrialRunner {

  def run(
      config: ModelConfig,
      trainData: DataFrame,
      evaluationData: DataFrame
  ): TrialResult = {

    val start = System.nanoTime()

    val predictions = config match {

      case svm: SVMConfig =>
        val model = LinearSVMTrainer.train(
          data = trainData,
          featuresCol = "inputsPCA",
          labelCol = "label",
          c = svm.c,
          maxIter = svm.maxIter
        )

        model.transform(evaluationData)

      case mlp: MLPConfig =>
        val model = MLPTrainer.train(
          data = trainData,
          layers = mlp.layers.toArray,
          featuresCol = "inputsPCA",
          labelCol = "label",
          maxIter = mlp.maxIter,
          blockSize = mlp.blockSize,
          seed = mlp.seed
        )

        model.transform(evaluationData)
    }

    val metrics = ClassificationMetrics.evaluate(
      predictions,
      config.modelName
    )

    val elapsed =
      (System.nanoTime() - start) / 1e9

    TrialResult(
      id = config.id,
      modelName = config.modelName,
      accuracy = metrics.accuracy,
      f1Macro = metrics.f1Macro,
      f1Class0 = metrics.f1Class0,
      f1Class1 = metrics.f1Class1,
      elapsedSeconds = elapsed
    )
  }
}
