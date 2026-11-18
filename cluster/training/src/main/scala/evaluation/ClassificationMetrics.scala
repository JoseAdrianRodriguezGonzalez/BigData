package evaluation
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions._
case class ClassificationResult(
    accuracy: Double,
    f1Macro: Double,
    f1Class0: Double,
    f1Class1: Double
)
object ClassificationMetrics {
  def evaluate(
      predictions: DataFrame,
      modelName: String
  ): ClassificationResult = {
    val confusionRows = predictions
      .select(
        col("label").cast("double").as("label"),
        col("prediction").cast("double").as("prediction")
      )
      .groupBy("label", "prediction")
      .count()
      .collect()
    // Matriz de confusión agregada
    val confusion = confusionRows.map { row =>
      val actual = row.getAs[Number]("label").doubleValue()
      val predicted = row.getAs[Number]("prediction").doubleValue()
      val count = row.getAs[Number]("count").longValue()
      ((actual, predicted), count)
    }.toMap

    def get(actual: Double, predicted: Double): Long = {
      confusion.getOrElse((actual, predicted), 0L)
    }

    // Clase 0
    val tp0 = get(0.0, 0.0)
    val fp0 = get(1.0, 0.0)
    val fn0 = get(0.0, 1.0)

    // Clase 1
    val tp1 = get(1.0, 1.0)
    val fp1 = get(0.0, 1.0)
    val fn1 = get(1.0, 0.0)

    def f1(tp: Long, fp: Long, fn: Long): Double = {
      val denominator = 2.0 * tp + fp + fn
      if (denominator == 0) 0.0
      else (2.0 * tp) / denominator
    }
    val f1_0 = f1(tp0, fp0, fn0)
    val f1_1 = f1(tp1, fp1, fn1)

    val total = confusion.values.sum

    val accuracy =
      if (total == 0) 0.0
      else (tp0 + tp1).toDouble / total

    val macroF1 = (f1_0 + f1_1) / 2.0

    val result = ClassificationResult(
      accuracy,
      macroF1,
      f1_0,
      f1_1
    )

    println(s"\n===== $modelName =====")
    println(f"Accuracy:  ${result.accuracy}%.6f")
    println(f"F1 Macro:  ${result.f1Macro}%.6f")
    println(f"F1 Class 0: ${result.f1Class0}%.6f")
    println(f"F1 Class 1: ${result.f1Class1}%.6f")

    result
  }
}
