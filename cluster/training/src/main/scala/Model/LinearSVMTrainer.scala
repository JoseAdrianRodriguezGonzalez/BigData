package model
import org.apache.spark.ml.classification.{LinearSVC, LinearSVCModel}
import org.apache.spark.sql.DataFrame

object LinearSVMTrainer {
  def train(
      data: DataFrame,
      featuresCol: String = "inputsPCA",
      labelCol: String = "label",
      c: Double = 39.58720344328767,
      maxIter: Int = 100
  ): LinearSVCModel = {
    require(c > 0, "C must be positive")
    val svm = new LinearSVC()
      .setFeaturesCol(featuresCol)
      .setLabelCol(labelCol)
      .setRegParam(1.0 / c)
      .setMaxIter(maxIter)
      .setTol(1e-6)

    svm.fit(data)
  }
}
