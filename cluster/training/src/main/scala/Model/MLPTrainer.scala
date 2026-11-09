package model
import org.apache.spark.ml.classification.{
  MultilayerPerceptronClassifier,
  MultilayerPerceptronClassificationModel
}
import org.apache.spark.sql.DataFrame
object MLPTrainer {

  def train(
      data: DataFrame,
      inputSize: Int = 256,
      featuresCol: String = "inputsPCA",
      labelCol: String = "label",
      maxIter: Int = 100,
      blockSize: Int = 128,
      seed: Long = 42
  ): MultilayerPerceptronClassificationModel = {
    val layers = Array(
      inputSize,
      128,
      64,
      2
    )

    val mlp = new MultilayerPerceptronClassifier()
      .setLayers(layers)
      .setFeaturesCol(featuresCol)
      .setLabelCol(labelCol)
      .setMaxIter(maxIter)
      .setBlockSize(blockSize)
      .setSeed(seed)

    mlp.fit(data)
  }
}
