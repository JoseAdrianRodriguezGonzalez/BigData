package model

import org.apache.spark.ml.classification.{
  MultilayerPerceptronClassifier,
  MultilayerPerceptronClassificationModel
}
import org.apache.spark.sql.DataFrame

object MLPTrainer {

  def train(
      data: DataFrame,
      layers: Array[Int],
      featuresCol: String = "inputsPCA",
      labelCol: String = "label",
      maxIter: Int = 100,
      blockSize: Int = 128,
      seed: Long = 42
  ): MultilayerPerceptronClassificationModel = {

    require(layers.length >= 3, "MLP must have at least one hidden layer")
    require(layers.forall(_ > 0), "All layer sizes must be positive")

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

