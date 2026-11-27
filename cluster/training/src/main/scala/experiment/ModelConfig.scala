

package experiment

sealed trait ModelConfig {
  def id: String
  def modelName: String
}

case class SVMConfig(
    id: String,
    c: Double,
    maxIter: Int
) extends ModelConfig {
  val modelName = "Linear SVM"
}

case class MLPConfig(
    id: String,
    layers: Seq[Int],
    maxIter: Int,
    blockSize: Int,
    seed: Long
) extends ModelConfig {
  val modelName = "MLP"
}
