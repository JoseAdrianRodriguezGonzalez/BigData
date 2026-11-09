package preprocessing
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions._
import org.apache.spark.ml.linalg.{Vector, Vectors, VectorUDT}
import org.apache.spark.sql.types.ArrayType
import org.apache.spark.ml.feature.PCA
import org.apache.spark.ml.feature.PCAModel
object DataPreprocessor {
  def toVector(
      data: DataFrame,
      inputCol: String = "inputs",
      outputCol: String = "inputsVector"
  ): DataFrame = {
    val toVectorUDF = udf((values: Seq[Seq[Double]]) => {
      val flattened = values.flatten.toArray
      Vectors.dense(flattened): Vector
    })
    data.withColumn(outputCol, toVectorUDF(col(inputCol)))

  }
  def fitPCA(
      train: DataFrame,
      k: Int,
      inputCol: String = "inputsVector",
      outputCol: String = "inputsPCA"
  ): PCAModel = {
    require(k > 0, "k debe de ser positivo")
    val pca = new PCA().setInputCol(inputCol).setOutputCol(outputCol).setK(k)
    pca.fit(train)
  }
  def transform(model: PCAModel, data: DataFrame): DataFrame = {
    model.transform(data)
  }
  def ExplainedVariance(data: DataFrame, model: PCAModel): Unit = {
    data.select("inputsPCA", "label").show(5, false)
    println(s"Explained variance: ${pcaModel.explainedVariance.toArray.sum}")

  }

}
