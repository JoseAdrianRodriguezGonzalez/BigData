package data
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions._
case class DatasetSplit(
    train: DataFrame,
    validation: DataFrame,
    test: DataFrame
)

object Split {
  def split(
      trainData: DataFrame,
      testData: DataFrame,
      trainRatio: Double = 0.9,
      seed: Long = 42
  ): DatasetSplit = {
    require(
      trainRatio > 0.0 && trainRatio < 1.0,
      "trainRatio must be between 0 and 1"
    )
    val Array(train, validation) =
      trainData.randomSplit(Array(trainRatio, 1.0 - trainRatio), seed)
    DatasetSplit(train = train, validation = validation, test = testData)
  }
  def showDistribution(
      data: DataFrame,
      name: String,
      labelColumn: String = "label"
  ): Unit = {
    println(s"\n===== $name =====")
    val distribution = data
      .groupBy(col(labelColumn))
      .count()
      .orderBy(col(labelColumn))
    distribution.show()
    val total = data.count()
    distribution
      .withColumn(
        "percentage",
        round(col("count") / lit(total) * 100, 2)
      )
      .show()
  }
}
