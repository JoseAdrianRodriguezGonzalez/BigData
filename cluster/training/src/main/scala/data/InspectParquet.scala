package data
import org.apache.spark.sql.{DataFrame, SparkSession}

object InspectParquet {
  private val datasetPath = "/mnt/epsilon/datasets"

  def loadTrain(
      spark: SparkSession
  ): DataFrame = {
    spark.read.parquet(s"$datasetPath/train-*.parquet")
  }

  def loadTest(
      spark: SparkSession
  ): DataFrame = {
    spark.read.parquet(s"$datasetPath/train-*.parquet")
  }
  def inspect(data: DataFrame): Unit = {
    data.printSchema()
    data.show(10, truncate = false)
    println(s"Record: ${data.count()}")
    println(s"Partitions: ${data.rdd.getNumPartitions}")
  }
}
