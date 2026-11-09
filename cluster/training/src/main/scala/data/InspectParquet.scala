package data
import org.apache.spark.sql.{DataFrame, SparkSession}

object InspectParquet {

  def loadTrain(
      spark: SparkSession,
      path: String = "datasets/train-*.parquet"
  ): DataFrame = {
    spark.read.parquet(path)
  }
  def loadTest(
      spark: SparkSession,
      path: String = "datasets/test-*.parquet"
  ): DataFrame = {
    spark.read.parquet(path)
  }
  def inspect(data: DataFrame): Unit = {
    data.printSchema()
    data.show(10, truncate = false)
    println(s"Record: ${data.count()}")
    println(s"Partitions: ${data.rdd.getNumPartitions}")
  }
}
