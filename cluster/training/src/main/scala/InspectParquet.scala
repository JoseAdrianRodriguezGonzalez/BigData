import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._

object InspectParquet {

  def main(args: Array[String]): Unit = {

    val master = args.headOption.getOrElse("local[*]")
    val spark = SparkSession.builder()
      .appName("InspectParquet").master(master)
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    val trainPath = "datasets/train-*.parquet"
    val testPath  = "datasets/test-*.parquet"

    val train = spark.read.parquet(trainPath)
    val test  = spark.read.parquet(testPath)

    
    spark.stop()
  }
}

