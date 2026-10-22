package replica

import org.apache.spark.SparkConf
import org.apache.spark.SparkContext
import org.apache.spark.sql.SparkSession

/**
 * Test Pipeline using RDD-Native Pipeline.
 * Entry point for testing the RDD-only pipeline.
 */
object TestPipeline {

  def main(args: Array[String]): Unit = {
    val conf = new SparkConf()
      .setAppName("TestPipeline-RDD")
      .setMaster("local[*]")
      .set("spark.sql.shuffle.partitions", "8")
      .set("spark.default.parallelism", "8")
    
    val spark = SparkSession.builder().config(conf).getOrCreate()
    val sc = spark.sparkContext
    
    try {
      val config = PipelineConfig.forQuickTest
      RDDPipeline.runPipeline(config)(spark, sc)
    } finally {
      spark.stop()
    }
  }
}