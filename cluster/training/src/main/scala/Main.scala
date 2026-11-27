

import org.apache.spark.sql.SparkSession

import experiment._
import pipeline._

object Main {

  def main(args: Array[String]): Unit = {

    val spark = SparkSession.builder()
      .appName("EpsilonExperiments")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    var prepared: PreparedData = null

    try {

      prepared = DataPreparation.prepare(
        spark = spark,
        pcaK = 10,
        trainRatio = 0.9,
        seed = 42
      )

      // Baseline configurations
      val baselineConfigs: Seq[ModelConfig] = Seq(

        SVMConfig(
          "BASE-SVM-01",
          39.58720344328767,
          100
        ),

        MLPConfig(
          "BASE-MLP-01",
          Seq(10, 128, 64, 2),
          100,
          128,
          42
        )
      )

      // Hyperparameter search configurations
      val searchConfigs: Seq[ModelConfig] = Seq(

        SVMConfig("SEARCH-SVM-01", 0.1, 100),
        SVMConfig("SEARCH-SVM-02", 1.0, 100),
        SVMConfig("SEARCH-SVM-03", 10.0, 100),

        MLPConfig(
          "SEARCH-MLP-01",
          Seq(256, 128, 2),
          100,
          64,
          42
        ),

        MLPConfig(
          "SEARCH-MLP-02",
          Seq(256, 128, 64, 2),
          100,
          128,
          42
        ),

        MLPConfig(
          "SEARCH-MLP-03",
          Seq(256, 256, 128, 2),
          200,
          128,
          42
        )
      )

      // Select the pipeline
      val mode = args.headOption.getOrElse("baseline")

      mode match {

        case "baseline" =>
          BaselinePipeline.run(
            prepared,
            baselineConfigs
          )

        case "search" =>
          val results = SearchPipeline.run(
            sc = spark.sparkContext,
            data = prepared,
            configs = searchConfigs,
            maxConcurrent = 3
          )

          println("\n===== SEARCH RESULTS =====")

          results.foreach(println)

        case other =>
          throw new IllegalArgumentException(
            s"Unknown pipeline: $other"
          )
      }

    } finally {

      if (prepared != null) {
        DataPreparation.release(prepared)
      }

      spark.stop()
    }
  }
}

