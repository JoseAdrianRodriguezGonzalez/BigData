package pipeline

import experiment.{ModelConfig, TrialResult, TrialRunner}

import scala.concurrent._
import scala.concurrent.duration._
import scala.util.{Try, Success, Failure}

import java.util.concurrent.Executors

import org.apache.spark.SparkContext

object SearchPipeline {

  def run(
      sc: SparkContext,
      data: PreparedData,
      configs: Seq[ModelConfig],
      maxConcurrent: Int = 3
  ): Seq[TrialResult] = {

    require(maxConcurrent > 0, "maxConcurrent must be positive")

    val executor = Executors.newFixedThreadPool(maxConcurrent)

    implicit val ec: ExecutionContextExecutorService =
      ExecutionContext.fromExecutorService(executor)

    try {

      val trials = configs.map { config =>

        Future {

          try {

            Try {

              sc.setJobGroup(
                config.id,
                s"Hyperparameter search: ${config.modelName}"
              )

              sc.setLocalProperty(
                "spark.scheduler.pool",
                "experiments"
              )

              println(s"[${config.id}] Starting")

              TrialRunner.run(
                config = config,
                trainData = data.trainPCA,
                evaluationData = data.validationPCA
              )
            }

          } finally {

            sc.clearJobGroup()

            sc.setLocalProperty(
              "spark.scheduler.pool",
              null
            )
          }
        }
      }

      val outcomes = Await.result(
        Future.sequence(trials),
        Duration.Inf
      )

      val results = outcomes.flatMap {
        case Success(result) =>
          Some(result)

        case Failure(error) =>
          println(s"Trial failed: ${error.getMessage}")
          None
      }

      results.sortBy(result => -result.f1Macro)

    } finally {
      ec.shutdown()
    }
  }
}

