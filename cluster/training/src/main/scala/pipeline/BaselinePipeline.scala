

package pipeline

import experiment.{ModelConfig, TrialResult, TrialRunner}

object BaselinePipeline {

  def run(
      data: PreparedData,
      configs: Seq[ModelConfig]
  ): Seq[TrialResult] = {

    configs.map { config =>

      println(s"\n========== ${config.id} ==========")

      val result = TrialRunner.run(
        config = config,
        trainData = data.trainPCA,
        evaluationData = data.validationPCA
      )

      println(result)

      result
    }
  }
}
