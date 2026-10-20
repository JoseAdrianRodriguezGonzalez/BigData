package replica

import org.apache.spark.ml.classification.LogisticRegressionModel

/**
 * Configuration for the pipeline execution.
 * Supports single run, 5-fold CV, and learning curves generation.
 */
case class PipelineConfig(
    dataPath: String = "data/Rest-Mex_2025_train.csv",
    binaryDataPath: String = "data/binary_rdd",
    modelOutputPath: String = "models_rdd",
    sampleFraction: Double = 1.0,
    splitSeed: Long = 42,
    cvFolds: Int = 1,
    cvSeeds: Seq[Long] = Seq(42, 123, 456, 789, 999),
    generateLearningCurves: Boolean = false,
    learningCurveIterations: Seq[Int] = Seq(10, 20, 30, 50, 75, 100),
    learningCurveBinaryModels: Int = 3,
    learningCurveModels: Set[String] = Set("fusion", "binary"),
    maxIterBinary: Int = 100,
    maxIterFusion: Int = 100,
    regParamBinary: Double = 0.01,
    betaClassWeights: Double = 0.99,
    useClassWeightsFusion: Boolean = true,
    oofFolds: Int = 3,
    oofEnabled: Boolean = true,
    fusionHiddenLayers: Array[Int] = Array(17),
    calibrationSplitRatio: Double = 0.1
  )

/**
 * Results from a single pipeline run.
 */
case class PipelineResult(
    binaryMetrics: Map[ClassKey, RDBinaryMetrics],
    fusionPolarityMetrics: FusionMetrics,
    fusionTypeMetrics: FusionMetrics,
    learningCurves: Option[LearningCurvesResult] = None,
    binaryModels: Map[ClassKey, LogisticRegressionModel] = Map.empty,
    fusionPolarityModel: Option[org.apache.spark.ml.classification.MultilayerPerceptronClassificationModel] = None,
    fusionTypeModel: Option[org.apache.spark.ml.classification.MultilayerPerceptronClassificationModel] = None
)

case class LearningCurvesResult(
    fusionPolarity: Seq[CurvePoint],
    fusionType: Seq[CurvePoint],
    binary: Map[ClassKey, Seq[CurvePoint]]
)

case class CurvePoint(
    iteration: Int,
    trainAccuracy: Double,
    trainF1Macro: Double,
    valAccuracy: Double,
    valF1Macro: Double,
    trainLogLoss: Double,
    valLogLoss: Double
)

/**
 * Results from 5-fold cross-validation.
 */
case class FoldResult(
    fold: Int,
    seed: Long,
    binaryMetrics: Map[ClassKey, RDBinaryMetrics],
    polarityMetrics: FusionMetrics,
    typeMetrics: FusionMetrics,
    learningCurves: Option[LearningCurvesResult] = None
)

case class CVResult(
    folds: Seq[FoldResult],
    polarityMean: FusionMetrics,
    polarityStd: FusionMetrics,
    typeMean: FusionMetrics,
    typeStd: FusionMetrics,
    binaryMean: Map[ClassKey, RDBinaryMetrics],
    binaryStd: Map[ClassKey, RDBinaryMetrics]
)

object PipelineConfig {
    def default: PipelineConfig = PipelineConfig()
    
    def forCV: PipelineConfig = PipelineConfig(
        cvFolds = 5,
        generateLearningCurves = true,
        learningCurveIterations = Seq(10, 20, 30, 50, 75, 100),
        learningCurveBinaryModels = 3
    )
    
    def forLearningCurves: PipelineConfig = PipelineConfig(
        cvFolds = 1,
        generateLearningCurves = true,
        learningCurveIterations = Seq(10, 20, 30, 50, 75, 100),
        learningCurveBinaryModels = 3
    )
    
    def forQuickTest: PipelineConfig = PipelineConfig(
        sampleFraction = 0.1,
        cvFolds = 1,
        generateLearningCurves = false,
        oofFolds = 2,
        oofEnabled = false
    )
}