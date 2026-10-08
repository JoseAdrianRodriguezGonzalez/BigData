package ml

import org.apache.spark.ml.{Pipeline, PipelineModel}
import org.apache.spark.ml.classification._
import org.apache.spark.ml.feature.StringIndexerModel
import org.apache.spark.ml.param.ParamMap
import org.apache.spark.ml.tuning.{CrossValidator, CrossValidatorModel, ParamGridBuilder}
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator
import org.apache.spark.sql.DataFrame

object Models {

  sealed trait ClassifierType
  case object LogisticRegression extends ClassifierType
  case object MLP extends ClassifierType
  case object LinearSVC extends ClassifierType
  case object NaiveBayes extends ClassifierType
  case object RandomForest extends ClassifierType

  case class ModelConfig(
    classifierType: ClassifierType = LogisticRegression,
    maxIter: Int = 100,
    regParam: Double = 0.1,
    elasticNetParam: Double = 0.0,
    tol: Double = 1e-6,
    standardization: Boolean = true,
    weightCol: Option[String] = Some("class_weight"),
    mlpLayers: Array[Int] = Array(100, 50, 5),
    mlpBlockSize: Int = 128,
    mlpStepSize: Double = 0.03,
    mlpMaxIter: Int = 100,
    mlpSeed: Long = 42L,
    svcRegParam: Double = 0.1,
    svcMaxIter: Int = 100,
    svcTol: Double = 1e-6,
    nbSmoothing: Double = 1.0,
    nbModelType: String = "multinomial",
    rfNumTrees: Int = 100,
    rfMaxDepth: Int = 10,
    rfMinInstancesPerNode: Int = 1,
    rfSeed: Long = 42L,
    featuresCol: String = "features",
    labelCol: String = "label",
    predictionCol: String = "prediction",
    probabilityCol: String = "probability",
    rawPredictionCol: String = "rawPrediction"
  )

  def buildLogisticRegression(config: ModelConfig): LogisticRegression = {
    val lr = new LogisticRegression()
      .setFeaturesCol(config.featuresCol)
      .setLabelCol(config.labelCol)
      .setPredictionCol(config.predictionCol)
      .setProbabilityCol(config.probabilityCol)
      .setRawPredictionCol(config.rawPredictionCol)
      .setMaxIter(config.maxIter)
      .setRegParam(config.regParam)
      .setElasticNetParam(config.elasticNetParam)
      .setTol(config.tol)
      .setStandardization(config.standardization)
      .setFamily("multinomial")

    config.weightCol.foreach(lr.setWeightCol)
    lr
  }

  def buildMLP(config: ModelConfig): MultilayerPerceptronClassifier = {
    new MultilayerPerceptronClassifier()
      .setFeaturesCol(config.featuresCol)
      .setLabelCol(config.labelCol)
      .setPredictionCol(config.predictionCol)
      .setMaxIter(config.mlpMaxIter)
      .setLayers(config.mlpLayers)
      .setBlockSize(config.mlpBlockSize)
      .setStepSize(config.mlpStepSize)
      .setSeed(config.mlpSeed)
      .setSolver("l-bfgs")
  }

  def buildLinearSVC(config: ModelConfig): LinearSVC = {
    val svc = new LinearSVC()
      .setFeaturesCol(config.featuresCol)
      .setLabelCol(config.labelCol)
      .setPredictionCol(config.predictionCol)
      .setRawPredictionCol(config.rawPredictionCol)
      .setMaxIter(config.svcMaxIter)
      .setRegParam(config.svcRegParam)
      .setTol(config.svcTol)
      .setStandardization(config.standardization)

    config.weightCol.foreach(svc.setWeightCol)
    svc
  }

  def buildNaiveBayes(config: ModelConfig): NaiveBayes = {
    new NaiveBayes()
      .setFeaturesCol(config.featuresCol)
      .setLabelCol(config.labelCol)
      .setPredictionCol(config.predictionCol)
      .setProbabilityCol(config.probabilityCol)
      .setRawPredictionCol(config.rawPredictionCol)
      .setSmoothing(config.nbSmoothing)
      .setModelType(config.nbModelType)
  }

  def buildRandomForest(config: ModelConfig): RandomForestClassifier = {
    new RandomForestClassifier()
      .setFeaturesCol(config.featuresCol)
      .setLabelCol(config.labelCol)
      .setPredictionCol(config.predictionCol)
      .setProbabilityCol(config.probabilityCol)
      .setRawPredictionCol(config.rawPredictionCol)
      .setNumTrees(config.rfNumTrees)
      .setMaxDepth(config.rfMaxDepth)
      .setMinInstancesPerNode(config.rfMinInstancesPerNode)
      .setSeed(config.rfSeed)
      .setFeatureSubsetStrategy("auto")
  }

  def buildClassifier(config: ModelConfig): Classifier[_, _, _] = {
    config.classifierType match {
      case LogisticRegression => buildLogisticRegression(config)
      case MLP => buildMLP(config)
      case LinearSVC => buildLinearSVC(config)
      case NaiveBayes => buildNaiveBayes(config)
      case RandomForest => buildRandomForest(config)
    }
  }

  def buildOneVsRest(config: ModelConfig): OneVsRest = {
    val baseClassifier = config.classifierType match {
      case LinearSVC => buildLinearSVC(config)
      case LogisticRegression => buildLogisticRegression(config)
      case _ => throw new IllegalArgumentException(s"OneVsRest not applicable for ${config.classifierType}")
    }
    new OneVsRest()
      .setClassifier(baseClassifier)
      .setFeaturesCol(config.featuresCol)
      .setLabelCol(config.labelCol)
      .setPredictionCol(config.predictionCol)
  }

  def buildFullPipeline(
      featurePipeline: Pipeline,
      config: ModelConfig
  ): Pipeline = {
    val classifier = config.classifierType match {
      case LinearSVC => buildOneVsRest(config)
      case _ => buildClassifier(config)
    }
    new Pipeline().setStages(featurePipeline.getStages :+ classifier)
  }

  def buildParamGrid(config: ModelConfig): Array[ParamMap] = {
    val paramGrid = config.classifierType match {
      case LogisticRegression =>
        new ParamGridBuilder()
          .addGrid(buildLogisticRegression(config).regParam, Array(0.01, 0.1, 1.0))
          .addGrid(buildLogisticRegression(config).elasticNetParam, Array(0.0, 0.5, 1.0))
          .build()

      case MLP =>
        new ParamGridBuilder()
          .addGrid(buildMLP(config).layers, Array(
            Array(config.mlpLayers(0), 50, 5),
            Array(config.mlpLayers(0), 100, 50, 5),
            Array(config.mlpLayers(0), 200, 100, 5)
          ))
          .addGrid(buildMLP(config).stepSize, Array(0.01, 0.03, 0.1))
          .build()

      case LinearSVC =>
        new ParamGridBuilder()
          .addGrid(buildLinearSVC(config).regParam, Array(0.01, 0.1, 1.0))
          .build()

      case NaiveBayes =>
        new ParamGridBuilder()
          .addGrid(buildNaiveBayes(config).smoothing, Array(0.1, 1.0, 10.0))
          .build()

      case RandomForest =>
        new ParamGridBuilder()
          .addGrid(buildRandomForest(config).numTrees, Array(50, 100, 200))
          .addGrid(buildRandomForest(config).maxDepth, Array(5, 10, 15))
          .build()
    }
    paramGrid
  }

  def crossValidate(
      pipeline: Pipeline,
      trainData: DataFrame,
      config: ModelConfig,
      numFolds: Int = 5,
      metricName: String = "f1",
      parallelism: Int = 4
  ): CrossValidatorModel = {
    val evaluator = new MulticlassClassificationEvaluator()
      .setLabelCol(config.labelCol)
      .setPredictionCol(config.predictionCol)
      .setMetricName(metricName)

    val paramGrid = buildParamGrid(config)

    val cv = new CrossValidator()
      .setEstimator(pipeline)
      .setEvaluator(evaluator)
      .setEstimatorParamMaps(paramGrid)
      .setNumFolds(numFolds)
      .setParallelism(parallelism)
      .setSeed(42L)

    cv.fit(trainData)
  }

  def train(
      pipeline: Pipeline,
      trainData: DataFrame
  ): PipelineModel = {
    pipeline.fit(trainData)
  }

  def predict(model: PipelineModel, testData: DataFrame): DataFrame = {
    model.transform(testData)
  }

  def getModelSummary(model: PipelineModel, config: ModelConfig): Option[Any] = {
    val classifier = model.stages.last
    config.classifierType match {
      case LogisticRegression =>
        classifier.asInstanceOf[LogisticRegressionModel].summary match {
          case s: org.apache.spark.ml.classification.LogisticRegressionTrainingSummary => Some(s)
          case _ => None
        }
      case MLP =>
        Some(classifier.asInstanceOf[MultilayerPerceptronClassificationModel].summary)
      case LinearSVC =>
        Some(classifier.asInstanceOf[OneVsRestModel].models.map(_.asInstanceOf[LinearSVCModel].summary))
      case _ => None
    }
  }
}

object ClassifierFactory {
  import Models._

  def create(config: ModelConfig): Classifier[_, _, _] = buildClassifier(config)

  def createLogisticRegression(
      maxIter: Int = 100,
      regParam: Double = 0.1,
      elasticNetParam: Double = 0.0,
      weightCol: Option[String] = Some("class_weight")
  ): LogisticRegression = buildLogisticRegression(ModelConfig(
    classifierType = LogisticRegression,
    maxIter = maxIter,
    regParam = regParam,
    elasticNetParam = elasticNetParam,
    weightCol = weightCol
  ))

  def createMLP(
      layers: Array[Int],
      maxIter: Int = 100,
      stepSize: Double = 0.03,
      blockSize: Int = 128
  ): MultilayerPerceptronClassifier = buildMLP(ModelConfig(
    classifierType = MLP,
    mlpLayers = layers,
    mlpMaxIter = maxIter,
    mlpStepSize = stepSize,
    mlpBlockSize = blockSize
  ))

  def createLinearSVC(
      maxIter: Int = 100,
      regParam: Double = 0.1,
      weightCol: Option[String] = Some("class_weight")
  ): OneVsRest = buildOneVsRest(ModelConfig(
    classifierType = LinearSVC,
    svcMaxIter = maxIter,
    svcRegParam = regParam,
    weightCol = weightCol
  ))

  def createNaiveBayes(smoothing: Double = 1.0): NaiveBayes = buildNaiveBayes(ModelConfig(
    classifierType = NaiveBayes,
    nbSmoothing = smoothing
  ))

  def createRandomForest(
      numTrees: Int = 100,
      maxDepth: Int = 10,
      minInstancesPerNode: Int = 1
  ): RandomForestClassifier = buildRandomForest(ModelConfig(
    classifierType = RandomForest,
    rfNumTrees = numTrees,
    rfMaxDepth = maxDepth,
    rfMinInstancesPerNode = minInstancesPerNode
  ))
}