package replica

import org.apache.spark.ml.classification.{LogisticRegression, LogisticRegressionModel}
import org.apache.spark.ml.evaluation.{MulticlassClassificationEvaluator, BinaryClassificationEvaluator}
import org.apache.spark.ml.feature.StringIndexer
import org.apache.spark.rdd.RDD
import org.apache.spark.SparkContext
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.mllib.regression.LabeledPoint
import org.apache.spark.mllib.evaluation.MulticlassMetrics
import org.apache.spark.mllib.evaluation.BinaryClassificationMetrics
import scala.util.Random

object LearningCurveGenerator {
  
  private val random = new Random(42)
  
  def generateFusionLearningCurves(
      trainDF: DataFrame,
      valDF: DataFrame,
      testDF: DataFrame,
      config: PipelineConfig,
      numClasses: Int
  )(implicit spark: SparkSession): Seq[CurvePoint] = { 
    
    if (trainDF.isEmpty || valDF.isEmpty) {
      println(s"Warning: Empty DataFrame for learning curves, returning empty")
      return Seq.empty
    }
    
    println(s"  Generating fusion learning curves with iterations: ${config.learningCurveIterations.mkString(", ")}")
    
    val curves = config.learningCurveIterations.map { iter =>
      val startTime = System.currentTimeMillis()
      
      val result = FusionMLP.trainFromDataFrames(
        trainDF, valDF, testDF,
        numClasses = numClasses,
        maxIter = iter,
        useClassWeights = true,
        beta = config.betaClassWeights
      )
      
      val trainPreds = result.model.transform(trainDF)
      val valPreds = result.model.transform(valDF)
      
      val trainLogLoss = computeLogLoss(trainPreds)
      val valLogLoss = computeLogLoss(valPreds)
      
      val elapsed = (System.currentTimeMillis() - startTime) / 1000.0
      println(f"    iter=$iter%3d: trainF1=${result.trainMetrics.f1Macro}%.4f valF1=${result.valMetrics.f1Macro}%.4f trainLoss=$trainLogLoss%.4f valLoss=$valLogLoss%.4f time=${elapsed}%.1fs")
      
      CurvePoint(
        iteration = iter,
        trainAccuracy = result.trainMetrics.accuracy,
        trainF1Macro = result.trainMetrics.f1Macro,
        valAccuracy = result.valMetrics.accuracy,
        valF1Macro = result.valMetrics.f1Macro,
        trainLogLoss = trainLogLoss,
        valLogLoss = valLogLoss
      )
    }
    
    curves
  }
  
private def computeLogLoss(df: DataFrame): Double = {
    import df.sparkSession.implicits._

    val logLoss = df.select("label", "probability").as[(String, org.apache.spark.ml.linalg.Vector)]
      .map { case (label, prob) =>
        val labelIdx = try { label.toDouble.toInt } catch { case _: NumberFormatException => 
          // For string labels, we need to map them to indices
          // This is a simplified mapping - in practice you'd need the label indexer
          label.hashCode % prob.size
        }
        val trueProb = if (labelIdx >= 0 && labelIdx < prob.size) prob(labelIdx) else 0.0
        if (trueProb > 0) -math.log(trueProb) else 20.0
      }
      .reduce(_ + _) / df.count().toDouble
    logLoss
  }
  
  def generateLearningCurves(
      config: PipelineConfig,
      polarityTrainDF: DataFrame,
      polarityValDF: DataFrame,
      polarityTestDF: DataFrame,
      typeTrainDF: DataFrame,
      typeValDF: DataFrame,
      typeTestDF: DataFrame,
      binaryTrainDFs: Map[ClassKey, DataFrame] = Map.empty,
      binaryValDFs: Map[ClassKey, DataFrame] = Map.empty,
      binaryTestDFs: Map[ClassKey, DataFrame] = Map.empty
  )(implicit spark: SparkSession): LearningCurvesResult = {
    
    println("\n=== GENERATING LEARNING CURVES ===")
    
    val fusionPolarityCurves = if (config.learningCurveModels.contains("fusion")) {
      generateFusionLearningCurves(
        polarityTrainDF,
        polarityValDF,
        polarityTestDF,
        config,
        numClasses = 5
      )
    } else Seq.empty
    
    val fusionTypeCurves = if (config.learningCurveModels.contains("fusion")) {
      generateFusionLearningCurves(
        typeTrainDF,
        typeValDF,
        typeTestDF,
        config,
        numClasses = 3
      )
    } else Seq.empty
    
    val binaryCurves = if (config.learningCurveModels.contains("binary")) {
      generateBinaryLearningCurves(
        config,
        binaryTrainDFs,
        binaryValDFs,
        binaryTestDFs
      )
    } else Map.empty[ClassKey, Seq[CurvePoint]]
    
    LearningCurvesResult(fusionPolarityCurves, fusionTypeCurves, binaryCurves)
  }
  
  private def generateBinaryLearningCurves(
      config: PipelineConfig,
      binaryTrainDFs: Map[ClassKey, DataFrame],
      binaryValDFs: Map[ClassKey, DataFrame],
      binaryTestDFs: Map[ClassKey, DataFrame]
  )(implicit spark: SparkSession): Map[ClassKey, Seq[CurvePoint]] = {
    
    if (binaryTrainDFs.isEmpty || config.learningCurveBinaryModels <= 0) {
      return Map.empty
    }
    
    val allKeys = binaryTrainDFs.keys.toSeq
    val sampledKeys = Random.shuffle(allKeys).take(config.learningCurveBinaryModels)
    
    println(s"  Sampling ${sampledKeys.length} binary models for learning curves: ${sampledKeys.map(_.toString).mkString(", ")}")
    
    sampledKeys.map { key =>
      val trainDF = binaryTrainDFs(key)
      val valDF = binaryValDFs(key)
      
      if (trainDF.isEmpty || valDF.isEmpty) {
        key -> Seq.empty
      } else {
        val iterations = config.learningCurveIterations
        
        val curves = iterations.map { iter =>
          val startTime = System.currentTimeMillis()
          
          val lr = new LogisticRegression()
            .setMaxIter(iter)
            .setRegParam(0.01)
            .setElasticNetParam(0.0)
            .setStandardization(true)
            .setFitIntercept(true)
            .setFeaturesCol("features")
            .setLabelCol("label")
            .setWeightCol("weight")
            .setPredictionCol("prediction")
            .setProbabilityCol("probability")
            .setRawPredictionCol("rawPrediction")
            .setTol(1e-6)
          
          val model = lr.fit(trainDF)
          
          val trainPreds = model.transform(trainDF)
          val valPreds = model.transform(valDF)
          
          val trainLogLoss = computeLogLossBinary(trainPreds)
          val valLogLoss = computeLogLossBinary(valPreds)
          
          val evaluator = new MulticlassClassificationEvaluator()
            .setLabelCol("label")
            .setPredictionCol("prediction")
            .setMetricName("f1")
          
          val trainF1 = evaluator.setMetricName("f1").evaluate(trainPreds)
          val valF1 = evaluator.setMetricName("f1").evaluate(valPreds)
          val trainAcc = evaluator.setMetricName("accuracy").evaluate(trainPreds)
          val valAcc = evaluator.setMetricName("accuracy").evaluate(valPreds)
          
          val elapsed = (System.currentTimeMillis() - startTime) / 1000.0
          println(f"    ${key.toString} iter=$iter%3d: trainF1=$trainF1%.4f valF1=$valF1%.4f trainLoss=$trainLogLoss%.4f valLoss=$valLogLoss%.4f time=${elapsed}%.1fs")
          
          CurvePoint(
            iteration = iter,
            trainAccuracy = trainAcc,
            trainF1Macro = trainF1,
            valAccuracy = valAcc,
            valF1Macro = valF1,
            trainLogLoss = trainLogLoss,
            valLogLoss = valLogLoss
          )
        }
        key -> curves
      }
    }.toMap
  }
  
  private def computeLogLossBinary(df: DataFrame): Double = {
    import df.sparkSession.implicits._
    
    // Get unique labels to determine positive class index
    val labels = df.select("label").distinct().as[Double].collect().sorted
    // For binary classification with labels 0.0, 1.0: prob(1) = P(class=1.0)
    val positiveClassIndex = 1
    
    val logLoss = df.select("label", "probability").as[(Double, org.apache.spark.ml.linalg.Vector)]
      .map { case (label, prob) =>
        val trueProb = prob(positiveClassIndex)
        val clipped = math.max(math.min(trueProb, 1 - 1e-15), 1e-15)
        if (label == 1.0) -math.log(clipped) else -math.log(1 - clipped)
      }
      .reduce(_ + _) / df.count().toDouble
    logLoss
  }
  
  def saveLearningCurves(curves: LearningCurvesResult, path: String): Unit = {
    import java.io.PrintWriter
    import java.io.File
    
    new File(path).getParentFile.mkdirs()
    
    val json = toJSON(curves)
    val writer = new PrintWriter(new File(path))
    try {
      writer.println(json)
    } finally writer.close()
    println(s"Saved learning curves to $path")
  }
  
  private def toJSON(curves: LearningCurvesResult): String = {
    val polarityJsons = curves.fusionPolarity.map(c => 
      "{" + "\"iteration\":" + c.iteration + ",\"trainAccuracy\":" + c.trainAccuracy + ",\"trainF1Macro\":" + c.trainF1Macro + ",\"valAccuracy\":" + c.valAccuracy + ",\"valF1Macro\":" + c.valF1Macro + ",\"trainLogLoss\":" + c.trainLogLoss + ",\"valLogLoss\":" + c.valLogLoss + "}"
    ).mkString(",")
    
    val typeJsons = curves.fusionType.map(c => 
      "{" + "\"iteration\":" + c.iteration + ",\"trainAccuracy\":" + c.trainAccuracy + ",\"trainF1Macro\":" + c.trainF1Macro + ",\"valAccuracy\":" + c.valAccuracy + ",\"valF1Macro\":" + c.valF1Macro + ",\"trainLogLoss\":" + c.trainLogLoss + ",\"valLogLoss\":" + c.valLogLoss + "}"
    ).mkString(",")
    
    val binaryJsons = curves.binary.map { case (key, curves) =>
      val curveJsons = curves.map(c => 
        "{" + "\"iteration\":" + c.iteration + ",\"trainAccuracy\":" + c.trainAccuracy + ",\"trainF1Macro\":" + c.trainF1Macro + ",\"valAccuracy\":" + c.valAccuracy + ",\"valF1Macro\":" + c.valF1Macro + ",\"trainLogLoss\":" + c.trainLogLoss + ",\"valLogLoss\":" + c.valLogLoss + "}"
      ).mkString(",")
      "\"" + key.toString + "\": [" + curveJsons + "]"
    }.mkString(",")
    
    "{" + "\"fusionPolarity\": [" + polarityJsons + "]," + "\"fusionType\": [" + typeJsons + "]," + "\"binary\": {" + binaryJsons + "}" + "}"
  }
}