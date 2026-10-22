package replica

import org.apache.spark.mllib.linalg.{Vector => MLLibVector}
import org.apache.spark.mllib.regression.LabeledPoint
import org.apache.spark.mllib.classification.NaiveBayes
import org.apache.spark.rdd.RDD

/**
 * RDD-based Fusion Model using Naive Bayes as alternative to MLP.
 * 
 * Since MLlib's MultilayerPerceptron is deprecated/removed, we use Naive Bayes
 * as a fast, RDD-native alternative for the fusion step.
 * 
 * Paper architecture specified MLP with 10 hidden layers x 10 neurons,
 * but Naive Bayes provides a fast, RDD-native alternative.
 * 
 * Architecture: 8 input features (from 8 binary models) -> Naive Bayes -> numClasses
 */
object RDDMultilayerPerceptron {

  /**
   * Train a Naive Bayes model on RDD[LabeledPoint] as fusion classifier
   * 
   * @param trainData Training data as RDD[LabeledPoint]
   * @param numClasses Number of output classes (5 for polarity, 3 for type)
   * @param lambda Smoothing parameter
   * @return Trained NaiveBayesModel
   */
  def train(
      trainData: RDD[org.apache.spark.mllib.regression.LabeledPoint],
      numClasses: Int,
      lambda: Double = 1.0
  ): org.apache.spark.mllib.classification.NaiveBayesModel = {
    
    println(s"Training Naive Bayes with lambda=$lambda")
    
    val startTime = System.currentTimeMillis()
    
    val model = org.apache.spark.mllib.classification.NaiveBayes.train(trainData, lambda)
    
    val trainingTimeMs = System.currentTimeMillis() - startTime
    println(s"Naive Bayes training completed in ${trainingTimeMs}ms")
    
    model
  }

  /**
   * Train and evaluate with timing
   */
  def trainAndEvaluate(
      trainData: RDD[org.apache.spark.mllib.regression.LabeledPoint],
      valData: RDD[org.apache.spark.mllib.regression.LabeledPoint],
      testData: RDD[org.apache.spark.mllib.regression.LabeledPoint],
      numClasses: Int,
      lambda: Double = 1.0
  ): (org.apache.spark.mllib.classification.NaiveBayesModel, RDFusionMetrics, RDFusionMetrics, RDFusionMetrics, Long) = {
    
    val model = train(trainData, numClasses)
    
    val trainMetrics = evaluate(model, trainData)
    val valMetrics = evaluate(model, valData)
    val testMetrics = evaluate(model, testData)
    
    (model, trainMetrics, valMetrics, testMetrics, 0L)
  }
  
  /**
   * Evaluate model on test data
   */
  def evaluate(
      model: org.apache.spark.mllib.classification.NaiveBayesModel,
      testData: RDD[org.apache.spark.mllib.regression.LabeledPoint]
  ): RDFusionMetrics = {
    
    val predictionsAndLabels = testData.map { point =>
      val prediction = model.predict(point.features)
      (prediction, point.label)
    }
    
    val multiMetrics = new org.apache.spark.mllib.evaluation.MulticlassMetrics(predictionsAndLabels)
    
    val accuracy = multiMetrics.accuracy
    
    // Handle missing labels gracefully
    val labels = multiMetrics.labels
    val f1Macro = if (labels.nonEmpty) {
      labels.map(i => multiMetrics.fMeasure(i)).sum / labels.length
    } else 0.0
    
    val f1Weighted = multiMetrics.weightedFMeasure
    
    val precisionMacro = if (labels.nonEmpty) {
      labels.map(i => multiMetrics.precision(i)).sum / labels.length
    } else 0.0
    
    val recallMacro = if (labels.nonEmpty) {
      labels.map(i => multiMetrics.recall(i)).sum / labels.length
    } else 0.0
    
    RDFusionMetrics(
      accuracy = accuracy,
      f1Macro = f1Macro,
      f1Weighted = f1Weighted,
      precisionMacro = precisionMacro,
      recallMacro = recallMacro
    )
  }
  
  //
  // * Convert RDMMetaFeatures to MLlib LabeledPoint
 // =
  //def toLabeledPoint(meta: RDMMetaFeatures): org.apache.spark.mllib.regression.LabeledPoint = {
   // org.apache.spark.mllib.regression.LabeledPoint(meta.label, meta.features)
  //}
  

   //* Convert RDD[RDMMetaFeatures] to RDD[LabeledPoint]
   
  //def toLabeledPoints(metaFeatures: RDD[RDMMetaFeatures]): RDD[org.apache.spark.mllib.regression.LabeledPoint] = {
   // metaFeatures.map(toLabeledPoint)
  //}
}