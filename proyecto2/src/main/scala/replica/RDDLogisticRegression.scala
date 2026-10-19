package replica

import org.apache.spark.mllib.classification.{LogisticRegressionModel, LogisticRegressionWithLBFGS}
import org.apache.spark.mllib.evaluation.BinaryClassificationMetrics
import org.apache.spark.mllib.linalg.Vector
import org.apache.spark.mllib.regression.LabeledPoint
import org.apache.spark.rdd.RDD
import org.apache.spark.SparkContext
import org.apache.spark.mllib.optimization.SquaredL2Updater

/**
 * RDD-based Logistic Regression using MLlib (RDD API).
 * NO DataFrames - pure RDD/MLlib implementation.
 * 
 * Uses LogisticRegressionWithLBFGS which is the MLlib RDD-based implementation.
 * This avoids DataFrames entirely and uses the RDD-based MLlib API.
 */
object RDDLogisticRegression {

  /**
   * Train a binary logistic regression model on RDD[LabeledPoint]
   * @param trainData Training data as RDD[LabeledPoint] (label, features)
   * @param numIterations Number of LBFGS iterations
   * @param regParam L2 regularization parameter
   * @return Trained LogisticRegressionModel
   */
  def train(
      trainData: RDD[org.apache.spark.mllib.regression.LabeledPoint],
      numIterations: Int = 100,
      regParam: Double = 0.01
  ): LogisticRegressionModel = {
    
    val trainer = new LogisticRegressionWithLBFGS()
      .setIntercept(true)  // Add intercept term
    
    // Configure optimizer
    trainer.optimizer
      .setNumIterations(numIterations)
      .setRegParam(regParam)
      .setUpdater(new SquaredL2Updater())  // L2 regularization
    
    // Train the model using trainer.run (not static run)
    val model = trainer.run(trainData)
    
    // Clear the threshold to get raw probabilities
    model.clearThreshold()
    
    model
  }

  /**
   * Predict probabilities for positive class on test data
   * @param model Trained LogisticRegressionModel
   * @param testData Test data as RDD[LabeledPoint]
   * @return RDD[(documentId, probability of positive class)]
   * NOTE: This uses label as documentId which is a simplification
   */
  def predictProbabilities(
      model: LogisticRegressionModel,
      testData: RDD[org.apache.spark.mllib.regression.LabeledPoint]
  ): RDD[(Long, Double)] = {
    testData.map { point =>
      (point.label.toLong, model.predict(point.features))
    }
  }

  /**
   * Predict with documentId preservation
   * @param model Trained model
   * @param data RDD[(documentId, LabeledPoint)]
   * @return RDD[(documentId, probability)]
   */
  def predictProbabilitiesWithId(
      model: LogisticRegressionModel,
      data: RDD[(Long, org.apache.spark.mllib.regression.LabeledPoint)]
  ): RDD[(Long, Double)] = {
    data.map { case (docId, point) =>
      (docId, model.predict(point.features))
    }
  }

  /**
   * Evaluate model on test data using MLlib metrics
   * @param model Trained model
   * @param testData Test data as RDD[LabeledPoint]
   * @return BinaryMetrics with AUC, F1, precision, recall, accuracy
   */
  def evaluate(
      model: LogisticRegressionModel,
      testData: RDD[org.apache.spark.mllib.regression.LabeledPoint]
  ): RDBinaryMetrics = {
    
    // Get predictions and labels
    val predictionsAndLabels = testData.map { point =>
      val prediction = model.predict(point.features)
      (prediction, point.label)
    }

    // Binary classification metrics (AUC)
    val binaryMetrics = new BinaryClassificationMetrics(predictionsAndLabels)
    val auc = binaryMetrics.areaUnderROC()

    // Multiclass metrics for F1, precision, recall, accuracy
    // Handle case where positive class (1.0) might not be present in test data
    val multiMetrics = new org.apache.spark.mllib.evaluation.MulticlassMetrics(predictionsAndLabels)
    val labels = multiMetrics.labels
    val hasPositiveClass = labels.contains(1.0)
    
    val (f1, precision, recall) = if (hasPositiveClass) {
      (multiMetrics.fMeasure(1.0), multiMetrics.precision(1.0), multiMetrics.recall(1.0))
    } else {
      (0.0, 0.0, 0.0)
    }
    val accuracy = multiMetrics.accuracy

    RDBinaryMetrics(
      auc = auc,
      f1 = f1,
      precision = precision,
      recall = recall,
      accuracy = accuracy
    )
  }

  /**
   * Train and evaluate a single binary model
   * @param trainData Training data as RDD[(documentId, LabeledPoint)]
   * @param valData Validation data as RDD[(documentId, LabeledPoint)]
   * @param testData Test data as RDD[(documentId, LabeledPoint)]
   * @return Trained model with predictions on all splits and metrics
   */
  def trainAndEvaluate(
      trainData: RDD[(Long, org.apache.spark.mllib.regression.LabeledPoint)],
      valData: RDD[(Long, org.apache.spark.mllib.regression.LabeledPoint)],
      testData: RDD[(Long, org.apache.spark.mllib.regression.LabeledPoint)],
      numIterations: Int = 100,
      regParam: Double = 0.01
  ): (LogisticRegressionModel, RDD[(Long, Double)], RDD[(Long, Double)], RDD[(Long, Double)], RDBinaryMetrics, Long) = {
    
    val startTime = System.currentTimeMillis()
    
    // Train model (extract LabeledPoint for training)
    val model = train(trainData.map(_._2), numIterations, regParam)
    
    // Predict on all splits preserving documentId
    val valPredictions = predictProbabilitiesWithId(model, valData)
    val testPredictions = predictProbabilitiesWithId(model, testData)
    val trainPredictions = predictProbabilitiesWithId(model, trainData)
    println(s"valPredictions count: ${valPredictions.count()}")
    println(s"testPredictions count: ${testPredictions.count()}")
    println(s"trainPredictions count: ${trainPredictions.count()}")
    
    // Evaluate on validation (extract LabeledPoint for evaluation)
    val metrics = evaluate(model, valData.map(_._2))
    
    val trainingTimeMs = System.currentTimeMillis() - startTime
    
    (model, trainPredictions, valPredictions, testPredictions, metrics, trainingTimeMs)
  }

  /**
   * Convert RDDLabeledPoint (with MLlib vector) to MLlib LabeledPoint
   */
  def toLabeledPoint(rddPoint: RDDLabeledPoint): org.apache.spark.mllib.regression.LabeledPoint = {
    org.apache.spark.mllib.regression.LabeledPoint(rddPoint.label, rddPoint.features)
  }

  /**
   * Convert RDD[RDDLabeledPoint] to RDD[LabeledPoint]
   */
  def toLabeledPoints(rddPoints: RDD[RDDLabeledPoint]): RDD[org.apache.spark.mllib.regression.LabeledPoint] = {
    rddPoints.map(toLabeledPoint)
  }
}