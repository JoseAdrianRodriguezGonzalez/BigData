package replica

import org.apache.spark.ml.classification.{LogisticRegression, LogisticRegressionModel}
import org.apache.spark.ml.evaluation.{BinaryClassificationEvaluator, MulticlassClassificationEvaluator}
import org.apache.spark.ml.linalg.{Vector => MLVector, Vectors => MLVectors}
import org.apache.spark.mllib.linalg.{Vector => MLLibVector}
import org.apache.spark.mllib.regression.LabeledPoint
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._

/**
 * Weighted Binary Logistic Regression using ML (DataFrame) API.
 * Supports instance weights via weightCol for handling class imbalance.
 * Used for binary classifiers where MLlib RDD API doesn't support weights.
 */
object WeightedBinaryLR {

  case class WeightedBinaryResult(
      model: LogisticRegressionModel,
      trainPredictions: DataFrame,
      valPredictions: DataFrame,
      testPredictions: DataFrame,
      metrics: RDBinaryMetrics,
      trainingTimeMs: Long,
      optimalThreshold: Double = 0.5
  )

  /**
   * Train a weighted binary logistic regression model
   * @param trainDF DataFrame with columns: documentId, label, features, weight
   * @param valDF Validation DataFrame with same schema
   * @param testDF Test DataFrame with same schema
   * @param numIterations Max iterations
   * @param regParam L2 regularization
   * @param optimizeThreshold Whether to optimize threshold on validation set (default true)
   * @param thresholdMetric Metric to optimize: "f1", "precision", "recall", "balancedAccuracy" (default "f1")
   * @return Trained model with predictions and metrics
   */
  def trainAndEvaluate(
      trainDF: DataFrame,
      valDF: DataFrame,
      testDF: DataFrame,
      numIterations: Int = 100,
      regParam: Double = 0.01,
      optimizeThreshold: Boolean = true,
      thresholdMetric: String = "f1"
  )(implicit spark: SparkSession): WeightedBinaryResult = {

    import spark.implicits._

    val startTime = System.currentTimeMillis()

    // Determine feature size from training data metadata or infer from first row
    val featureSize = getFeatureSize(trainDF)
    println(s"    WeightedBinaryLR: feature size = $featureSize")
    println(s"    WeightedBinaryLR: trainDF features schema = ${trainDF.schema("features").metadata}")
    
    // Set feature metadata to ensure consistent feature size
    val trainDFWithMeta = setFeatureMetadata(trainDF, featureSize)
    val valDFWithMeta = setFeatureMetadata(valDF, featureSize)
    val testDFWithMeta = setFeatureMetadata(testDF, featureSize)
    println(s"    WeightedBinaryLR: trainDFWithMeta features schema = ${trainDFWithMeta.schema("features").metadata}")

    val lr = new LogisticRegression()
      .setMaxIter(numIterations)
      .setRegParam(regParam)
      .setElasticNetParam(0.0)
      .setStandardization(true)
      .setFitIntercept(true)
      .setFeaturesCol("features")
      .setLabelCol("label")
      .setWeightCol("weight")
      .setProbabilityCol("probability")
      .setRawPredictionCol("rawPrediction")
      .setPredictionCol("prediction")

    val model = lr.fit(trainDFWithMeta)

    // Optimize threshold on validation set if requested
    val optimalThreshold = if (optimizeThreshold) {
      findOptimalThreshold(model, valDFWithMeta, thresholdMetric)
    } else {
      0.5
    }

    // Set optimal threshold on model
    model.setThreshold(optimalThreshold)

    val trainPreds = model.transform(trainDFWithMeta)
      .select("documentId", "label", "probability", "rawPrediction", "prediction")

    val valPreds = model.transform(valDFWithMeta)
      .select("documentId", "label", "probability", "rawPrediction", "prediction")

    val testPreds = model.transform(testDFWithMeta)
      .select("documentId", "label", "probability", "rawPrediction", "prediction")

    println(s"  trainPreds count: ${trainPreds.count()}")
    println(s"  valPreds count: ${valPreds.count()}")
    println(s"  testPreds count: ${testPreds.count()}")
    println(s"  Optimal threshold: $optimalThreshold (metric: $thresholdMetric)")

    val metrics = evaluate(model, valDFWithMeta)

    val trainingTimeMs = System.currentTimeMillis() - startTime

    WeightedBinaryResult(model, trainPreds, valPreds, testPreds, metrics, trainingTimeMs, optimalThreshold)
  }

  /**
   * Train a binary logistic regression model WITHOUT validation/test evaluation.
   * FAST MODE for OOF: only trains on trainDF, no threshold tuning, no val/test predictions.
   * @param trainDF DataFrame with columns: documentId, label, features, weight
   * @param numIterations Max iterations
   * @param regParam L2 regularization
   * @return Trained model (threshold = 0.5)
   */
  def trainOnly(
      trainDF: DataFrame,
      numIterations: Int = 100,
      regParam: Double = 0.01
  )(implicit spark: SparkSession): LogisticRegressionModel = {

    import spark.implicits._

    val featureSize = getFeatureSize(trainDF)
    val trainDFWithMeta = setFeatureMetadata(trainDF, featureSize)

    val lr = new LogisticRegression()
      .setMaxIter(numIterations)
      .setRegParam(regParam)
      .setElasticNetParam(0.0)
      .setStandardization(true)
      .setFitIntercept(true)
      .setFeaturesCol("features")
      .setLabelCol("label")
      .setWeightCol("weight")
      .setProbabilityCol("probability")
      .setRawPredictionCol("rawPrediction")
      .setPredictionCol("prediction")

    val model = lr.fit(trainDFWithMeta)
    model.setThreshold(0.5)
    model
  }

  /**
   * Find optimal threshold by evaluating different thresholds on validation data.
   * @param model Trained logistic regression model
   * @param valDF Validation DataFrame
   * @param metric Metric to optimize: "f1", "precision", "recall", "balancedAccuracy"
   * @return Optimal threshold value
   */
  def findOptimalThreshold(
      model: LogisticRegressionModel,
      valDF: DataFrame,
      metric: String = "f1"
  )(implicit spark: SparkSession): Double = {

    import spark.implicits._

    // Get probabilities from model (threshold doesn't affect probability column)
    val predsWithProb = model.transform(valDF)
      .select("label", "probability")
      .as[(Double, org.apache.spark.ml.linalg.Vector)]
      .collect()

    // Determine positive class index from model's label metadata or assume 1.0 is positive
    // For binary classification, probability vector indices correspond to sorted class labels
    val positiveClassIndex = 1  // Default: class 1.0 is positive (index 1 for labels 0.0, 1.0)
    
    // Extract positive class probability for each row
    val labelsAndProbs = predsWithProb.map { case (label, prob) =>
      (label, prob(positiveClassIndex))
    }

    // Try thresholds from 0.05 to 0.95
    val thresholds = (5 to 95 by 5).map(_ / 100.0)
    
    var bestThreshold = 0.5
    var bestScore = -1.0

    for (threshold <- thresholds) {
      val predictions = labelsAndProbs.map { case (label, prob) =>
        val pred = if (prob >= threshold) 1.0 else 0.0
        (pred, label)
      }

      val score = metric.toLowerCase match {
        case "f1" => computeF1(predictions)
        case "precision" => computePrecision(predictions)
        case "recall" => computeRecall(predictions)
        case "balancedaccuracy" => computeBalancedAccuracy(predictions)
        case _ => computeF1(predictions)
      }

      if (score > bestScore) {
        bestScore = score
        bestThreshold = threshold
      }
    }

    println(f"    Threshold tuning: best $metric = $bestScore%.4f at threshold = $bestThreshold%.2f")
    bestThreshold
  }

  private def computeF1(predictions: Array[(Double, Double)]): Double = {
    val tp = predictions.count { case (pred, label) => pred == 1.0 && label == 1.0 }
    val fp = predictions.count { case (pred, label) => pred == 1.0 && label == 0.0 }
    val fn = predictions.count { case (pred, label) => pred == 0.0 && label == 1.0 }
    
    if (tp + fp == 0 || tp + fn == 0) return 0.0
    
    val precision = tp.toDouble / (tp + fp)
    val recall = tp.toDouble / (tp + fn)
    
    if (precision + recall == 0) 0.0 else 2 * precision * recall / (precision + recall)
  }

  private def computePrecision(predictions: Array[(Double, Double)]): Double = {
    val tp = predictions.count { case (pred, label) => pred == 1.0 && label == 1.0 }
    val fp = predictions.count { case (pred, label) => pred == 1.0 && label == 0.0 }
    if (tp + fp == 0) 0.0 else tp.toDouble / (tp + fp)
  }

  private def computeRecall(predictions: Array[(Double, Double)]): Double = {
    val tp = predictions.count { case (pred, label) => pred == 1.0 && label == 1.0 }
    val fn = predictions.count { case (pred, label) => pred == 0.0 && label == 1.0 }
    if (tp + fn == 0) 0.0 else tp.toDouble / (tp + fn)
  }

  private def computeBalancedAccuracy(predictions: Array[(Double, Double)]): Double = {
    val tp = predictions.count { case (pred, label) => pred == 1.0 && label == 1.0 }
    val tn = predictions.count { case (pred, label) => pred == 0.0 && label == 0.0 }
    val fp = predictions.count { case (pred, label) => pred == 1.0 && label == 0.0 }
    val fn = predictions.count { case (pred, label) => pred == 0.0 && label == 1.0 }
    
    val tpr = if (tp + fn == 0) 0.0 else tp.toDouble / (tp + fn)
    val tnr = if (tn + fp == 0) 0.0 else tn.toDouble / (tn + fp)
    
    (tpr + tnr) / 2.0
  }

  private def evaluate(model: LogisticRegressionModel, df: DataFrame)(implicit spark: SparkSession): RDBinaryMetrics = {
    import spark.implicits._

    val preds = model.transform(df)

    val aucEval = new BinaryClassificationEvaluator()
      .setLabelCol("label")
      .setRawPredictionCol("rawPrediction")
      .setMetricName("areaUnderROC")

    val f1Eval = new MulticlassClassificationEvaluator()
      .setLabelCol("label")
      .setPredictionCol("prediction")
      .setMetricName("f1")

    val precEval = f1Eval.setMetricName("precisionByLabel")
    val recEval = f1Eval.setMetricName("recallByLabel")
    val accEval = f1Eval.setMetricName("accuracy")

    RDBinaryMetrics(
      auc = aucEval.evaluate(preds),
      f1 = f1Eval.evaluate(preds),
      precision = precEval.evaluate(preds),
      recall = recEval.evaluate(preds),
      accuracy = accEval.evaluate(preds)
    )
  }

  /**
   * Convert RDD[(docId, LabeledPoint)] to weighted DataFrame
   * Computes class weights using effective number of samples (Cui et al., CVPR 2019)
   */
  def toWeightedDF(
      data: org.apache.spark.rdd.RDD[(Long, org.apache.spark.mllib.regression.LabeledPoint)],
      beta: Double = 0.9999
  )(implicit spark: SparkSession): DataFrame = {

    import spark.implicits._

    // Count positive and negative samples
    val posCount = data.filter(_._2.label == 1.0).count()
    val negCount = data.filter(_._2.label == 0.0).count()

    // Effective number weights (Cui et al., CVPR 2019)
    val effPos = (1 - math.pow(beta, posCount)) / (1 - beta)
    val effNeg = (1 - math.pow(beta, negCount)) / (1 - beta)
    val weightPos = (1 - beta) / effPos
    val weightNeg = (1 - beta) / effNeg

    println(s"  Binary class weights: pos=$weightPos (count=$posCount), neg=$weightNeg (count=$negCount)")

    // Convert to DataFrame with weight column, converting MLlib vectors to ML vectors
    data.map { case (docId, lp) =>
      val weight = if (lp.label == 1.0) weightPos else weightNeg
      val mlFeatures = lp.features match {
        case sv: org.apache.spark.mllib.linalg.SparseVector =>
          MLVectors.sparse(sv.size, sv.indices, sv.values)
        case dv: org.apache.spark.mllib.linalg.DenseVector =>
          MLVectors.dense(dv.values)
      }
      (docId, lp.label, mlFeatures, weight)
    }.toDF("documentId", "label", "features", "weight")
  }

  /**
   * Apply probability calibration (Platt Scaling) to model predictions.
   * Fits a logistic regression on the model's predicted probabilities vs true labels.
   * @param model Original trained model
   * @param valDF Validation DataFrame with true labels
   * @return Tuple of (original model, Platt scaling coefficients (A, B) where p_cal = 1/(1+exp(A*logit+B)))
   */
  def calibrateProbabilities(
      model: LogisticRegressionModel,
      valDF: DataFrame
  )(implicit spark: SparkSession): (LogisticRegressionModel, (Double, Double)) = {

    import spark.implicits._

    // Get predictions on validation set
    val preds = model.transform(valDF)
      .select("label", "probability")
      .as[(Double, org.apache.spark.ml.linalg.Vector)]
      .collect()

    // Extract positive class probability and label
    val calibrationData = preds.map { case (label, prob) =>
      (prob(1), label) // (predicted_prob, true_label)
    }

    // Fit Platt scaling: logistic regression on logit(prob) vs label
    // logit(p) = log(p / (1-p))
    val plattData = calibrationData.map { case (prob, label) =>
      val clippedProb = math.max(math.min(prob, 1.0 - 1e-15), 1e-15)
      val logit = math.log(clippedProb / (1.0 - clippedProb))
      org.apache.spark.mllib.regression.LabeledPoint(label, org.apache.spark.mllib.linalg.Vectors.dense(logit))
    }

    // Train Platt scaling model (logistic regression on logit)
    val sc = spark.sparkContext
    val plattTrainer = new org.apache.spark.mllib.classification.LogisticRegressionWithLBFGS()
      .setIntercept(true)
    plattTrainer.optimizer.setNumIterations(100).setRegParam(0.01)
    val plattModel = plattTrainer.run(sc.parallelize(plattData))

    val plattCoeff = plattModel.weights(0)
    val plattIntercept = plattModel.intercept

    println(f"  Platt scaling fitted: A=$plattCoeff%.4f, B=$plattIntercept%.4f")

    (model, (plattCoeff, plattIntercept))
  }

  /**
   * Apply Platt scaling calibration to a probability value.
   * @param prob Original predicted probability
   * @param plattParams Tuple of (A, B) from calibrateProbabilities
   * @return Calibrated probability
   */
  def applyPlattScaling(prob: Double, plattParams: (Double, Double)): Double = {
    val (a, b) = plattParams
    val clippedProb = math.max(math.min(prob, 1.0 - 1e-15), 1e-15)
    val logit = math.log(clippedProb / (1.0 - clippedProb))
    val calibratedLogit = a * logit + b
    1.0 / (1.0 + math.exp(-calibratedLogit))
  }

  /**
   * Get feature size from DataFrame metadata or infer from first row.
   */
  private def getFeatureSize(df: DataFrame): Int = {
    import org.apache.spark.ml.attribute.AttributeGroup
    
    // Try to get from metadata
    val featuresField = df.schema("features")
    val attrGroup = AttributeGroup.fromStructField(featuresField)
    attrGroup.numAttributes match {
      case Some(size) if size > 0 => return size
      case _ =>
    }
    
    // Fallback: infer from first row
    val firstRow = df.select("features").first()
    if (firstRow != null) {
      val vec = firstRow.getAs[org.apache.spark.ml.linalg.Vector](0)
      return vec.size
    }
    
    // Default fallback
    10000
  }

  /**
   * Set feature metadata on DataFrame to ensure consistent feature size.
   */
  private def setFeatureMetadata(df: DataFrame, featureSize: Int): DataFrame = {
    import org.apache.spark.ml.attribute.{AttributeGroup, NumericAttribute}
    import org.apache.spark.sql.functions.col
    
    val attrs = (0 until featureSize).map(i => NumericAttribute.defaultAttr.withIndex(i).withName(s"feature_$i"))
    val attrGroup = new AttributeGroup("features", attrs.toArray.map(_.asInstanceOf[org.apache.spark.ml.attribute.Attribute]))
    val metadata = attrGroup.toMetadata()
    
    df.withColumn("features", col("features").as("features", metadata))
  }
}