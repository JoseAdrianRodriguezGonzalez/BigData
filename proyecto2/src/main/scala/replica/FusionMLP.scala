package replica

import org.apache.spark.ml.classification.{MultilayerPerceptronClassifier, MultilayerPerceptronClassificationModel}
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator
import org.apache.spark.ml.feature.{StringIndexer, IndexToString}
import org.apache.spark.ml.linalg.{Vector => MLVector, Vectors => MLVectors}
import org.apache.spark.ml.param.ParamMap
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types.DoubleType

/**
 * Helper to compute macro-metrics from predictions using a confusion matrix.
 * Avoids the mutable evaluator bug where reusing the same MulticlassClassificationEvaluator
 * for different metric names produces incorrect results.
 */
object MacroMetrics {

  /**
   * Compute all macro/micro metrics from prediction DataFrame.
   * Builds a confusion matrix once and derives all metrics from it.
   */
  def compute(preds: DataFrame, numClasses: Int): FusionMetrics = {
    // Build confusion matrix: (label, prediction) -> count
    val confusion = preds.select("label", "prediction")
      .rdd
      .map { row =>
        (row.getDouble(0).toInt, row.getDouble(1).toInt)
      }
      .countByValue()

    // Compute accuracy
    val totalCorrect = confusion.collect { case ((label, pred), count) if label == pred => count }.sum
    val total = confusion.valuesIterator.sum.toDouble
    val accuracy = if (total > 0) totalCorrect / total else 0.0

    // Compute per-class metrics from confusion matrix
    // Collect all class indices that appear
    val allClasses = confusion.keys.map { case (label, _) => label }.toSet

    // Per-class: TP, FP, FN
    val tp = allClasses.map { c =>
      confusion.getOrElse((c, c), 0L)
    }.toArray

    val fp = allClasses.map { c =>
      confusion.keysIterator.map { case (l, p) => if (l != c && p == c) 1 else 0 }.sum.toLong
    }.toArray

    val fn = allClasses.map { c =>
      confusion.keysIterator.map { case (l, p) => if (l == c && p != c) 1 else 0 }.sum.toLong
    }.toArray

    // Per-class precision and recall
    val precisionPerClass = tp.zip(fp).map { case (t, f) =>
      if (t + f == 0) 0.0 else t.toDouble / (t + f)
    }

    val recallPerClass = tp.zip(fn).map { case (t, n) =>
      if (t + n == 0) 0.0 else t.toDouble / (t + n)
    }

    // Macro F1 = average of per-class F1
    val f1PerClass = precisionPerClass.zip(recallPerClass).map { case (p, r) =>
      if (p + r == 0) 0.0 else 2.0 * p * r / (p + r)
    }
    val f1Macro = if (f1PerClass.nonEmpty) f1PerClass.sum / f1PerClass.length else 0.0

    // Macro precision = average of per-class precision
    val precisionMacro = if (precisionPerClass.nonEmpty) precisionPerClass.sum / precisionPerClass.length else 0.0

    // Macro recall = average of per-class recall
    val recallMacro = if (recallPerClass.nonEmpty) recallPerClass.sum / recallPerClass.length else 0.0

    // F1 weighted by support (document count per class)
    val supportPerClass = allClasses.map { c =>
      confusion.keysIterator.map { case (l, _) => if (l == c) 1 else 0 }.sum.toDouble
    }
    val totalSupport = supportPerClass.sum
    val f1Weighted = if (totalSupport > 0) {
      f1PerClass.zip(supportPerClass).map { case (f, s) => f * s / totalSupport }.sum
    } else 0.0

    FusionMetrics(
      accuracy = accuracy,
      f1Macro = f1Macro,
      f1Weighted = f1Weighted,
      precisionMacro = precisionMacro,
      recallMacro = recallMacro
    )
  }
}

case class FusionResult(
    model: MultilayerPerceptronClassificationModel,
    trainMetrics: FusionMetrics,
    valMetrics: FusionMetrics,
    testMetrics: FusionMetrics,
    predictions: DataFrame,
    labelConverter: Option[IndexToString],
    // Calibration artifacts
    temperature: Double = 1.0,
    classThresholds: Array[Double] = Array.empty,
    logitAdjustment: Array[Double] = Array.empty
)

case class FusionMetrics(
    accuracy: Double,
    f1Macro: Double,
    f1Weighted: Double,
    precisionMacro: Double,
    recallMacro: Double
)

object FusionMLP {

  def trainFromDataFrames(
      trainDF: DataFrame,
      valDF: DataFrame,
      testDF: DataFrame,
      numClasses: Int,
      labelCol: String = "label",
      featuresCol: String = "features",
      maxIter: Int = 200,
      seed: Long = 42,
      useClassWeights: Boolean = true,
      beta: Double = 0.99,
      hiddenLayers: Array[Int] = Array(17, 35),
      solver: String = "l-bfgs",
      blockSize: Int = 128,
      stepSize: Double = 0.03
  )(implicit spark: SparkSession): FusionResult = {

    import spark.implicits._

    println(s"Training Multilayer Perceptron on meta-features")
    println(s"  Architecture: [8, ${hiddenLayers.mkString(", ")} $numClasses]")
    println(s"  Max iterations: $maxIter, Solver: $solver, Block size: $blockSize")
    println(s"  useClassWeights=$useClassWeights, beta=$beta")

    // Check if label column is string and needs indexing
    val (indexedTrainDF, indexedValDF, indexedTestDF, labelIndexer) = {
      val labelType = trainDF.schema(labelCol).dataType
      if (labelType == org.apache.spark.sql.types.StringType) {
        println(s"  Label column '$labelCol' is StringType, applying StringIndexer")
        val indexer = new StringIndexer()
          .setInputCol(labelCol)
          .setOutputCol(labelCol + "_indexed")
          .setHandleInvalid("keep")
          .fit(trainDF)
        val indexedTrain = indexer.transform(trainDF)
          .withColumnRenamed(labelCol, labelCol + "_original")
          .withColumnRenamed(labelCol + "_indexed", labelCol)
        val indexedVal = indexer.transform(valDF)
          .withColumnRenamed(labelCol, labelCol + "_original")
          .withColumnRenamed(labelCol + "_indexed", labelCol)
        val indexedTest = indexer.transform(testDF)
          .withColumnRenamed(labelCol, labelCol + "_original")
          .withColumnRenamed(labelCol + "_indexed", labelCol)
        (indexedTrain, indexedVal, indexedTest, Some(indexer))
      } else {
        (trainDF, valDF, testDF, None)
      }
    }

    // Note: MultilayerPerceptronClassifier doesn't support weightCol in Spark 3.x
    // Class balancing: logit adjustment via bias initialization + temperature scaling
    if (useClassWeights) {
      println(s"  Note: useClassWeights=true but MLP doesn't support instance weights; using logit adjustment + temperature scaling")
    }
    val weightedTrainDF = indexedTrainDF

    // Define layer sizes: input (8 features) + hidden layers + output (numClasses)
    val layerSizes = Array(8) ++ hiddenLayers ++ Array(numClasses)
    println(s"  Layer sizes: ${layerSizes.mkString(" -> ")}")

    // ===== LOGIT ADJUSTMENT: Compute class priors for inference-time adjustment =====
    // Menon et al. (2021): add log(prior) during TRAINING.
    // For INFERENCE on a model trained WITHOUT adjustment, we add log(1/prior) = -log(prior)
    // to boost minority classes (small prior -> large positive boost).
    val classPriors = computeClassPriors(indexedTrainDF, labelCol, numClasses)
    val logitAdjustment = classPriors.map(p => -math.log(p))  // -log(prior) = log(1/prior)
    println(s"  Class priors: ${classPriors.mkString(", ")}")
    println(s"  Logit adjustment (-log priors): ${logitAdjustment.mkString(", ")}")

    val mlp = new MultilayerPerceptronClassifier()
      .setLayers(layerSizes)
      .setMaxIter(maxIter)
      .setSeed(seed)
      .setFeaturesCol(featuresCol)
      .setLabelCol(labelCol)
      .setPredictionCol("prediction")
      .setProbabilityCol("probability")
      .setRawPredictionCol("rawPrediction")
      .setSolver(solver)
      .setBlockSize(blockSize)
      .setStepSize(stepSize)
      .setTol(1e-6)

    println(s"Training Multilayer Perceptron with ${numClasses} classes")

    val startTime = System.currentTimeMillis()
    val model = mlp.fit(weightedTrainDF)
    val trainingTimeMs = System.currentTimeMillis() - startTime
    println(s"Training completed in ${trainingTimeMs}ms")

    // Apply logit adjustment during calibration (Menon et al., 2021)
    // We add log(prior) to logits during calibration instead of modifying model weights

    // ===== TEMPERATURE SCALING + PER-CLASS THRESHOLDS on validation =====
    println("  Fitting temperature scaling and per-class thresholds on validation set...")
    val (temperature, classThresholds) = calibrateOnValidation(model, indexedValDF, numClasses, logitAdjustment)
    println(s"  Optimal temperature: $temperature")
    println(s"  Per-class thresholds: ${classThresholds.mkString(", ")}")

    // Apply calibration to validation and test predictions
    val calibratedValPreds = applyCalibration(model.transform(indexedValDF), temperature, classThresholds, numClasses, logitAdjustment)
    val calibratedTestPreds = applyCalibration(model.transform(indexedTestDF), temperature, classThresholds, numClasses, logitAdjustment)

    // Evaluate with calibrated predictions
    val trainMetrics = evaluate(model, indexedTrainDF, numClasses)
    val valMetrics = evaluateFromCalibrated(calibratedValPreds, numClasses)
    val testMetrics = evaluateFromCalibrated(calibratedTestPreds, numClasses)

    // Final test predictions with calibration
    val finalPredictions = calibratedTestPreds

    FusionResult(
      model = model,
      trainMetrics = trainMetrics,
      valMetrics = valMetrics,
      testMetrics = testMetrics,
      predictions = finalPredictions,
      labelConverter = None,
      temperature = temperature,
      classThresholds = classThresholds,
      logitAdjustment = logitAdjustment
    )
  }

  /**
   * Compute class priors from training data.
   * Returns array of length numClasses with prior probabilities.
   */
  private def computeClassPriors(df: DataFrame, labelCol: String, numClasses: Int): Array[Double] = {
    val counts = df.groupBy(labelCol).count()
      .orderBy(labelCol)
      .collect()
    val total = counts.map(_.getLong(1)).sum.toDouble
    val priors = Array.fill(numClasses)(0.0)
    counts.foreach { row =>
      val cls = row.getDouble(0).toInt
      val cnt = row.getLong(1)
      if (cls >= 0 && cls < numClasses) priors(cls) = cnt.toDouble / total
    }
    // Smooth with small epsilon to avoid log(0)
    priors.map(p => math.max(p, 1e-10))
  }

  /**
   * Apply logit adjustment by modifying the output layer bias.
   * In Spark MLP, the last layer weights include bias as the last element of weight vector per neuron.
   * We add log(prior) to the bias of each output neuron.
   */
  private def applyLogitAdjustment(
      model: MultilayerPerceptronClassificationModel,
      logitAdjustment: Array[Double],
      layerSizes: Array[Int]
  ): MultilayerPerceptronClassificationModel = {

    // Get the weights from the trained model
    val weights = model.weights.toArray
    val outputLayerSize = layerSizes.last
    val prevLayerSize = layerSizes(layerSizes.length - 2)

    // In Spark MLP, weights are stored as a single vector:
    // For each layer (except input): (inputSize + 1) * outputSize weights (including bias)
    // The bias for each output neuron is the last element in its weight vector
    // For output layer: each neuron has (prevLayerSize + 1) weights, where the last is bias
    // Bias index for class i = i * (prevLayerSize + 1) + prevLayerSize

    // Create a mutable copy of weights
    val adjustedWeights = weights.clone()

    // Add logit adjustment to output layer biases
    for (i <- 0 until outputLayerSize) {
      val biasIndex = i * (prevLayerSize + 1) + prevLayerSize
      if (biasIndex < adjustedWeights.length) {
        adjustedWeights(biasIndex) += logitAdjustment(i)
      }
    }

    // Create new model with adjusted weights using copy + reflection on weights field
    val newModel = model.copy(ParamMap.empty)
    val weightsField = classOf[MultilayerPerceptronClassificationModel].getDeclaredField("weights")
    weightsField.setAccessible(true)
    weightsField.set(newModel, MLVectors.dense(adjustedWeights))
    newModel
  }

  /**
   * Calibrate on validation set: fit temperature and per-class thresholds.
   * Applies logit adjustment (Menon et al., 2021) by adding log(prior) to logits.
   * Returns (temperature, classThresholds)
   */
  private def calibrateOnValidation(
      model: MultilayerPerceptronClassificationModel,
      valDF: DataFrame,
      numClasses: Int,
      logitAdjustment: Array[Double]
  ): (Double, Array[Double]) = {

    val preds = model.transform(valDF)

    // Extract logits (rawPrediction) and true labels
    // Labels may be 0-indexed (0-4) or 1-indexed (1-5), detect and normalize to 0-indexed
    val logitsAndLabels = preds.select("rawPrediction", "label")
      .rdd
      .map { row =>
        val raw = row.getAs[MLVector](0).toArray
        val label = row.schema("label").dataType match {
          case _: org.apache.spark.sql.types.StringType =>
            row.getString(1).toDouble.toInt
          case _: org.apache.spark.sql.types.DoubleType =>
            row.getDouble(1).toInt
          case _ =>
            row.getAs[Any](1).toString.toDouble.toInt
        }
        // Normalize to 0-indexed: if max label == numClasses, it's 1-indexed
        val normalizedLabel = if (label >= numClasses) label - 1 else label
        // Apply logit adjustment: add log(prior) to each logit
        val adjustedRaw = raw.zip(logitAdjustment).map { case (logit, adj) => logit + adj }
        (adjustedRaw, normalizedLabel)
      }
      .collect()

    // Fit temperature by minimizing NLL on validation
    val temperature = fitTemperature(logitsAndLabels, numClasses)

    // Apply temperature and find per-class thresholds maximizing macro-F1
    val classThresholds = fitClassThresholds(logitsAndLabels, temperature, numClasses)

    (temperature, classThresholds)
  }

  /**
   * Fit temperature scaling parameter by minimizing NLL on validation.
   * Uses grid search for simplicity (could use optimizer).
   */
  private def fitTemperature(
      logitsAndLabels: Array[(Array[Double], Int)],
      numClasses: Int
  ): Double = {

    val temperatures = (0.5 to 3.0 by 0.1).toArray ++ Array(3.5, 4.0, 4.5, 5.0)
    var bestT = 1.0
    var bestNLL = Double.PositiveInfinity

    for (t <- temperatures) {
      var nll = 0.0
      for ((logits, label) <- logitsAndLabels) {
        // Apply temperature and compute log-softmax
        val scaled = logits.map(_ / t)
        val maxLogit = scaled.max
        val expSum = scaled.map(l => math.exp(l - maxLogit)).sum
        val logProb = scaled(label) - maxLogit - math.log(expSum)
        nll -= logProb
      }
      nll /= logitsAndLabels.length

      if (nll < bestNLL) {
        bestNLL = nll
        bestT = t
      }
    }
    bestT
  }

  /**
   * Fit per-class thresholds on validation to maximize macro-F1.
   * For each class, find threshold on calibrated probability.
   */
  private def fitClassThresholds(
      logitsAndLabels: Array[(Array[Double], Int)],
      temperature: Double,
      numClasses: Int
  ): Array[Double] = {

    // Compute calibrated probabilities for all samples
    val probsAndLabels = logitsAndLabels.map { case (logits, label) =>
      val scaled = logits.map(_ / temperature)
      val maxLogit = scaled.max
      val expSum = scaled.map(l => math.exp(l - maxLogit)).sum
      val probs = scaled.map(l => math.exp(l - maxLogit) / expSum)
      (probs, label)
    }

    // For each class, find optimal threshold
    val thresholds = Array.fill(numClasses)(0.5)
    val thresholdGrid = (0.1 to 0.9 by 0.05).toArray

    for (c <- 0 until numClasses) {
      var bestThresh = 0.5
      var bestF1 = -1.0

      for (thresh <- thresholdGrid) {
        // Predict class c if prob[c] > thresh, else find max among others
        var tp = 0
        var fp = 0
        var fn = 0

        for ((probs, label) <- probsAndLabels) {
          val pred = if (probs(c) > thresh) c else {
            // Find max probability class excluding c
            probs.zipWithIndex.filter(_._1 != c).maxBy(_._1)._2
          }

          if (pred == c && label == c) tp += 1
          else if (pred == c && label != c) fp += 1
          else if (pred != c && label == c) fn += 1
        }

        val prec = if (tp + fp == 0) 0.0 else tp.toDouble / (tp + fp)
        val rec = if (tp + fn == 0) 0.0 else tp.toDouble / (tp + fn)
        val f1 = if (prec + rec == 0) 0.0 else 2 * prec * rec / (prec + rec)

        if (f1 > bestF1) {
          bestF1 = f1
          bestThresh = thresh
        }
      }
      thresholds(c) = bestThresh
    }
    thresholds
  }

  /**
   * Apply temperature scaling, logit adjustment, and per-class thresholds to predictions.
   */
  private def applyCalibration(
      preds: DataFrame,
      temperature: Double,
      classThresholds: Array[Double],
      numClasses: Int,
      logitAdjustment: Array[Double]
  ): DataFrame = {

    import preds.sparkSession.implicits._

    // UDF to apply calibration
    val calibrateUDF = udf { (rawPrediction: MLVector) =>
      val logits = rawPrediction.toArray
      // Apply logit adjustment: add log(prior) to each logit
      val adjustedLogits = logits.zip(logitAdjustment).map { case (logit, adj) => logit + adj }
      // Temperature scaling
      val scaled = adjustedLogits.map(_ / temperature)
      val maxLogit = scaled.max
      val expSum = scaled.map(l => math.exp(l - maxLogit)).sum
      val probs = scaled.map(l => math.exp(l - maxLogit) / expSum)

      // Apply per-class thresholds
      // Prediction: class with max prob, but suppress if below threshold
      var bestClass = 0
      var bestProb = -1.0
      for (c <- 0 until numClasses) {
        val adjustedProb = if (probs(c) >= classThresholds(c)) probs(c) else 0.0
        if (adjustedProb > bestProb) {
          bestProb = adjustedProb
          bestClass = c
        }
      }
      bestClass.toDouble
    }

    preds.withColumn("prediction", calibrateUDF(col("rawPrediction")))
  }

  /**
   * Evaluate from already calibrated predictions DataFrame.
   */
  private def evaluateFromCalibrated(
      preds: DataFrame,
      numClasses: Int
  ): FusionMetrics = {
    MacroMetrics.compute(preds, numClasses)
  }

  private def evaluate(
      model: MultilayerPerceptronClassificationModel,
      df: DataFrame,
      numClasses: Int
  ): FusionMetrics = {
    val preds = model.transform(df)
    MacroMetrics.compute(preds, numClasses)
  }

  def printMetrics(taskName: String, metrics: FusionMetrics, split: String): Unit = {
    println(f"\n=== $taskName - $split Metrics ===")
    println(f"Accuracy:        ${metrics.accuracy}%.4f")
    println(f"F1 Macro:        ${metrics.f1Macro}%.4f")
    println(f"F1 Weighted:     ${metrics.f1Weighted}%.4f")
    println(f"Precision Macro: ${metrics.precisionMacro}%.4f")
    println(f"Recall Macro:    ${metrics.recallMacro}%.4f")
  }

  // Backward compatibility with old MetaFeatureBuilder API
  def train(
      metaFeatures: MetaFeatureMatrix,
      numClasses: Int,
      maxIter: Int = 100,
      seed: Long = 42
  )(implicit spark: SparkSession): FusionResult = {
    import spark.implicits._
    val trainDF = metaFeatures.train.select("metaFeatures", "label")
      .withColumnRenamed("metaFeatures", "features")
    val valDF = metaFeatures.validation.select("metaFeatures", "label")
      .withColumnRenamed("metaFeatures", "features")
    val testDF = metaFeatures.test.select("metaFeatures", "label")
      .withColumnRenamed("metaFeatures", "features")
    trainFromDataFrames(trainDF, valDF, testDF, numClasses, maxIter = maxIter, seed = seed)
  }

  def trainWithLabelConverter(
      metaFeatures: MetaFeatureMatrix,
      numClasses: Int,
      labelConverter: IndexToString,
      maxIter: Int = 100,
      seed: Long = 42
  )(implicit spark: SparkSession): FusionResult = {
    val result = train(metaFeatures, numClasses, maxIter, seed)
    result.copy(labelConverter = Some(labelConverter))
  }
}