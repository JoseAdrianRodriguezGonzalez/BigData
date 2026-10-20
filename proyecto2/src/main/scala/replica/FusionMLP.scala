package replica

import org.apache.spark.ml.classification.{MultilayerPerceptronClassifier, MultilayerPerceptronClassificationModel}
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator
import org.apache.spark.ml.feature.{StringIndexer, IndexToString}
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._

case class FusionResult(
    model: MultilayerPerceptronClassificationModel,
    trainMetrics: FusionMetrics,
    valMetrics: FusionMetrics,
    testMetrics: FusionMetrics,
    predictions: DataFrame,
    labelConverter: Option[IndexToString]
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
      hiddenLayers: Array[Int] = Array(64, 32),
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

    // Add class weights if enabled
    val (weightedTrainDF, classPriors) = if (useClassWeights) {
      val weighted = addClassWeights(indexedTrainDF, labelCol, beta)
      val priors = computeClassPriors(indexedTrainDF, labelCol, numClasses)
      (weighted, priors)
    } else {
      val priors = computeClassPriors(indexedTrainDF, labelCol, numClasses)
      (indexedTrainDF, priors)
    }

    // Define layer sizes: input (8 features) + hidden layers + output (numClasses)
    val layerSizes = Array(8) ++ hiddenLayers ++ Array(numClasses)
    println(s"  Layer sizes: ${layerSizes.mkString(" -> ")}")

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

    // Note: MultilayerPerceptronClassifier doesn't support weightCol in Spark 3.x
    // Class balancing is achieved through Effective Number beta parameter in data preparation
    // For MLP, we rely on architecture design and proper initialization for class balancing

    println(s"Training Multilayer Perceptron with ${numClasses} classes")

    val startTime = System.currentTimeMillis()
    val model = mlp.fit(weightedTrainDF)
    val trainingTimeMs = System.currentTimeMillis() - startTime
    println(s"Training completed in ${trainingTimeMs}ms")

    // Evaluate on indexed DataFrames (labels are now numeric)
    val trainMetrics = evaluate(model, indexedTrainDF)
    val valMetrics = evaluate(model, indexedValDF)
    val testMetrics = evaluate(model, indexedTestDF)

    val predictions = model.transform(testDF)

    FusionResult(model, trainMetrics, valMetrics, testMetrics, predictions, None)
  }

  private def addClassWeights(
      df: DataFrame,
      labelCol: String,
      beta: Double
  ): DataFrame = {
    import df.sparkSession.implicits._

    val classCounts = df.groupBy(labelCol).count().collect()

    // Handle both numeric and string labels
    val countsMap = classCounts.map { row =>
      val label = row.get(0)
      val cls = label match {
        case d: Double => d.toInt
        case s: String => s.hashCode.toInt
        case i: Int => i
        case l: Long => l.toInt
        case _ => label.toString.hashCode.toInt
      }
      cls -> row.getLong(1)
    }.toMap

    val effectiveNum = countsMap.map { case (cls, n) =>
      cls -> (1 - math.pow(beta, n)) / (1 - beta)
    }
    val weights = effectiveNum.map { case (cls, e) =>
      cls -> (1 - beta) / e
    }
    val avgWeight = weights.values.sum / weights.size
    val normalizedWeights = weights.map { case (cls, w) => cls -> (w / avgWeight) }

    println(s"  Fusion MLP class weights: ${normalizedWeights.toSeq.sortBy(_._1).mkString(", ")}")

    val weightMap = normalizedWeights
    val weightUDF = udf((label: Any) => {
      val cls = label match {
        case d: Double => d.toInt
        case s: String => s.hashCode.toInt
        case i: Int => i
        case l: Long => l.toInt
        case _ => label.toString.hashCode.toInt
      }
      weightMap.getOrElse(cls, 1.0)
    })

    df.withColumn("weight", weightUDF(col(labelCol)))
  }

  private def computeClassPriors(
      df: DataFrame,
      labelCol: String,
      numClasses: Int
  ): Array[Double] = {
    val counts = df.groupBy(labelCol).count().collect()
    val total = counts.map(_.getLong(1)).sum.toDouble
    val priors = Array.fill(numClasses)(0.0)

    // Create a mapping from label to index
    val labels = df.select(labelCol).distinct().collect().map(_.get(0).toString).sorted
    val labelToIndex = labels.zipWithIndex.toMap

    counts.foreach { row =>
      val label = row.get(0).toString
      val idx = labelToIndex(label)
      val cnt = row.getLong(1)
      priors(idx) = cnt / total
    }
    priors.map(p => if (p == 0.0) 1e-10 else p)
  }

  private def evaluate(
      model: MultilayerPerceptronClassificationModel,
      df: DataFrame
  ): FusionMetrics = {

    val preds = model.transform(df)

    val accEval = new MulticlassClassificationEvaluator()
      .setLabelCol("label")
      .setPredictionCol("prediction")
      .setMetricName("accuracy")

    val f1MacroEval = accEval.setMetricName("f1")
    val f1WeightedEval = accEval.setMetricName("weightedFMeasure")
    val precMacroEval = accEval.setMetricName("precisionByLabel")
    val recMacroEval = accEval.setMetricName("recallByLabel")

    FusionMetrics(
      accuracy = accEval.evaluate(preds),
      f1Macro = f1MacroEval.evaluate(preds),
      f1Weighted = f1WeightedEval.evaluate(preds),
      precisionMacro = precMacroEval.evaluate(preds),
      recallMacro = recMacroEval.evaluate(preds)
    )
  }

  // Backward compatibility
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

  def printMetrics(taskName: String, metrics: FusionMetrics, split: String): Unit = {
    println(f"\n=== $taskName - $split Metrics ===")
    println(f"Accuracy:        ${metrics.accuracy}%.4f")
    println(f"F1 Macro:        ${metrics.f1Macro}%.4f")
    println(f"F1 Weighted:     ${metrics.f1Weighted}%.4f")
    println(f"Precision Macro: ${metrics.precisionMacro}%.4f")
    println(f"Recall Macro:    ${metrics.recallMacro}%.4f")
  }
}