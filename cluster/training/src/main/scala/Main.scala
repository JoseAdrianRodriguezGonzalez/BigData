import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.storage.StorageLevel
import data.{InspectParquet, Split}
import preprocessing.DataPreprocessor
import model.{LinearSVMTrainer, MLPTrainer}
import evaluation.ClassificationMetrics

object Main {

  def main(args: Array[String]): Unit = {

    val master = args.headOption.getOrElse("local[*]")

    val spark = SparkSession
      .builder()
      .appName("EpsilonTraining")
      .master(master)
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    var trainVector: DataFrame = null
    var validationVector: DataFrame = null
    var trainPCA: DataFrame = null
    var validationPCA: DataFrame = null
    try {

      // --------------------------------------------------
      // 1. Load datasets
      // --------------------------------------------------

      println("\n========== DATA LOADING ==========")

      val trainData = InspectParquet.loadTrain(spark)
      val testData = InspectParquet.loadTest(spark)

      InspectParquet.inspect(trainData)

      // --------------------------------------------------
      // 2. Train / validation split
      // --------------------------------------------------

      println("\n========== DATA SPLITTING ==========")

      val datasets = Split.split(
        trainData = trainData,
        testData = testData,
        trainRatio = 0.9,
        seed = 42
      )

      // --------------------------------------------------
      // 3. Convert features to Spark vectors
      // --------------------------------------------------

      println("\n========== VECTOR CONVERSION ==========")

      trainVector = DataPreprocessor
        .toVector(datasets.train)
        .persist(StorageLevel.MEMORY_AND_DISK)

      validationVector = DataPreprocessor
        .toVector(datasets.validation)
        .persist(StorageLevel.MEMORY_AND_DISK)

      // Materialize cached datasets
      println(s"Train samples: ${trainVector.count()}")
      println(s"Validation samples: ${validationVector.count()}")

      // --------------------------------------------------
      // 4. PCA
      // --------------------------------------------------

      println("\n========== PCA ==========")

      val pcaModel = DataPreprocessor.fitPCA(
        train = trainVector,
        k = 256
      )

      trainPCA = DataPreprocessor
        .transform(pcaModel, trainVector)
        .persist(StorageLevel.MEMORY_AND_DISK)

      validationPCA = DataPreprocessor
        .transform(pcaModel, validationVector)
        .persist(StorageLevel.MEMORY_AND_DISK)

      println(s"Train PCA samples: ${trainPCA.count()}")
      println(s"Validation PCA samples: ${validationPCA.count()}")

      DataPreprocessor.ExplainedVariance(trainPCA, pcaModel)

      // The original vector representations are no longer needed.
      trainVector.unpersist(blocking = true)
      validationVector.unpersist(blocking = true)

      trainVector = null
      validationVector = null

      // --------------------------------------------------
      // 5. Train models
      // --------------------------------------------------

      println("\n========== MODEL TRAINING ==========")

      // Linear SVM
      val svmStart = System.nanoTime()

      val svmModel = LinearSVMTrainer.train(
        data = trainPCA,
        featuresCol = "inputsPCA",
        labelCol = "label",
        c = 39.58720344328767,
        maxIter = 100
      )

      val svmTime = (System.nanoTime() - svmStart) / 1e9

      println(f"Linear SVM training time: $svmTime%.2f seconds")

      // MLP
      val mlpStart = System.nanoTime()

      val mlpModel = MLPTrainer.train(
        data = trainPCA,
        inputSize = 256,
        featuresCol = "inputsPCA",
        labelCol = "label",
        maxIter = 100,
        blockSize = 128,
        seed = 42
      )

      val mlpTime = (System.nanoTime() - mlpStart) / 1e9

      println(f"MLP training time: $mlpTime%.2f seconds")

      // --------------------------------------------------
      // 6. Validation
      // --------------------------------------------------

      println("\n========== VALIDATION ==========")

      val svmPredictions = svmModel.transform(validationPCA)
      val mlpPredictions = mlpModel.transform(validationPCA)

      val svmResults = ClassificationMetrics.evaluate(
        svmPredictions,
        "Linear SVM"
      )

      val mlpResults = ClassificationMetrics.evaluate(
        mlpPredictions,
        "MLP"
      )

      println("\n--- Validation results ---")
      println(s"Linear SVM: $svmResults")
      println(s"MLP:        $mlpResults")

      // --------------------------------------------------
      // 7. Select best model using macro-F1
      // --------------------------------------------------

      println("\n========== MODEL SELECTION ==========")

      val useSVM = svmResults.f1Macro >= mlpResults.f1Macro

      val bestModelName =
        if (useSVM) "Linear SVM" else "MLP"

      println(s"Selected model: $bestModelName")

      // --------------------------------------------------
      // 8. Final test evaluation
      // --------------------------------------------------

      println("\n========== FINAL TEST EVALUATION ==========")

      // PCA was fitted only on train. Apply the same model to test.
      val testVector = DataPreprocessor.toVector(datasets.test)

      val testPCA = DataPreprocessor.transform(
        pcaModel,
        testVector
      )

      val testPredictions =
        if (useSVM) svmModel.transform(testPCA)
        else mlpModel.transform(testPCA)

      val testResults = ClassificationMetrics.evaluate(
        testPredictions,
        bestModelName
      )

      println("\n========== FINAL RESULTS ==========")
      println(s"Selected model: $bestModelName")
      println(s"Test results: $testResults")

    } finally {

      // --------------------------------------------------
      // 9. Release cached resources
      // --------------------------------------------------

      println("\n========== RESOURCE CLEANUP ==========")

      if (trainVector != null)
        trainVector.unpersist(blocking = true)

      if (validationVector != null)
        validationVector.unpersist(blocking = true)

      if (trainPCA != null)
        trainPCA.unpersist(blocking = true)

      if (validationPCA != null)
        validationPCA.unpersist(blocking = true)

      spark.stop()
    }
  }
}
