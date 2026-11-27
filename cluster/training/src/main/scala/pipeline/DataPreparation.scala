

package pipeline

import org.apache.spark.sql.SparkSession
import org.apache.spark.storage.StorageLevel

import data.{InspectParquet, Split}
import preprocessing.DataPreprocessor

object DataPreparation {

  def prepare(
      spark: SparkSession,
      pcaK: Int = 1200,
      trainRatio: Double = 0.9,
      seed: Long = 42
  ): PreparedData = {

    // 1. Load datasets
    val trainData = InspectParquet.loadTrain(spark)
    val testData = InspectParquet.loadTest(spark)

    // 2. Split training data
    val split = Split.split(
      trainData = trainData,
      testData = testData,
      trainRatio = trainRatio,
      seed = seed
    )

    // 3. Convert datasets to vectors
    val trainVectors = DataPreprocessor.toVector(split.train)
    val validationVectors = DataPreprocessor.toVector(split.validation)
    val testVectors = DataPreprocessor.toVector(split.test)

    // 4. Fit PCA exclusively on training data
    val pcaModel = DataPreprocessor.fitPCA(
      train = trainVectors,
      k = pcaK
    )

    // 5. Transform datasets
    val trainPCA = DataPreprocessor
      .transform(pcaModel, trainVectors)
      .persist(StorageLevel.DISK_ONLY)

    val validationPCA = DataPreprocessor
      .transform(pcaModel, validationVectors)
      .persist(StorageLevel.DISK_ONLY)

    val testPCA = DataPreprocessor
      .transform(pcaModel, testVectors)
      .persist(StorageLevel.DISK_ONLY)

    // 6. Materialize datasets
    trainPCA.count()
    validationPCA.count()
    testPCA.count()

    // 7. Report explained variance
    DataPreprocessor.ExplainedVariance(trainPCA, pcaModel)

    // 8. Show class distributions
    Split.showDistribution(trainPCA, "TRAIN")
    Split.showDistribution(validationPCA, "VALIDATION")
    Split.showDistribution(testPCA, "TEST")

    PreparedData(
      trainPCA = trainPCA,
      validationPCA = validationPCA,
      testPCA = testPCA,
      pcaModel = pcaModel
    )
  }

  def release(data: PreparedData): Unit = {
    data.trainPCA.unpersist()
    data.validationPCA.unpersist()
    data.testPCA.unpersist()
  }
}

