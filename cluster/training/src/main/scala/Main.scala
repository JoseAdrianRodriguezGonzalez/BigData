import org.apache.spark.storage.StorageLevel
import org.apache.spark.sql.SparkSession
import data.{InspectParquet, Split}
import preprocessing.DataPreprocessor
object Main {
  def main(args: Array[String]): Unit = {
    val master = args.headOption.getOrElse("local[*]")
    val spark = SparkSession
      .builder()
      .appName("EpsilonTraining")
      .master(master)
      .getOrCreate()
    spark.sparkContext.setLogLevel("WARN")
    try {
      val trainData = InspectParquet.loadTrain(spark)
      val testData = InspectParquet.loadTest(spark)
      InspectParquet.inspect(trainData)
      val datasets = Split.split(
        trainData = trainData,
        testData = testData,
        trainRatio = 0.9,
        seed = 42
      )
      // ESto sirve solo para ver la distribucion
      // Split.showDistribution(datasets.train, "TRAIN")
      // Split.showDistribution(datasets.validation, "VALIDATION")
      // Split.showDistribution(datasets.test, "TEST")
      var trainVector: org.apache.spark.sql.DataFrame = null
      var validationVector: org.apache.spark.sql.DataFrame = null
      var testVector: org.apache.spark.sql.DataFrame = null

      var trainPCA: org.apache.spark.sql.DataFrame = null
      var validationPCA: org.apache.spark.sql.DataFrame = null
      var testPCA: org.apache.spark.sql.DataFrame = null
      try {
        trainVector = DataPreprocessor
          .toVector(datasets.train)
          .persist(StorageLevel.MEMORY_AND_DISK)
        validationVector = DataPreprocessor
          .toVector(datasets.validation)
          .persist(StorageLevel.MEMORY_AND_DISK)
        testVector = DataPreprocessor
          .toVector(datasets.test)
          .persist(StorageLevel.MEMORY_AND_DISK)

        // Materializamos esto por el LazyLoad
        trainVector.count()
        validationVector.count()
        testVector.count()
        /*PCA Reduccion*/

        val pcaModel = DataPreprocessor.fitPCA(train = trainVector, k = 256)
        trainPCA = DataPreprocessor
          .transform(pcaModel, trainVector)
          .persist(StorageLevel.MEMORY_AND_DISK)
        validationPCA = DataPreprocessor
          .transform(pcaModel, validationVector)
          .persist(StorageLevel.MEMORY_AND_DISK)
        testPCA = DataPreprocessor
          .transform(pcaModel, testVector)
          .persist(StorageLevel.MEMORY_AND_DISK)
        // Materializamso esto por el lazyload
        trainPCA.count()
        validationPCA.count()
        testPCA.count()
        // Varianza explicada
        DataPreprocessor.ExplainedVariance(trainPCA, pcaModel)
        // Vamos a eliminar de cache los datos que tenga del dataset original
        trainVector.unpersist(blocking = true)
        validationVector.unpersist(blocking = true)
        testVector.unpersist(blocking = true)
      } finally {
        if (trainVector != null) trainVector.unpersist(blocking = true)
        if (validationVector != null)
          validationVector.unpersist(blocking = true)
        if (testVector != null) testVector.unpersist(blocking = true)
        if (trainPCA != null) trainPCA.unpersist(blocking = true)
        if (validationPCA != null) validationPCA.unpersist(blocking = true)
        if (testPCA != null) testPCA.unpersist(blocking = true)
      }
    } finally {
      spark.stop()
    }
  }
}
