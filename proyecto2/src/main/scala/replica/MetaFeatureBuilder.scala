package replica

import org.apache.spark.ml.feature.{VectorAssembler, StringIndexer, StringIndexerModel}
import org.apache.spark.ml.linalg.{Vector, Vectors, DenseVector}
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._

case class MetaFeatureMatrix(
    train: DataFrame,
    validation: DataFrame,
    test: DataFrame,
    labelIndexer: Option[StringIndexerModel],
    classOrder: Seq[ClassKey]
)

object MetaFeatureBuilder {

  sealed trait TargetTask
  case object PolarityTask extends TargetTask
  case object TypeTask extends TargetTask

  def build(
      binaryResults: Map[ClassKey, BinaryModelResult],
      documents: DataFrame,
      task: TargetTask
  )(implicit spark: SparkSession): MetaFeatureMatrix = {

    import spark.implicits._

    val relevantKeys = task match {
      case PolarityTask =>
        binaryResults.keys.filter(_.namespace == "polarity").toSeq.sortBy(_.toString)
      case TypeTask =>
        binaryResults.keys.filter(_.namespace == "type").toSeq.sortBy(_.toString)
    }
    println(s"MetaFeatureBuilder: relevantKeys for $task = ${relevantKeys.map(_.toString)}")

    val labelCol = task match {
      case PolarityTask => "polarity"
      case TypeTask => "documentType"
    }

    var baseDF = documents.select("documentId", labelCol).withColumnRenamed(labelCol, "rawLabel")

    relevantKeys.foreach { key =>
      val probCol = s"prob_${key.toString.replace(":", "_")}"
      val keyStr = key.toString.replace(":", "_")

      val allPreds = binaryResults(key).trainPredictions
        .union(binaryResults(key).valPredictions)
        .union(binaryResults(key).testPredictions)
        .select("documentId", "probability")
        .withColumn(probCol, col("probability").getItem(1))
        .drop("probability")

      baseDF = baseDF.join(allPreds, "documentId")
    }

    val probCols = relevantKeys.map(k => s"prob_${k.toString.replace(":", "_")}")
    val assembler = new VectorAssembler()
      .setInputCols(probCols.toArray)
      .setOutputCol("metaFeatures")

    val assembled = assembler.transform(baseDF)

    val (indexedDF, indexer) = task match {
      case PolarityTask =>
        val df = assembled.withColumn("label", (col("rawLabel") - 1).cast("double"))
        (df, None)
      case TypeTask =>
        val idx = new StringIndexer()
          .setInputCol("rawLabel")
          .setOutputCol("label")
          .setHandleInvalid("keep")
          .fit(assembled)
        (idx.transform(assembled), Some(idx))
    }

    val (trainDF, valDF, testDF) = splitByDocumentId(indexedDF, 0.7, 0.2, 0.1, 42)

    MetaFeatureMatrix(trainDF, valDF, testDF, indexer, relevantKeys)
  }

  private def splitByDocumentId(
      df: DataFrame,
      trainRatio: Double,
      valRatio: Double,
      testRatio: Double,
      seed: Long
  ): (DataFrame, DataFrame, DataFrame) = {
    val withSplit = df.withColumn("splitHash",
      abs(hash(col("documentId").cast("string")) % 100))

    val train = withSplit.filter(col("splitHash") < (trainRatio * 100).toInt).drop("splitHash")
    val valid = withSplit.filter(col("splitHash") >= (trainRatio * 100).toInt &&
                                  col("splitHash") < ((trainRatio + valRatio) * 100).toInt).drop("splitHash")
    val test = withSplit.filter(col("splitHash") >= ((trainRatio + valRatio) * 100).toInt).drop("splitHash")

    (train, valid, test)
  }
}