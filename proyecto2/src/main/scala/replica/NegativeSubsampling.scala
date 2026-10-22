package replica

import org.apache.spark.rdd.RDD
import org.apache.spark.HashPartitioner
import org.apache.spark.ml.linalg.{Vector => MLVector, Vectors, SparseVector}
import org.apache.spark.mllib.linalg.{Vector => MLLibVector, Vectors => MLLibVectors}
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import DataDocuments.{Document, TfidfDocument}
import balancing.BalancingMethods

case class BinaryDataset3Way(
    classKey: ClassKey,
    trainPos: RDD[LabeledPoint],
    trainNeg: RDD[LabeledPoint],
    valPos: RDD[LabeledPoint],
    valNeg: RDD[LabeledPoint],
    testPos: RDD[LabeledPoint],
    testNeg: RDD[LabeledPoint]
) {
  def train: RDD[LabeledPoint] = trainPos.union(trainNeg)
  def validation: RDD[LabeledPoint] = valPos.union(valNeg)
  def test: RDD[LabeledPoint] = testPos.union(testNeg)
  
  def trainCount: Long = train.count()
  def valCount: Long = validation.count()
  def testCount: Long = test.count()
  
  def posTrainCount: Long = trainPos.count()
  def negTrainCount: Long = trainNeg.count()
  def posValCount: Long = valPos.count()
  def negValCount: Long = valNeg.count()
  def posTestCount: Long = testPos.count()
  def negTestCount: Long = testNeg.count()
}

case class LabeledPoint(
    label: Double,
    features: MLVector,
    documentId: Long
)

object NegativeSubsampling {

  def buildBinaryDatasets(
      documents: RDD[Document],
      tfidfDocs: RDD[TfidfDocument],
      centroids: Map[ClassKey, MLVector],
      trainRatio: Double = 0.7,
      valRatio: Double = 0.2,
      testRatio: Double = 0.1,
      seed: Long = 42
  )(implicit spark: SparkSession): Map[ClassKey, BinaryDataset3Way] = {

    import spark.implicits._

    val numPartitions = 8

    val docsDF = documentsToDataFrame(documents, spark)
    val dfWithStratum = BalancingMethods.createStratumColumn(docsDF)
    val (trainDF, valDF, testDF) = BalancingMethods.stratifiedSplit3Way(
      dfWithStratum, "Type_Polarity", trainRatio, valRatio, testRatio, seed
    )

    val trainDocs = dataFrameToDocuments(trainDF)
    val valDocs = dataFrameToDocuments(valDF)
    val testDocs = dataFrameToDocuments(testDF)

    val relevantKeys = centroids.keys.filter { key =>
      key.namespace == "polarity" || key.namespace == "type"
    }.toArray.sortBy(_.toString)

    val keyToIdx = relevantKeys.zipWithIndex.toMap

    val trainDocsWithSplit = trainDocs.map(d => (d.id, (d, "train")))
    val valDocsWithSplit = valDocs.map(d => (d.id, (d, "val")))
    val testDocsWithSplit = testDocs.map(d => (d.id, (d, "test")))

    val docsWithSplit = trainDocsWithSplit
      .union(valDocsWithSplit)
      .union(testDocsWithSplit)
      .partitionBy(new HashPartitioner(numPartitions))
      .cache()

    val tfidfById = tfidfDocs.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions))

    val tfidfWithNorm = tfidfById.mapValues { tfidf =>
      val norm = math.sqrt(tfidf.weights.values.map(v => v * v).sum)
      (tfidf.weights, norm)
    }.cache()

    val keyBC = documents.sparkContext.broadcast(relevantKeys)
    val keyToIdxBC = documents.sparkContext.broadcast(keyToIdx)

    val docToClassIdxs = docsWithSplit.map { case (docId, (doc, split)) =>
      val idxs = keyBC.value.flatMap { key =>
        if (ClassKey.matches(doc, key)) Some(keyToIdx(key)) else None
      }
      (docId, (idxs, split))
    }.cache()

    val posCounts = docToClassIdxs
      .flatMap { case (_, (idxs, split)) =>
        idxs.map(idx => ((idx, split), 1L))
      }
      .reduceByKey(_ + _)
      .collectAsMap()

    // Simple random sampling for negatives - no joins
    val results = relevantKeys.zipWithIndex.map { case (key, idx) =>
      val trainPosDocs = docsWithSplit
        .filter { case (_, (doc, split)) => split == "train" && ClassKey.matches(doc, key) }
        .map { case (_, (doc, _)) => doc }
      val valPosDocs = docsWithSplit
        .filter { case (_, (doc, split)) => split == "val" && ClassKey.matches(doc, key) }
        .map { case (_, (doc, _)) => doc }
      val testPosDocs = docsWithSplit
        .filter { case (_, (doc, split)) => split == "test" && ClassKey.matches(doc, key) }
        .map { case (_, (doc, _)) => doc }

      val nPosTrain = posCounts.getOrElse((idx, "train"), 0L)
      val nPosVal = posCounts.getOrElse((idx, "val"), 0L)
      val nPosTest = posCounts.getOrElse((idx, "test"), 0L)

      val trainNeg = if (key == ClassKey.PolarityKey(5)) {
        selectAllOtherPolarities(docsWithSplit, "train")
      } else {
        // Simple random sampling from all other documents
        val negCandidates = docsWithSplit
          .filter { case (_, (doc, split)) => split == "train" && !ClassKey.matches(doc, key) }
          .map { case (_, (doc, _)) => doc }
        negCandidates.sample(withReplacement = false, math.min(1.0, nPosTrain.toDouble / negCandidates.count()), seed)
      }

      val valNeg = if (key == ClassKey.PolarityKey(5)) {
        selectAllOtherPolarities(docsWithSplit, "val")
      } else {
        val negCandidates = docsWithSplit
          .filter { case (_, (doc, split)) => split == "val" && !ClassKey.matches(doc, key) }
          .map { case (_, (doc, _)) => doc }
        negCandidates.sample(withReplacement = false, math.min(1.0, nPosVal.toDouble / negCandidates.count()), seed + 1)
      }

      val testNeg = if (key == ClassKey.PolarityKey(5)) {
        selectAllOtherPolarities(docsWithSplit, "test")
      } else {
        val negCandidates = docsWithSplit
          .filter { case (_, (doc, split)) => split == "test" && !ClassKey.matches(doc, key) }
          .map { case (_, (doc, _)) => doc }
        negCandidates.sample(withReplacement = false, math.min(1.0, nPosTest.toDouble / negCandidates.count()), seed + 2)
      }

      val tfidfWeightsMap = tfidfDocs
        .map { tfidf => (tfidf.id, tfidf.weights) }
        .collectAsMap()
        .toMap

      val trainPosLP = trainPosDocs.map(doc => toLabeledPoint(doc, 1.0, tfidfWeightsMap))
      val trainNegLP = trainNeg.map(doc => toLabeledPoint(doc, 0.0, tfidfWeightsMap))
      val valPosLP = valPosDocs.map(doc => toLabeledPoint(doc, 1.0, tfidfWeightsMap))
      val valNegLP = valNeg.map(doc => toLabeledPoint(doc, 0.0, tfidfWeightsMap))
      val testPosLP = testPosDocs.map(doc => toLabeledPoint(doc, 1.0, tfidfWeightsMap))
      val testNegLP = testNeg.map(doc => toLabeledPoint(doc, 0.0, tfidfWeightsMap))

      key -> BinaryDataset3Way(key, trainPosLP, trainNegLP, valPosLP, valNegLP, testPosLP, testNegLP)
    }.toMap

    docsWithSplit.unpersist()
    tfidfWithNorm.unpersist()
    docToClassIdxs.unpersist()

    results
  }

  private def selectAllOtherPolarities(
      docsWithSplit: RDD[(Long, (Document, String))],
      split: String
  ): RDD[Document] = {
    docsWithSplit
      .filter { case (_, (doc, s)) => s == split && doc.polarity >= 1.0 && doc.polarity <= 4.0 }
      .map { case (_, (doc, _)) => doc }
  }

  private def toLabeledPoint(
      doc: Document,
      label: Double,
      tfidfWeightsMap: scala.collection.immutable.Map[Long, Map[Int, Double]]
  ): LabeledPoint = {
    val weights = tfidfWeightsMap.getOrElse(doc.id, Map.empty[Int, Double])
    val vocabSize = if (tfidfWeightsMap.nonEmpty) {
      tfidfWeightsMap.values.flatMap(_.keys).max + 1
    } else 0
    val indices = weights.keys.toArray.sorted
    val values = indices.map(weights)
    val vector = Vectors.sparse(vocabSize, indices, values)
    LabeledPoint(label, vector, doc.id)
  }

  private def documentsToDataFrame(
      documents: RDD[Document],
      spark: SparkSession
  ): DataFrame = {
    import spark.implicits._
    documents.map { doc =>
      (doc.id, doc.title, doc.text, doc.polarity, doc.town, doc.region, doc.documentType)
    }.toDF("id", "Title", "Review", "Polarity", "Town", "Region", "Type")
  }

  private def dataFrameToDocuments(df: DataFrame): RDD[Document] = {
    df.rdd.map { row =>
      Document(
        id = row.getAs[Long]("id"),
        title = row.getAs[String]("Title"),
        text = row.getAs[String]("Review"),
        polarity = row.getAs[Double]("Polarity"),
        town = row.getAs[String]("Town"),
        region = row.getAs[String]("Region"),
        documentType = row.getAs[String]("Type")
      )
    }
  }
}