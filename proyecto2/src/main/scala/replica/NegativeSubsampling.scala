package replica

import org.apache.spark.rdd.RDD
import org.apache.spark.HashPartitioner
import org.apache.spark.ml.linalg.{Vector => MLVector, Vectors, SparseVector}
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import DataDocuments.{Document, TfidfDocument}
import balancing.BalancingMethods

case class BinaryDataset(
    classKey: ClassKey,
    trainPos: RDD[LabeledPoint],
    trainNeg: RDD[LabeledPoint],
    testPos: RDD[LabeledPoint],
    testNeg: RDD[LabeledPoint]
) {
  def train: RDD[LabeledPoint] = trainPos.union(trainNeg)
  def test: RDD[LabeledPoint] = testPos.union(testNeg)
  def trainCount: Long = train.count()
  def testCount: Long = test.count()
  def posTrainCount: Long = trainPos.count()
  def negTrainCount: Long = trainNeg.count()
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
      trainRatio: Double = 0.8,
      seed: Long = 42
  )(implicit spark: SparkSession): Map[ClassKey, BinaryDataset] = {

    import spark.implicits._

    val numPartitions = documents.getNumPartitions

    val tfidfById = tfidfDocs.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions))

    val tfidfWithNorm = tfidfById.mapValues { tfidf =>
      val norm = math.sqrt(tfidf.weights.values.map(v => v * v).sum)
      (tfidf.weights, norm)
    }

    val tfidfWithNormMap: Map[Long, (Map[Int, Double], Double)] = tfidfWithNorm.collectAsMap().toMap

    val docsDF = documentsToDataFrame(documents, spark)
    val dfWithStratum = BalancingMethods.createStratumColumn(docsDF)
    val (trainDF, testDF) = BalancingMethods.stratifiedSplit(dfWithStratum, "Type_Polarity", trainRatio, seed)

    val trainDocs = dataFrameToDocuments(trainDF)
    val testDocs = dataFrameToDocuments(testDF)

    val trainDocsById = trainDocs.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions))
    val testDocsById = testDocs.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions))

    centroids.keys.map { key =>
      val centroid = centroids(key)
      val centroidNorm = math.sqrt(centroid.toArray.map(v => v * v).sum)

      val trainPosDocs = trainDocsById.filter { case (_, doc) => ClassKey.matches(doc, key) }.values
      val testPosDocs = testDocsById.filter { case (_, doc) => ClassKey.matches(doc, key) }.values

      val nPosTrain = trainPosDocs.count()
      val nPosTest = testPosDocs.count()

      val trainNegCandidates = trainDocsById.filter { case (_, doc) => !ClassKey.matches(doc, key) }.values
      val testNegCandidates = testDocsById.filter { case (_, doc) => !ClassKey.matches(doc, key) }.values

      val trainNeg = if (key == ClassKey.PolarityKey(5)) {
        selectAllOtherPolarities(trainDocsById, tfidfWithNormMap)
      } else {
        selectHardNegatives(
          candidates = trainNegCandidates,
          tfidfWithNormMap = tfidfWithNormMap,
          centroid = centroid,
          centroidNorm = centroidNorm,
          targetCount = nPosTrain,
          seed = seed
        )
      }

      val testNeg = sampleNegatives(testNegCandidates, nPosTest, seed)

      val trainPosLP = trainPosDocs.map(doc => toLabeledPoint(doc, 1.0, tfidfWithNormMap))
      val trainNegLP = trainNeg.map(doc => toLabeledPoint(doc, 0.0, tfidfWithNormMap))
      val testPosLP = testPosDocs.map(doc => toLabeledPoint(doc, 1.0, tfidfWithNormMap))
      val testNegLP = testNeg.map(doc => toLabeledPoint(doc, 0.0, tfidfWithNormMap))

      key -> BinaryDataset(key, trainPosLP, trainNegLP, testPosLP, testNegLP)
    }.toMap
  }

  private def selectAllOtherPolarities(
      trainDocsById: RDD[(Long, Document)],
      tfidfWithNormMap: Map[Long, (Map[Int, Double], Double)]
  ): RDD[Document] = {
    trainDocsById.filter { case (_, doc) =>
      doc.polarity >= 1.0 && doc.polarity <= 4.0
    }.values
  }

  private def selectHardNegatives(
      candidates: RDD[Document],
      tfidfWithNormMap: Map[Long, (Map[Int, Double], Double)],
      centroid: MLVector,
      centroidNorm: Double,
      targetCount: Long,
      seed: Long
  ): RDD[Document] = {

    val sc = candidates.sparkContext
    val centroidBC = sc.broadcast((centroid, centroidNorm))
    val tfidfMapBC = sc.broadcast(tfidfWithNormMap)

    val withSim = candidates.mapPartitions { iter =>
      val (c, cNorm) = centroidBC.value
      val tfidfMap = tfidfMapBC.value
      iter.map { doc =>
        val (weights, norm) = tfidfMap.getOrElse(doc.id, (Map.empty[Int, Double], 0.0))
        val sim = cosineSim(weights, norm, c, cNorm)
        (doc, sim)
      }
    }

    val perPartition = (targetCount / candidates.getNumPartitions + 1).toInt
    
    val topNegativesSeq: Seq[(Document, Double)] = withSim
      .mapPartitions[Seq[(Document, Double)]](iter => Iterator(iter.toSeq.sortBy(-_._2).take(perPartition)))
      .reduce((a: Seq[(Document, Double)], b: Seq[(Document, Double)]) => (a ++ b).sortBy(-_._2).take(targetCount.toInt))
    
    val topNegatives: Seq[Document] = topNegativesSeq.map(_._1)

    sc.parallelize(topNegatives)
  }

  private def sampleNegatives(
      candidates: RDD[Document],
      targetCount: Long,
      seed: Long
  ): RDD[Document] = {
    val total = candidates.count()
    val fraction = if (total > 0) math.min(1.0, targetCount.toDouble / total) else 0.0
    candidates.sample(withReplacement = false, fraction, seed)
  }

  private def cosineSim(
      docWeights: Map[Int, Double],
      docNorm: Double,
      centroid: MLVector,
      centroidNorm: Double
  ): Double = {
    if (docNorm == 0.0 || centroidNorm == 0.0) return 0.0

    var dot = 0.0
    centroid match {
      case sv: SparseVector =>
        val indices = sv.indices
        val values = sv.values
        var i = 0
        while (i < indices.length) {
          val idx = indices(i)
          val cVal = values(i)
          docWeights.get(idx).foreach(dVal => dot += dVal * cVal)
          i += 1
        }
      case _ =>
        centroid.foreachActive { (idx, cVal) =>
          docWeights.get(idx).foreach(dVal => dot += dVal * cVal)
        }
    }
    dot / (docNorm * centroidNorm)
  }

  private def toLabeledPoint(
      doc: Document,
      label: Double,
      tfidfWithNormMap: Map[Long, (Map[Int, Double], Double)]
  ): LabeledPoint = {
    val (weights, _) = tfidfWithNormMap.getOrElse(doc.id, (Map.empty[Int, Double], 0.0))
    val vocabSize = if (tfidfWithNormMap.nonEmpty) {
      tfidfWithNormMap.values.flatMap(_._1.keys).max + 1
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