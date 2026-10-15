package replica

import org.apache.spark.rdd.RDD
import org.apache.spark.HashPartitioner
import org.apache.spark.ml.linalg.{Vector => MLVector, Vectors, SparseVector}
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

    val numPartitions = documents.getNumPartitions

    val tfidfById = tfidfDocs.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions))

    val tfidfWithNorm = tfidfById.mapValues { tfidf =>
      val norm = math.sqrt(tfidf.weights.values.map(v => v * v).sum)
      (tfidf.weights, norm)
    }

    val tfidfWithNormMap: Map[Long, (Map[Int, Double], Double)] = tfidfWithNorm.collectAsMap().toMap

    val docsDF = documentsToDataFrame(documents, spark)
    val dfWithStratum = BalancingMethods.createStratumColumn(docsDF)
    val (trainDF, valDF, testDF) = BalancingMethods.stratifiedSplit3Way(
      dfWithStratum, "Type_Polarity", trainRatio, valRatio, testRatio, seed
    )

    val trainDocs = dataFrameToDocuments(trainDF)
    val valDocs = dataFrameToDocuments(valDF)
    val testDocs = dataFrameToDocuments(testDF)

    val trainDocsById = trainDocs.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions))
    val valDocsById = valDocs.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions))
    val testDocsById = testDocs.keyBy(_.id).partitionBy(new HashPartitioner(numPartitions))

    val relevantKeys = centroids.keys.filter { key =>
      key.namespace == "polarity" || key.namespace == "type"
    }.toSeq.sortBy(_.toString)

    relevantKeys.map { key =>
      val centroid = centroids(key)
      val centroidNorm = math.sqrt(centroid.toArray.map(v => v * v).sum)

      val trainPosDocs = trainDocsById.filter { case (_, doc) => ClassKey.matches(doc, key) }.values
      val valPosDocs = valDocsById.filter { case (_, doc) => ClassKey.matches(doc, key) }.values
      val testPosDocs = testDocsById.filter { case (_, doc) => ClassKey.matches(doc, key) }.values

      val nPosTrain = trainPosDocs.count()
      val nPosVal = valPosDocs.count()
      val nPosTest = testPosDocs.count()

      val trainNegCandidates = trainDocsById.filter { case (_, doc) => !ClassKey.matches(doc, key) }.values
      val valNegCandidates = valDocsById.filter { case (_, doc) => !ClassKey.matches(doc, key) }.values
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
          seed = seed,
          maxCandidatesMultiplier = 10,
          useHardMining = false
        )
      }

      val valNeg = if (key == ClassKey.PolarityKey(5)) {
        selectAllOtherPolarities(valDocsById, tfidfWithNormMap)
      } else {
        selectHardNegatives(
          candidates = valNegCandidates,
          tfidfWithNormMap = tfidfWithNormMap,
          centroid = centroid,
          centroidNorm = centroidNorm,
          targetCount = nPosVal,
          seed = seed + 1,
          maxCandidatesMultiplier = 10,
          useHardMining = false
        )
      }

      val testNeg = if (key == ClassKey.PolarityKey(5)) {
        selectAllOtherPolarities(testDocsById, tfidfWithNormMap)
      } else {
        sampleNegatives(testNegCandidates, nPosTest, seed + 2)
      }

      val trainPosLP = trainPosDocs.map(doc => toLabeledPoint(doc, 1.0, tfidfWithNormMap))
      val trainNegLP = trainNeg.map(doc => toLabeledPoint(doc, 0.0, tfidfWithNormMap))
      val valPosLP = valPosDocs.map(doc => toLabeledPoint(doc, 1.0, tfidfWithNormMap))
      val valNegLP = valNeg.map(doc => toLabeledPoint(doc, 0.0, tfidfWithNormMap))
      val testPosLP = testPosDocs.map(doc => toLabeledPoint(doc, 1.0, tfidfWithNormMap))
      val testNegLP = testNeg.map(doc => toLabeledPoint(doc, 0.0, tfidfWithNormMap))

      key -> BinaryDataset3Way(key, trainPosLP, trainNegLP, valPosLP, valNegLP, testPosLP, testNegLP)
    }.toMap
  }

  private def selectAllOtherPolarities(
      docsById: RDD[(Long, Document)],
      tfidfWithNormMap: Map[Long, (Map[Int, Double], Double)]
  ): RDD[Document] = {
    docsById.filter { case (_, doc) =>
      doc.polarity >= 1.0 && doc.polarity <= 4.0
    }.values
  }

  private def selectHardNegatives(
      candidates: RDD[Document],
      tfidfWithNormMap: Map[Long, (Map[Int, Double], Double)],
      centroid: MLVector,
      centroidNorm: Double,
      targetCount: Long,
      seed: Long,
      maxCandidatesMultiplier: Int = 10,
      useHardMining: Boolean = true
  ): RDD[Document] = {

    if (!useHardMining) {
      return sampleNegatives(candidates, targetCount, seed)
    }

    val sc = candidates.sparkContext
    val centroidBC = sc.broadcast((centroid, centroidNorm))
    val tfidfMapBC = sc.broadcast(tfidfWithNormMap)

    val candidateLimit = targetCount * maxCandidatesMultiplier
    val sampledCandidates = if (candidates.count() > candidateLimit) {
      candidates.sample(withReplacement = false, candidateLimit.toDouble / candidates.count(), seed)
    } else {
      candidates
    }

    val withSim = sampledCandidates.mapPartitions { iter =>
      val (c, cNorm) = centroidBC.value
      val tfidfMap = tfidfMapBC.value
      iter.map { doc =>
        val (weights, norm) = tfidfMap.getOrElse(doc.id, (Map.empty[Int, Double], 0.0))
        val sim = cosineSim(weights, norm, c, cNorm)
        (doc, sim)
      }
    }

    val perPartition = (targetCount / sampledCandidates.getNumPartitions + 1).toInt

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
    if (targetCount <= 0) {
      return candidates.sparkContext.emptyRDD[Document]
    }
    val fraction = 0.1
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