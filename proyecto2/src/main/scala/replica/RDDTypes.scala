package replica

import org.apache.spark.ml.classification.LogisticRegressionModel
import org.apache.spark.mllib.linalg.{Vector => MLLibVector, SparseVector => MLLibSparseVector}
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.DataFrame

/**
 * Core RDD-native data structures for the pipeline.
 * NO DataFrames - pure RDD/MLlib types only.
 */

// RDD-native labeled point using MLlib vectors (not Spark ML vectors)
case class RDDLabeledPoint(
    label: Double,
    features: MLLibVector,
    documentId: Long
)

// RDD-native binary dataset for one-vs-all classification
case class RDBinaryDataset3Way(
    classKey: ClassKey,
    trainPos: RDD[RDDLabeledPoint],
    trainNeg: RDD[RDDLabeledPoint],
    valPos: RDD[RDDLabeledPoint],
    valNeg: RDD[RDDLabeledPoint],
    testPos: RDD[RDDLabeledPoint],
    testNeg: RDD[RDDLabeledPoint]
) {
  def train: RDD[RDDLabeledPoint] = trainPos.union(trainNeg)
  def validation: RDD[RDDLabeledPoint] = valPos.union(valNeg)
  def test: RDD[RDDLabeledPoint] = testPos.union(testNeg)
  
  def posTrainCount: Long = trainPos.count()
  def negTrainCount: Long = trainNeg.count()
  def posValCount: Long = valPos.count()
  def negValCount: Long = valNeg.count()
  def posTestCount: Long = testPos.count()
  def negTestCount: Long = testNeg.count()
}

// RDD-native meta-features: documentId + probability vector + label
case class RDMMetaFeatures(
    documentId: Long,
    features: Array[Double],  // 8-dim probability vector (serializable)
    label: String  // 0-4 for polarity, 0-2 for type
) {
  def toMLLibVector: org.apache.spark.mllib.linalg.Vector = {
    org.apache.spark.mllib.linalg.Vectors.dense(features)
  }
  
  def toMLVector: org.apache.spark.ml.linalg.Vector = {
    org.apache.spark.ml.linalg.Vectors.dense(features)
  }
}

case class RDBinaryModelResult(
    classKey: ClassKey,
    model: LogisticRegressionModel,
    trainPredictions: RDD[(Long, Double)],
    valPredictions: RDD[(Long, Double)],
    testPredictions: RDD[(Long, Double)],
    metrics: RDBinaryMetrics,
    trainingTimeMs: Long,
    trainDF: DataFrame = null,
    valDF: DataFrame = null,
    testDF: DataFrame = null
)

case class RDBinaryMetrics(
    auc: Double,
    f1: Double,
    precision: Double,
    recall: Double,
    accuracy: Double
)

// Fusion Naive Bayes result
case class RDFusionResult(
    model: org.apache.spark.mllib.classification.NaiveBayesModel,
    trainMetrics: RDFusionMetrics,
    valMetrics: RDFusionMetrics,
    testMetrics: RDFusionMetrics,
    trainingTimeMs: Long
)

case class RDFusionMetrics(
    accuracy: Double,
    f1Macro: Double,
    f1Weighted: Double,
    precisionMacro: Double,
    recallMacro: Double
)

// Helper: convert between ML and MLlib vectors
object VectorConverter {
  def mlToMllib(v: org.apache.spark.ml.linalg.Vector): org.apache.spark.mllib.linalg.Vector = {
    v match {
      case sv: org.apache.spark.ml.linalg.SparseVector =>
        org.apache.spark.mllib.linalg.Vectors.sparse(sv.size, sv.indices, sv.values)
      case dv: org.apache.spark.ml.linalg.DenseVector =>
        org.apache.spark.mllib.linalg.Vectors.dense(dv.values)
    }
  }
  
  def mllibToMl(v: org.apache.spark.mllib.linalg.Vector): org.apache.spark.ml.linalg.Vector = {
    v match {
      case sv: org.apache.spark.mllib.linalg.SparseVector =>
        org.apache.spark.ml.linalg.Vectors.sparse(sv.size, sv.indices, sv.values)
      case dv: org.apache.spark.mllib.linalg.DenseVector =>
        org.apache.spark.ml.linalg.Vectors.dense(dv.values)
    }
  }
}