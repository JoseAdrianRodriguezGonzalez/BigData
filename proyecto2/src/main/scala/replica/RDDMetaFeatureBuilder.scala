package replica

import org.apache.spark.mllib.linalg.{Vector => MLLibVector, Vectors => MLLibVectors}
import org.apache.spark.rdd.RDD
import org.apache.spark.SparkContext

/**
 * RDD-based Meta-Feature Builder.
 * 
 * Takes predictions from 8 binary models and builds 8-dimensional meta-features
 * for each document. Pure RDD implementation - NO DataFrames.
 * 
 * For each document, we concatenate the 8 probabilities from the binary models
 * into an 8-dimensional feature vector.
 */
object RDDMetaFeatureBuilder {

  /**
   * Build meta-features from binary model predictions.
   * 
   * @param binaryResults Map of ClassKey -> binary model results (with predictions)
   * @param task Target task: Polarity (5 classes) or Type (3 classes)
   * @param sc SparkContext
   * @return RDD of (documentId, 8-dim feature vector, label)
   */
  def build(
      binaryResults: Map[ClassKey, RDBinaryModelResult],
      task: TargetTask,
      sc: SparkContext
  ): RDD[RDMMetaFeatures] = {
    
    // Get relevant keys for this task (polarity: 5 keys, type: 3 keys)
    val relevantKeys = task match {
      case PolarityTask =>
        binaryResults.keys.filter(_.namespace == "polarity").toSeq.sortBy(_.toString)
      case TypeTask =>
        binaryResults.keys.filter(_.namespace == "type").toSeq.sortBy(_.toString)
    }
    
    println(s"MetaFeatureBuilder: Using ${relevantKeys.size} binary models for $task")
    
    // Get all unique document IDs from first model's predictions
    val firstKey = relevantKeys.head
    val allDocIds = binaryResults(firstKey).trainPredictions
      .union(binaryResults(firstKey).valPredictions)
      .union(binaryResults(firstKey).testPredictions)
      .map(_._1)
      .distinct()
      .cache()
    
    println(s"Total documents: ${allDocIds.count()}")
    
    // Build probability maps for each binary model (collect to driver for small lookup)
    // This is OK since we have limited documents per partition
    val probMaps = relevantKeys.map { key =>
      val result = binaryResults(key)
      val allPreds = result.trainPredictions
        .union(result.valPredictions)
        .union(result.testPredictions)
        .collectAsMap()
      (key, allPreds)
    }.toMap
    
    // For each document, build the 8-dim feature vector and get true label
    val metaFeatures = allDocIds.mapPartitions { iter =>
      iter.map { docId =>
        // Build 8-dim feature vector from binary model probabilities
        val features = relevantKeys.map { key =>
          probMaps(key).getOrElse(docId, 0.0)
        }.toArray
        
        // Get true label for this task
        val trueLabel = task match {
          case PolarityTask =>
            val polarityKeys = relevantKeys.filter(_.namespace == "polarity")
            polarityKeys.indexWhere { key =>
              val probMap = probMaps(key)
              probMap.getOrElse(docId, 0.0) > 0.5
            }.toDouble
          case TypeTask =>
            val typeKeys = relevantKeys.filter(_.namespace == "type")
            typeKeys.indexWhere { key =>
              val probMap = probMaps(key)
              probMap.getOrElse(docId, 0.0) > 0.5
            }.toDouble
        }
        
        RDMMetaFeatures(
          documentId = docId,
          features = org.apache.spark.mllib.linalg.Vectors.dense(features),
          label = trueLabel
        )
      }
    }
    
    metaFeatures
  }
  
  /**
   * Split meta-features into train/val/test
   */
  def split(
      metaFeatures: RDD[RDMMetaFeatures],
      trainRatio: Double = 0.7,
      valRatio: Double = 0.2,
      testRatio: Double = 0.1,
      seed: Long = 42
  ): (RDD[RDMMetaFeatures], RDD[RDMMetaFeatures], RDD[RDMMetaFeatures]) = {
    
    val splits = metaFeatures.randomSplit(Array(trainRatio, valRatio, testRatio), seed)
    (splits(0).cache(), splits(1).cache(), splits(2).cache())
  }

  /**
   * Target task for meta-feature building
   */
  sealed trait TargetTask
  case object PolarityTask extends TargetTask
  case object TypeTask extends TargetTask
}