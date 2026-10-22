package training
import org.apache.spark.rdd.RDD
import org.apache.spark.mllib.linalg.{Vector, Vectors, DenseVector, SparseVector}
import DataDocuments.Document
import features.selection.{TargetVariable, LabelEncoder}
sealed trait FeatureFamily extends Serializable
object FeatureFamily {
  case object Numerical extends FeatureFamily
  case object Sentiment extends FeatureFamily
  case object Unigrams extends FeatureFamily
  case object Bigrams extends FeatureFamily

  val All: Set[FeatureFamily] = Set(Numerical, Sentiment, Unigrams, Bigrams)
  val NonNegative: Set[FeatureFamily] = Set(Numerical, Unigrams, Bigrams)
  val DefaultOrder: Seq[FeatureFamily] = Seq(Numerical, Sentiment, Unigrams, Bigrams)
}

case class PartitionFeatureData(
    train: RDD[(Long, Vector)],
    validation: RDD[(Long, Vector)],
    test: RDD[(Long, Vector)],
    dimension: Int
)

case class AssembledDataset(
    train: RDD[(Long, Double, Vector)],
    validation: RDD[(Long, Double, Vector)],
    test: RDD[(Long, Double, Vector)],
    classWeights: Map[Double, Double],
    dimension: Int,
    target: TargetVariable,
    families: Set[FeatureFamily]
)

class DatasetAssembler(
    val familiesData: Map[FeatureFamily, PartitionFeatureData],
    val trainDocs: RDD[Document],
    val valDocs: RDD[Document],
    val testDocs: RDD[Document]
) extends Serializable {

  def resolveLabel(doc: Document, target: TargetVariable): Double = {
    target match {
      case TargetVariable.Polarity => (doc.polarity.toInt - 1).toDouble
      case TargetVariable.DocumentType => LabelEncoder.RestMexTypeEncoder.encode(doc.documentType)
    }
  }

  def concatenateVectors(vectors: Seq[Vector]): Vector = {
    if (vectors.length == 1) {
      vectors.head
    } else {
      val totalSize = vectors.map(_.size).sum
      val allDense = vectors.forall(_.isInstanceOf[DenseVector])
      if (allDense) {
        val res = new Array[Double](totalSize)
        var offset = 0
        vectors.foreach { v =>
          val arr = v.toArray
          System.arraycopy(arr, 0, res, offset, arr.length)
          offset += arr.length
        }
        Vectors.dense(res)
      } else {
        val indices = new scala.collection.mutable.ArrayBuffer[Int]()
        val values = new scala.collection.mutable.ArrayBuffer[Double]()
        var offset = 0
        vectors.foreach { v =>
          v match {
            case sv: SparseVector =>
              var i = 0
              while (i < sv.indices.length) {
                val valAt = sv.values(i)
                if (valAt != 0.0) {
                  indices += (offset + sv.indices(i))
                  values += valAt
                }
                i += 1
              }
            case dv: DenseVector =>
              var i = 0
              while (i < dv.values.length) {
                val valAt = dv.values(i)
                if (valAt != 0.0) {
                  indices += (offset + i)
                  values += valAt
                }
                i += 1
              }
          }
          offset += v.size
        }
        Vectors.sparse(totalSize, indices.toArray, values.toArray)
      }
    }
  }

  def getFamily(family: FeatureFamily, target: TargetVariable): AssembledDataset = {
    assemble(target, Set(family))
  }

  def assembleNonNegative(target: TargetVariable): AssembledDataset = {
    assemble(target, FeatureFamily.NonNegative)
  }

  def assemble(
      target: TargetVariable,
      selectedFamilies: Set[FeatureFamily] = FeatureFamily.All
  ): AssembledDataset = {
    require(selectedFamilies.nonEmpty, "Debe seleccionarse al menos una familia de características.")

    val orderedFamilies = FeatureFamily.DefaultOrder.filter(selectedFamilies.contains)
    val totalDimension = orderedFamilies.map(familiesData(_).dimension).sum

    //Extracción de etiquetas por ID
    val trainLabels = trainDocs.map(d => d.id -> resolveLabel(d, target)).cache()
    val valLabels = valDocs.map(d => d.id -> resolveLabel(d, target)).cache()
    val testLabels = testDocs.map(d => d.id -> resolveLabel(d, target)).cache()

    //Cálculo de pesos de clase estrictamente en train
    val trainClassCounts = trainLabels.map(_._2 -> 1L).reduceByKey(_ + _).collect().toMap
    val totalTrain = trainClassCounts.values.sum.toDouble
    val numClasses = trainClassCounts.size.toDouble
    val classWeights = trainClassCounts.map { case (cls, cnt) =>
      cls -> (totalTrain / (numClasses * cnt.toDouble))
    }

    //Helper para unir familias ordenadas por ID
    def assemblePartition(
        labels: RDD[(Long, Double)],
        getFamilyRdd: FeatureFamily => RDD[(Long, Vector)]
    ): RDD[(Long, Double, Vector)] = {
      if (orderedFamilies.length == 1) {
        val f = orderedFamilies.head
        labels.join(getFamilyRdd(f)).map { case (id, (label, vec)) =>
          (id, label, vec)
        }
      } else {
        var joined: RDD[(Long, (Double, List[Vector]))] = labels.map { case (id, label) =>
          (id, (label, Nil))
        }
        for (f <- orderedFamilies) {
          val fRdd = getFamilyRdd(f)
          joined = joined.join(fRdd).map { case (id, ((label, list), vec)) =>
            (id, (label, list :+ vec))
          }
        }
        joined.map { case (id, (label, list)) =>
          (id, label, concatenateVectors(list))
        }
      }
    }

    val trainAssembled = assemblePartition(trainLabels, f => familiesData(f).train).cache()
    val valAssembled = assemblePartition(valLabels, f => familiesData(f).validation).cache()
    val testAssembled = assemblePartition(testLabels, f => familiesData(f).test).cache()

    AssembledDataset(
      train = trainAssembled,
      validation = valAssembled,
      test = testAssembled,
      classWeights = classWeights,
      dimension = totalDimension,
      target = target,
      families = selectedFamilies
    )
  }
}
