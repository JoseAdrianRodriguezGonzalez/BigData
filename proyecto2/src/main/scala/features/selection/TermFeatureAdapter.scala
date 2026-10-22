package features.selection
import org.apache.spark.rdd.RDD
import org.apache.spark.mllib.linalg.{Vector, Vectors}
import org.apache.spark.mllib.regression.LabeledPoint
import DataDocuments.{BowDocument, VocabularyData}

object TermFeatureAdapter {

  /**
   * Convierte un BowDocument (id, counts: Map[Int, Int]) en un Vector disperso de frecuencias de Spark MLlib.
   *
   * @param doc Documento BoW con conteos de frecuencias de términos.
   * @param vocabSize Tamaño total del vocabulario.
   */
  def bowToSparseVector(doc: BowDocument, vocabSize: Int): Vector = {
    val sortedEntries = doc.counts.toSeq.sortBy(_._1)
    val indices = sortedEntries.map(_._1).toArray
    val values = sortedEntries.map(_._2.toDouble).toArray
    Vectors.sparse(vocabSize, indices, values)
  }

  /**
   * Convierte un BowDocument en un Vector disperso binario (1.0 si el término está presente, 0.0 si está ausente).
   * Modela estrictamente tablas de contingencia 2x2 para la prueba Chi-Cuadrada de independencia.
   *
   * @param doc Documento BoW.
   * @param vocabSize Tamaño total del vocabulario.
   */
  def bowToBinarySparseVector(doc: BowDocument, vocabSize: Int): Vector = {
    val sortedIndices = doc.counts.keys.toSeq.sorted.toArray
    val values = Array.fill(sortedIndices.length)(1.0)
    Vectors.sparse(vocabSize, sortedIndices, values)
  }

  /**
   * Une BowDocuments con sus etiquetas correspondientes en RDD para producir RDD[LabeledPoint] con frecuencias.
   */
  def toLabeledPointsBow(
      rddBow: RDD[BowDocument],
      rddLabels: RDD[(Long, (Double, String))],
      vocabSize: Int,
      target: TargetVariable = TargetVariable.DocumentType,
      encoder: LabelEncoder = LabelEncoder.RestMexTypeEncoder
  ): RDD[LabeledPoint] = {
    rddBow.keyBy(_.id).join(rddLabels).flatMap { case (_, (bowDoc, (polarity, docType))) =>
      if (NumericalFeatureAdapter.isValidLabel(polarity, docType, target, encoder)) {
        val label = NumericalFeatureAdapter.resolveLabel(polarity, docType, target, encoder)
        val features = bowToSparseVector(bowDoc, vocabSize)
        Some(LabeledPoint(label, features))
      } else None
    }
  }

  /**
   * Une BowDocuments con etiquetas produciendo RDD[LabeledPoint] con representación BINARIA de términos.
   * Ideal para pruebas Chi-Cuadradas rigurosas sin sesgos por repetición de palabras.
   */
  def toBinaryLabeledPointsBow(
      rddBow: RDD[BowDocument],
      rddLabels: RDD[(Long, (Double, String))],
      vocabSize: Int,
      target: TargetVariable = TargetVariable.DocumentType,
      encoder: LabelEncoder = LabelEncoder.RestMexTypeEncoder
  ): RDD[LabeledPoint] = {
    rddBow.keyBy(_.id).join(rddLabels).flatMap { case (_, (bowDoc, (polarity, docType))) =>
      if (NumericalFeatureAdapter.isValidLabel(polarity, docType, target, encoder)) {
        val label = NumericalFeatureAdapter.resolveLabel(polarity, docType, target, encoder)
        val features = bowToBinarySparseVector(bowDoc, vocabSize)
        Some(LabeledPoint(label, features))
      } else None
    }
  }

  /**
   * Convierte tuplas distribuidas (id, vectorDisperso, polaridad, tipo) en RDD[LabeledPoint].
   */
  def fromSparseTuples(
      rddData: RDD[(Long, Vector, Double, String)],
      target: TargetVariable = TargetVariable.DocumentType,
      encoder: LabelEncoder = LabelEncoder.RestMexTypeEncoder
  ): RDD[LabeledPoint] = {
    rddData.flatMap { case (_, vector, polarity, docType) =>
      if (NumericalFeatureAdapter.isValidLabel(polarity, docType, target, encoder)) {
        val label = NumericalFeatureAdapter.resolveLabel(polarity, docType, target, encoder)
        Some(LabeledPoint(label, vector))
      } else None
    }
  }
}
