package features.selection
import org.apache.spark.rdd.RDD
import org.apache.spark.mllib.linalg.{Vector, Vectors, DenseVector, SparseVector}
import org.apache.spark.mllib.regression.LabeledPoint
import org.apache.spark.mllib.stat.Statistics
import org.apache.spark.mllib.stat.test.ChiSqTestResult
import org.apache.commons.math3.special.{Beta, Gamma}
import scala.collection.mutable.ArrayBuffer


sealed trait TargetVariable extends Serializable
object TargetVariable {
  // Variable objetivo ordinal
  case object Polarity extends TargetVariable
  // Variable objetivo categórica nominal
  case object DocumentType extends TargetVariable
}

case class LabelEncoder(labelToIndex: Map[String, Double], indexToLabel: Map[Double, String]) extends Serializable {
  //Etiqueta textual al valor numérico asignado
  def encode(label: String): Double = {
    if (label == null || label.trim.isEmpty) {
      throw new IllegalArgumentException("Etiqueta nula o vacía no permitida en LabelEncoder.")
    }
    labelToIndex.get(label) match {
      case Some(idx) => idx
      case None =>
        throw new IllegalArgumentException(
          s"Etiqueta desconocida '$label'. Categorías válidas esperadas: ${labelToIndex.keys.mkString(", ")}"
        )
    }
  }

  //Option[Double]
  def encodeOption(label: String): Option[Double] = {
    if (label == null || label.trim.isEmpty) None
    else labelToIndex.get(label)
  }

  //Verifica si la etiqueta es conocida y válida
  def isValid(label: String): Boolean = {
    label != null && label.trim.nonEmpty && labelToIndex.contains(label)
  }

  //Decodifica un índice numérico a su etiqueta textual original
  def decode(index: Double): String = indexToLabel.getOrElse(index, "Unknown")
}

object LabelEncoder {
  //Construye codificador determinista
  def fit(labelsRDD: RDD[String]): LabelEncoder = {
    val distinctLabels = labelsRDD.filter(s => s != null && s.trim.nonEmpty).distinct().collect().sorted
    val labelToIndex = distinctLabels.zipWithIndex.map { case (lbl, idx) => lbl -> idx.toDouble }.toMap
    val indexToLabel = labelToIndex.map { case (lbl, idx) => idx -> lbl }
    LabelEncoder(labelToIndex, indexToLabel)
  }

  //Codificador canónico predeterminado
  val RestMexTypeEncoder: LabelEncoder = {
    val mapping = Map("Hotel" -> 0.0, "Restaurant" -> 1.0, "Attractive" -> 2.0)
    LabelEncoder(mapping, mapping.map { case (k, v) => v -> k })
  }
}

//Métodos estadísticos de selección soportados
sealed trait SelectionMethod extends Serializable

object SelectionMethod {
  /**
   * Selección por correlación estadística (Pearson o Spearman) contra la variable objetivo.
   * Apropiada estrictamente para variables numéricas continuas/ordinales (p. ej. Polarity).
   *
   * @param correlationType "pearson" para dependencias lineales o "spearman" para relaciones monótonas.
   * @param numTopFeatures Número K de características con mayor correlación absoluta |r| a retener.
   * @param threshold Umbral mínimo de correlación absoluta (|r| >= threshold).
   */
  case class Correlation(
      correlationType: String = "pearson",
      numTopFeatures: Option[Int] = None,
      threshold: Option[Double] = None
  ) extends SelectionMethod

  /**
   * Selección mediante prueba ANOVA F de un factor (Analysis of Variance).
   * Método estadístico riguroso para relacionar características numéricas continuas con
   * variables objetivo nominales (p. ej. DocumentType: Hotel, Restaurant, Attractive).
   * Es estrictamente invariante ante cualquier permutación de los códigos numéricos de las clases.
   *
   * @param numTopFeatures Número K de características con mayor estadístico F a retener.
   * @param threshold Umbral mínimo de significancia (F >= threshold).
   */
  case class AnovaF(
      numTopFeatures: Option[Int] = None,
      threshold: Option[Double] = None
  ) extends SelectionMethod

  /**
   * Selección por prueba Chi-Cuadrada de independencia (con estadísticas y p-values reales).
   * Diseñada para variables de entrada discretas/binarias (presencia de términos 1/0 o conteos).
   *
   * @param selectorType Tipo de selección: "numTopFeatures", "percentile", "fpr".
   * @param numTopFeatures Número K de términos con mayor estadístico Chi-Cuadrada a seleccionar.
   * @param percentile Porcentaje de términos superiores (0.0 a 1.0).
   * @param fpr Tasa de falsos positivos máxima permitida (p-val <= fpr).
   */
  case class ChiSquare(
      selectorType: String = "numTopFeatures",
      numTopFeatures: Int = 50,
      percentile: Double = 0.1,
      fpr: Double = 0.05
  ) extends SelectionMethod

  /**
   * Selección por filtro de varianza (elimina características constantes o de variabilidad casi nula).
   *
   * @param minVariance Umbral mínimo de varianza muestral requerido.
   * @param numTopFeatures Opcionalmente selecciona los K con mayor varianza.
   */
  case class VarianceThreshold(
      minVariance: Double = 1e-5,
      numTopFeatures: Option[Int] = None
  ) extends SelectionMethod
}

case class FeatureSelectorConfig(
    method: SelectionMethod = SelectionMethod.Correlation(numTopFeatures = Some(10)),
    target: TargetVariable = TargetVariable.Polarity,
    featureNames: Option[Array[String]] = None,
    vocabulary: Option[Map[Int, String]] = None
)

case class FeatureScore(
    featureIndex: Int,
    featureName: String,
    score: Double,
    pValue: Option[Double] = None,
    selected: Boolean = false
) extends Serializable {

//valores p pueden ser extremadamente pequeños, por lo que se formatean en notación científica para legibilidad
  def formattedPValue: String = pValue match {
    case Some(p) =>
      if (p > 0.0) {
        if (p < 1e-4) f"$p%.4e"
        else f"$p%.6f"
      } else {
        "< 4.9407e-324 (underflow)"
      }
    case None => "N/A"
  }
}

private[selection] case class GroupSummary(count: Long, sum: Array[Double], sumSq: Array[Double]) extends Serializable {
  def merge(other: GroupSummary): GroupSummary = {
    val newSum = new Array[Double](sum.length)
    val newSumSq = new Array[Double](sumSq.length)
    var i = 0
    while (i < sum.length) {
      newSum(i) = sum(i) + other.sum(i)
      newSumSq(i) = sumSq(i) + other.sumSq(i)
      i += 1
    }
    GroupSummary(count + other.count, newSum, newSumSq)
  }
}

case class FeatureSelectionModel(
    selectedIndices: Array[Int],
    featureScores: Array[FeatureScore],
    inputDimension: Int,
    target: TargetVariable,
    methodName: String
) extends Serializable {

  val selectedSet: Set[Int] = selectedIndices.toSet
  val outputDimension: Int = selectedIndices.length

  //Transforma un Vector individual reduciendo a las dimensiones seleccionadas
  def transform(vector: Vector): Vector = {
    vector match {
      case dense: DenseVector =>
        val values = dense.values
        val selectedValues = selectedIndices.map(values)
        Vectors.dense(selectedValues)

      case sparse: SparseVector =>
        val oldIndices = sparse.indices
        val oldValues = sparse.values
        val newEntries = new ArrayBuffer[(Int, Double)]()
        var newIdx = 0
        var i = 0
        while (i < selectedIndices.length) {
          val targetOldIdx = selectedIndices(i)
          val pos = java.util.Arrays.binarySearch(oldIndices, targetOldIdx)
          if (pos >= 0) {
            newEntries += ((newIdx, oldValues(pos)))
          }
          newIdx += 1
          i += 1
        }
        Vectors.sparse(outputDimension, newEntries)
    }
  }

  //Transforma un LabeledPoint preservando la etiqueta
  def transform(lp: LabeledPoint): LabeledPoint = {
    LabeledPoint(lp.label, transform(lp.features))
  }

  //Transforma un RDD[LabeledPoint]
  def transform(data: RDD[LabeledPoint]): RDD[LabeledPoint] = {
    data.map(lp => transform(lp))
  }

  def transformWithId(data: RDD[(Long, Vector)]): RDD[(Long, Vector)] = {
    data.map { case (id, vec) => (id, transform(vec)) }
  }

  def selectedFeatureNames: Array[String] = {
    featureScores.filter(_.selected).map(_.featureName)
  }

  //Resumen textual legible de la selección
  def summary: String = {
    val sb = new StringBuilder()
    sb.append(s"Resumen de Selección de Características (${methodName})\n")
    sb.append(s"Variable Objetivo: ${target}\n")
    sb.append(s"Dimensión de Entrada: ${inputDimension} -> Dimensión Reducida: ${outputDimension}\n")
    sb.append(s"Características Seleccionadas (${selectedIndices.length}):\n")
    val selectedScores = featureScores.filter(_.selected).sortBy(-_.score)
    selectedScores.foreach { fs =>
      val pStr = fs.pValue match {
        case Some(p) if p > 0.0 => f" (p-val: $p%.4e)"
        case Some(_) => " (p-val: < 4.9407e-324 [underflow])"
        case None => ""
      }
      sb.append(f"  [Idx ${fs.featureIndex}%4d] ${fs.featureName}%-32s Puntaje: ${fs.score}%12.4f${pStr}\n")
    }
    sb.toString()
  }
}

//Estadísticas con soporte para cálculo numéricamente estable de p-values
object StatisticalFeatureSelector {

  // ímite inferior
  val DoubleMinPositiveValue: Double = java.lang.Double.MIN_VALUE // 4.9406564584124654e-324
  //Límite inferior normalizado 
  val DoubleMinNormal: Double = java.lang.Double.MIN_NORMAL // 2.2250738585072014e-308

  def computeAnovaFPValue(fScore: Double, dfB: Double, dfW: Double): Double = {
    if (fScore <= 0.0 || dfB <= 0.0 || dfW <= 0.0) 1.0
    else {
      try {
        val w = dfW / (dfB * fScore + dfW)
        val p = Beta.regularizedBeta(w, dfW / 2.0, dfB / 2.0)
        if (p.isNaN || p < 0.0) 0.0
        else if (p > 1.0) 1.0
        else p
      } catch {
        case _: Exception => 0.0
      }
    }
  }

  def computeChiSqPValue(statistic: Double, degreesOfFreedom: Double): Double = {
    if (statistic <= 0.0 || degreesOfFreedom <= 0.0) 1.0
    else if (degreesOfFreedom == 2.0) {
      val p = math.exp(-statistic / 2.0)
      if (p.isNaN || p < 0.0) 0.0 else p
    } else {
      try {
        val q = Gamma.regularizedGammaQ(degreesOfFreedom / 2.0, statistic / 2.0)
        if (q.isNaN || q < 0.0) 0.0
        else if (q > 1.0) 1.0
        else q
      } catch {
        case _: Exception => 0.0
      }
    }
  }
}

class StatisticalFeatureSelector(val config: FeatureSelectorConfig) extends Serializable {

  // Resuelve el nombre descriptivo de una característica dado su índice
  private def resolveFeatureName(index: Int): String = {
    config.featureNames match {
      case Some(names) if index >= 0 && index < names.length => names(index)
      case _ =>
        config.vocabulary match {
          case Some(vocab) if vocab.contains(index) => vocab(index)
          case _ => s"feature_$index"
        }
    }
  }

  def fit(trainRDD: RDD[LabeledPoint]): FeatureSelectionModel = {
    require(!trainRDD.isEmpty(), "El RDD de entrenamiento no puede estar vacío para ajustar el selector.")

    val sampleVector = trainRDD.first().features
    val numFeatures = sampleVector.size

    config.method match {
      case corrCfg: SelectionMethod.Correlation =>
        fitCorrelation(trainRDD, numFeatures, corrCfg)

      case anovaCfg: SelectionMethod.AnovaF =>
        fitAnovaF(trainRDD, numFeatures, anovaCfg)

      case chiSqCfg: SelectionMethod.ChiSquare =>
        fitChiSquare(trainRDD, numFeatures, chiSqCfg)

      case varCfg: SelectionMethod.VarianceThreshold =>
        fitVarianceThreshold(trainRDD, numFeatures, varCfg)
    }
  }

  private def fitCorrelation(
      trainRDD: RDD[LabeledPoint],
      numFeatures: Int,
      cfg: SelectionMethod.Correlation
  ): FeatureSelectionModel = {
    val corrType = cfg.correlationType.toLowerCase
    val cachedRDD = trainRDD.cache()
    val labelsRDD = cachedRDD.map(_.label)

    //Evalúa cada dimensión de forma distribuida
    val scoresWithIndex = (0 until numFeatures).map { j =>
      val featureColRDD = cachedRDD.map(_.features(j))

      //Comprueba si la columna es constante
      val featureStats = Statistics.colStats(featureColRDD.map(v => Vectors.dense(v)))
      val featureVariance = featureStats.variance(0)

      val corr = if (featureVariance <= 1e-12) {
        0.0
      } else {
        val r = Statistics.corr(featureColRDD, labelsRDD, corrType)
        if (r.isNaN || r.isInfinity) 0.0 else r
      }

      val featName = resolveFeatureName(j)
      (j, featName, corr, math.abs(corr))
    }

    //Criterio de selección: top K o umbral
    val selectedIndices: Array[Int] = (cfg.numTopFeatures, cfg.threshold) match {
      case (Some(k), Some(thresh)) =>
        scoresWithIndex
          .filter(_._4 >= thresh)
          .sortBy(-_._4)
          .take(k)
          .map(_._1)
          .sorted
          .toArray

      case (Some(k), None) =>
        scoresWithIndex
          .sortBy(-_._4)
          .take(k)
          .map(_._1)
          .sorted
          .toArray

      case (None, Some(thresh)) =>
        scoresWithIndex
          .filter(_._4 >= thresh)
          .map(_._1)
          .sorted
          .toArray

      case (None, None) =>
        scoresWithIndex.map(_._1).sorted.toArray
    }

    val selectedSet = selectedIndices.toSet
    val featureScores = scoresWithIndex.map { case (idx, name, rawCorr, absCorr) =>
      FeatureScore(
        featureIndex = idx,
        featureName = name,
        score = absCorr,
        pValue = None, // Correlación descriptiva pura sin pseudo-inferencias
        selected = selectedSet.contains(idx)
      )
    }.toArray

    FeatureSelectionModel(
      selectedIndices = selectedIndices,
      featureScores = featureScores,
      inputDimension = numFeatures,
      target = config.target,
      methodName = s"Correlation (${corrType.capitalize})"
    )
  }

  private def fitAnovaF(
      trainRDD: RDD[LabeledPoint],
      numFeatures: Int,
      cfg: SelectionMethod.AnovaF
  ): FeatureSelectionModel = {
    val groupSummaries = trainRDD.mapPartitions { iter =>
      val localMap = scala.collection.mutable.Map[Double, GroupSummary]()
      while (iter.hasNext) {
        val lp = iter.next()
        val c = lp.label
        val feats = lp.features
        val d = feats.size
        localMap.get(c) match {
          case Some(gs) =>
            var j = 0
            while (j < d) {
              val v = feats(j)
              gs.sum(j) += v
              gs.sumSq(j) += v * v
              j += 1
            }
            localMap(c) = GroupSummary(gs.count + 1L, gs.sum, gs.sumSq)
          case None =>
            val s = new Array[Double](d)
            val sq = new Array[Double](d)
            var j = 0
            while (j < d) {
              val v = feats(j)
              s(j) = v
              sq(j) = v * v
              j += 1
            }
            localMap(c) = GroupSummary(1L, s, sq)
        }
      }
      localMap.iterator
    }.reduceByKey((a, b) => a.merge(b)).collectAsMap().toMap

    val K = groupSummaries.size
    val N = groupSummaries.values.map(_.count).sum
    val dfB = K - 1
    val dfW = N - K

    val scoresWithIndex = (0 until numFeatures).map { j =>
      val featName = resolveFeatureName(j)

      if (K < 2 || dfW <= 0) {
        (j, featName, 0.0, Some(1.0))
      } else {
        var grandSum = 0.0
        var ssBetween = 0.0
        var ssWithin = 0.0

        groupSummaries.values.foreach { gs =>
          val count = gs.count.toDouble
          val s = gs.sum(j)
          val sq = gs.sumSq(j)
          grandSum += s
          ssBetween += (s * s) / count
          val withinGroupSS = sq - ((s * s) / count)
          if (withinGroupSS > 0.0) ssWithin += withinGroupSS
        }

        val correction = (grandSum * grandSum) / N.toDouble
        ssBetween = math.max(0.0, ssBetween - correction)
        ssWithin = math.max(0.0, ssWithin)

        val msBetween = ssBetween / dfB.toDouble
        val msWithin = ssWithin / dfW.toDouble

        val fScore = if (msWithin <= 1e-12) {
          0.0
        } else {
          val f = msBetween / msWithin
          if (f.isNaN || f.isInfinity || f < 0.0) 0.0 else f
        }

        val pVal = if (fScore <= 0.0) {
          Some(1.0)
        } else {
          val p = StatisticalFeatureSelector.computeAnovaFPValue(fScore, dfB.toDouble, dfW.toDouble)
          Some(p)
        }

        (j, featName, fScore, pVal)
      }
    }

    // Criterio de selección: top K o umbral
    val selectedIndices: Array[Int] = (cfg.numTopFeatures, cfg.threshold) match {
      case (Some(k), Some(thresh)) =>
        scoresWithIndex
          .filter(_._3 >= thresh)
          .sortBy(-_._3)
          .take(k)
          .map(_._1)
          .sorted
          .toArray

      case (Some(k), None) =>
        scoresWithIndex
          .sortBy(-_._3)
          .take(k)
          .map(_._1)
          .sorted
          .toArray

      case (None, Some(thresh)) =>
        scoresWithIndex
          .filter(_._3 >= thresh)
          .map(_._1)
          .sorted
          .toArray

      case (None, None) =>
        scoresWithIndex.map(_._1).sorted.toArray
    }

    val selectedSet = selectedIndices.toSet
    val featureScores = scoresWithIndex.map { case (idx, name, fStat, pVal) =>
      FeatureScore(
        featureIndex = idx,
        featureName = name,
        score = fStat,
        pValue = pVal,
        selected = selectedSet.contains(idx)
      )
    }.toArray

    FeatureSelectionModel(
      selectedIndices = selectedIndices,
      featureScores = featureScores,
      inputDimension = numFeatures,
      target = config.target,
      methodName = "ANOVA F-test"
    )
  }

  private def fitChiSquare(
      trainRDD: RDD[LabeledPoint],
      numFeatures: Int,
      cfg: SelectionMethod.ChiSquare
  ): FeatureSelectionModel = {
    //Chi-Cuadrada
    val testResults: Array[ChiSqTestResult] = Statistics.chiSqTest(trainRDD)

    val scoresWithIndex = (0 until numFeatures).map { j =>
      val name = resolveFeatureName(j)
      val res = testResults(j)
      val stat = if (res.statistic.isNaN || res.statistic.isInfinity || res.statistic < 0.0) 0.0 else res.statistic

      // El valor p se obtiene exclusivamente del método numéricamente estable de cola superior
      val stableP = StatisticalFeatureSelector.computeChiSqPValue(stat, res.degreesOfFreedom.toDouble)
      val pVal = if (stableP.isNaN || stableP < 0.0) 0.0 else if (stableP > 1.0) 1.0 else stableP
      (j, name, stat, pVal)
    }

    val selectedIndices: Array[Int] = cfg.selectorType match {
      case "numTopFeatures" =>
        val k = math.min(cfg.numTopFeatures, numFeatures)
        scoresWithIndex
          .sortWith { (a, b) =>
            if (math.abs(a._3 - b._3) > 1e-9) a._3 > b._3
            else a._4 < b._4
          }
          .take(k)
          .map(_._1)
          .sorted
          .toArray

      case "percentile" =>
        val k = math.max(1, math.ceil(numFeatures * cfg.percentile).toInt)
        scoresWithIndex
          .sortBy(-_._3)
          .take(k)
          .map(_._1)
          .sorted
          .toArray

      case "fpr" =>
        scoresWithIndex
          .filter(_._4 <= cfg.fpr)
          .map(_._1)
          .sorted
          .toArray

      case other =>
        val k = math.min(cfg.numTopFeatures, numFeatures)
        scoresWithIndex.sortBy(-_._3).take(k).map(_._1).sorted.toArray
    }

    val selectedSet = selectedIndices.toSet
    val featureScores = scoresWithIndex.map { case (j, name, stat, pVal) =>
      FeatureScore(
        featureIndex = j,
        featureName = name,
        score = stat,
        pValue = Some(pVal),
        selected = selectedSet.contains(j)
      )
    }.toArray

    FeatureSelectionModel(
      selectedIndices = selectedIndices,
      featureScores = featureScores,
      inputDimension = numFeatures,
      target = config.target,
      methodName = s"Chi-Square (${cfg.selectorType})"
    )
  }

  private def fitVarianceThreshold(
      trainRDD: RDD[LabeledPoint],
      numFeatures: Int,
      cfg: SelectionMethod.VarianceThreshold
  ): FeatureSelectionModel = {
    val stats = Statistics.colStats(trainRDD.map(_.features))
    val variances = stats.variance.toArray

    val scoresWithIndex = (0 until numFeatures).map { j =>
      val name = resolveFeatureName(j)
      val v = if (variances(j).isNaN || variances(j).isInfinity) 0.0 else variances(j)
      (j, name, v)
    }

    val selectedIndices: Array[Int] = cfg.numTopFeatures match {
      case Some(k) =>
        scoresWithIndex
          .filter(_._3 >= cfg.minVariance)
          .sortBy(-_._3)
          .take(k)
          .map(_._1)
          .sorted
          .toArray

      case None =>
        scoresWithIndex
          .filter(_._3 >= cfg.minVariance)
          .map(_._1)
          .sorted
          .toArray
    }

    val selectedSet = selectedIndices.toSet
    val featureScores = scoresWithIndex.map { case (idx, name, v) =>
      FeatureScore(
        featureIndex = idx,
        featureName = name,
        score = v,
        pValue = None,
        selected = selectedSet.contains(idx)
      )
    }.toArray

    FeatureSelectionModel(
      selectedIndices = selectedIndices,
      featureScores = featureScores,
      inputDimension = numFeatures,
      target = config.target,
      methodName = "Variance Threshold"
    )
  }
}
