package ensemble
import org.apache.spark.sql.SparkSession
import java.io.File
import scala.io.Source
import scala.util.Random

object PairedBootstrapRunner {
  case class PairedItem(id: Long, label: Int, mlpPred: Int, ensPred: Int)
  def computeMacroF1(counts: Array[Array[Long]], numClasses: Int): Double = {
    var sumF1 = 0.0
    var c = 0
    while (c < numClasses) {
      val tp = counts(c)(c)
      var predTotal = 0L
      var trueTotal = 0L
      var l = 0
      while (l < numClasses) {
        predTotal += counts(l)(c) // sum over true labels where prediction is c
        trueTotal += counts(c)(l) // sum over predictions where true label is c
        l += 1
      }
      val prec = if (predTotal > 0) tp.toDouble / predTotal.toDouble else 0.0
      val rec = if (trueTotal > 0) tp.toDouble / trueTotal.toDouble else 0.0
      val f1 = if (prec + rec > 0.0) 2.0 * prec * rec / (prec + rec) else 0.0
      sumF1 += f1
      c += 1
    }
    sumF1 / numClasses.toDouble
  }

  def loadPairs(target: String, numClasses: Int): Array[PairedItem] = {
    val mlpFile = new File(s"info_data/training_results/predictions/${target}_MLP_test_predictions.csv")
    val ensFile = new File(s"info_data/ensemble_results/${target}_ensemble_test_predictions.csv")

    require(mlpFile.exists(), s"Archivo MLP test no existe: ${mlpFile.getPath}")
    require(ensFile.exists(), s"Archivo Ensemble test no existe: ${ensFile.getPath}")

    val mlpLines = Source.fromFile(mlpFile, "UTF-8").getLines().drop(1).toArray
    val ensLines = Source.fromFile(ensFile, "UTF-8").getLines().drop(1).toArray

    require(mlpLines.length == 20775, s"Conteo MLP test erróneo: ${mlpLines.length} != 20775")
    require(ensLines.length == 20775, s"Conteo Ensemble test erróneo: ${ensLines.length} != 20775")

    val mlpMap = mlpLines.map { line =>
      val parts = line.split(",", 4)
      val id = parts(0).toLong
      val label = parts(1).toDouble.toInt
      val values = parts(3).split(";").map(_.toDouble)
      var bestIdx = 0
      var maxVal = values(0)
      var i = 1
      while (i < values.length) {
        if (values(i) > maxVal) {
          maxVal = values(i)
          bestIdx = i
        }
        i += 1
      }
      id -> (label, bestIdx)
    }.toMap

    val ensMap = ensLines.map { line =>
      val parts = line.split(",", 3)
      val id = parts(0).toLong
      val label = parts(1).toDouble.toInt
      val pred = parts(2).toDouble.toInt
      id -> (label, pred)
    }.toMap

    val pairs = mlpMap.keys.toArray.sorted.map { id =>
      val (mlpLabel, mlpPred) = mlpMap(id)
      val (ensLabel, ensPred) = ensMap(id)
      require(mlpLabel == ensLabel, s"Etiquetas discordantes para id $id: $mlpLabel vs $ensLabel")
      PairedItem(id, mlpLabel, mlpPred, ensPred)
    }

    require(pairs.length == 20775, s"Total de pares erróneo: ${pairs.length} != 20775")
    pairs
  }

  def runPairedBootstrap(
      target: String,
      numClasses: Int,
      bReplicas: Int = 1000,
      seed: Long = 42L
  ): Unit = {
    println("\n" + "=" * 90)
    println(s"COMPARACIÓN BOOTSTRAP PAREADA: $target (Ensemble vs Baseline MLP)")
    println("=" * 90)

    val pairs = loadPairs(target, numClasses)
    val n = pairs.length

    //Métricas observadas en test original
    val origMlpMatrix = Array.ofDim[Long](numClasses, numClasses)
    val origEnsMatrix = Array.ofDim[Long](numClasses, numClasses)
    for (p <- pairs) {
      origMlpMatrix(p.label)(p.mlpPred) += 1L
      origEnsMatrix(p.label)(p.ensPred) += 1L
    }

    val origMlpF1 = computeMacroF1(origMlpMatrix, numClasses)
    val origEnsF1 = computeMacroF1(origEnsMatrix, numClasses)
    val origDelta = origEnsF1 - origMlpF1

    println(f"Métricas Observadas en Test ($n%,d ejemplos):")
    println(f"- Baseline MLP F1 Macro:     $origMlpF1%.6f")
    println(f"- Pipeline Ensamble F1 Macro: $origEnsF1%.6f")
    println(f"- Diferencia Observada (Δ):  $origDelta%+.6f")

    //Generación de réplicas bootstrap pareadas
    val diffs = new Array[Double](bReplicas)
    val rng = new Random(seed)

    for (b <- 0 until bReplicas) {
      val mlpMat = Array.ofDim[Long](numClasses, numClasses)
      val ensMat = Array.ofDim[Long](numClasses, numClasses)

      var i = 0
      while (i < n) {
        val idx = rng.nextInt(n)
        val item = pairs(idx)
        mlpMat(item.label)(item.mlpPred) += 1L
        ensMat(item.label)(item.ensPred) += 1L
        i += 1
      }

      val f1Mlp_b = computeMacroF1(mlpMat, numClasses)
      val f1Ens_b = computeMacroF1(ensMat, numClasses)
      diffs(b) = f1Ens_b - f1Mlp_b
    }

    scala.util.Sorting.quickSort(diffs)

    val meanDiff = diffs.sum / bReplicas.toDouble
    val stdDiff = math.sqrt(diffs.map(d => math.pow(d - meanDiff, 2)).sum / (bReplicas - 1).toDouble)

    //Intervalo de confianza empírico al 95% (percentiles 2.5% y 97.5%)
    val lowIdx = (bReplicas * 0.025).toInt
    val highIdx = (bReplicas * 0.975).toInt
    val ciLower = diffs(lowIdx)
    val ciUpper = diffs(highIdx)

    //Conteo observado de réplicas no favorables
    val nonPositiveCount = diffs.count(_ <= 0.0)
    val pValueMonteCarlo = (nonPositiveCount + 1).toDouble / (bReplicas + 1).toDouble

    println(f"\nResultados del Bootstrap Pareado ($bReplicas%,d réplicas, semilla fija $seed):")
    println(f"- Media de la Diferencia (Δ): $meanDiff%+.6f (Error estándar: $stdDiff%.6f)")
    println(f"- Intervalo de Confianza 95%%:  [$ciLower%+.6f, $ciUpper%+.6f]")
    println(s"- Réplicas observadas con Δ <= 0: $nonPositiveCount / $bReplicas")
    println(f"- Cota superior valor p Monte Carlo ((b+1)/(B+1)): p < $pValueMonteCarlo%.4f")

    val isSignificant = ciLower > 0.0
    if (isSignificant) {
      println(s"-> CONCLUSIÓN ESTADÍSTICA: La mejora del ensamble sobre MLP es ESTADÍSTICAMENTE SIGNIFICATIVA al 95% de confianza (el IC empírico excluye estrictamente el 0).")
    } else {
      println(s"-> CONCLUSIÓN ESTADÍSTICA: La diferencia no alcanza significancia estadística estricta al 95% (el IC incluye el 0).")
    }
  }

  def main(args: Array[String]): Unit = {
    println("AUDITORÍA BOOTSTRAP PAREADA")
    runPairedBootstrap("Polarity", numClasses = 5, bReplicas = 1000, seed = 42L)
    runPairedBootstrap("Type", numClasses = 3, bReplicas = 1000, seed = 42L)
    println("AUDITORÍA BOOTSTRAP")
  }
}
