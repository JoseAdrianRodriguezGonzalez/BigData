package ensemble
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.rdd.RDD
import org.apache.spark.ml.linalg.{Vector, Vectors}
import org.apache.spark.ml.feature.{StandardScaler, StandardScalerModel}
import ml.Models
import java.io.{File, PrintWriter, FileOutputStream}

object EnsembleRunner {
  case class MetaRow(
      id: Long,
      label: Double,
      features: org.apache.spark.ml.linalg.Vector,
      class_weight: Double
  )

  //Elemento cargado con vectores de cada modelo base
  case class EnsembleItem(
      id: Long,
      label: Double,
      metaVector: org.apache.spark.ml.linalg.Vector,
      baseOutputs: Map[String, Array[Double]],
      fold: Int
  )

  //Métricas de evaluación multiclase
  case class MetricsResult(
      accuracy: Double,
      f1Macro: Double,
      precisionMacro: Double,
      recallMacro: Double,
      perClassF1: Map[Int, Double],
      perClassPrecision: Map[Int, Double],
      perClassRecall: Map[Int, Double],
      confusionMatrix: Array[Array[Long]]
  )

  //Opción evaluada para reporte en tablas de comparación
  case class PipelineOption(
      method: String,
      useWeights: Boolean,
      f1Macro: Double,
      accuracy: Double,
      simplicityRank: Int,
      finalWeights: Array[Double],
      isCandidate: Boolean
  )

  //Rejilla oficial para ajuste de pesos por clase
  val WeightGrid = Array(0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 2.0, 2.8, 4.0)
  val BaseModels = Seq(
    "LogisticRegression",
    "LinearSVC",
    "NaiveBayes",
    "RandomForest_Weighted",
    "MLP"
  )

  //Modelos que entregan probabilidades para promedios de ensamble
  val ProbModels = Seq(
    "LogisticRegression",
    "NaiveBayes",
    "RandomForest_Weighted",
    "MLP"
  )

  def normalizeWeights(w: Array[Double]): Array[Double] = {
    require(w != null && w.length > 0, "El vector de pesos no puede ser nulo ni vacio")
    val sum = w.sum
    require(sum > 0.0, s"La suma de pesos debe ser estrictamente positiva (obtenido $sum)")
    w.map(_ / sum)
  }

  def combineProbabilitiesSimple(probVectors: Seq[Array[Double]]): Array[Double] = {
    require(probVectors.nonEmpty, "No hay vectores de probabilidad para combinar")
    val n = probVectors.head.length
    require(probVectors.forall(_.length == n), "Dimensiones inconsistentes en vectores de probabilidad")
    val res = new Array[Double](n)
    val m = probVectors.length.toDouble
    for (vec <- probVectors; i <- 0 until n) {
      res(i) += vec(i) / m
    }
    res
  }

  def combineProbabilitiesWeighted(probVectors: Seq[Array[Double]], modelWeights: Array[Double]): Array[Double] = {
    require(probVectors.length == modelWeights.length, s"Discrepancia entre modelos (${probVectors.length}) y pesos (${modelWeights.length})")
    val normW = normalizeWeights(modelWeights)
    val n = probVectors.head.length
    require(probVectors.forall(_.length == n), "Dimensiones inconsistentes en vectores de probabilidad")
    val res = new Array[Double](n)
    for ((vec, w) <- probVectors.zip(normW); i <- 0 until n) {
      res(i) += vec(i) * w
    }
    res
  }

  def validateProbabilities(values: Array[Double], expectedClasses: Int): Unit = {
    require(values.length == expectedClasses, s"Dimension erronea en probabilidades: ${values.length} != $expectedClasses")
    var sum = 0.0
    var i = 0
    while (i < values.length) {
      val v = values(i)
      require(!v.isNaN && !v.isInfinity, s"Valor no finito en probabilidades: $v")
      require(v >= -1e-5, s"Probabilidad negativa detectada: $v")
      sum += v
      i += 1
    }
    require(math.abs(sum - 1.0) < 0.05, s"Suma de probabilidades alejada de 1.0: $sum")
  }

  def validateRawPrediction(values: Array[Double], expectedClasses: Int): Unit = {
    require(values.length == expectedClasses, s"Dimension erronea en rawPrediction: ${values.length} != $expectedClasses")
    var i = 0
    while (i < values.length) {
      val v = values(i)
      require(!v.isNaN && !v.isInfinity, s"Valor no finito en rawPrediction: $v")
      i += 1
    }
  }

  def loadData(
      spark: SparkSession,
      target: String,
      split: String,
      expectedCount: Int,
      numClasses: Int
  ): RDD[EnsembleItem] = {
    val sc = spark.sparkContext
    val predDir = new File("info_data/training_results/predictions")

    //[(id, (modelIndex, label, values))]
    val modelRdds: Seq[RDD[(Long, (Int, Double, Array[Double]))]] = BaseModels.zipWithIndex.map { case (modelName, idx) =>
      val f = new File(predDir, s"${target}_${modelName}_${split}_predictions.csv")
      require(f.exists(), s"Archivo requerido no existe: ${f.getPath}")

      sc.textFile(f.getPath).filter(!_.startsWith("id,")).map { line =>
        val parts = line.split(",", 4)
        val id = parts(0).toLong
        val label = parts(1).toDouble
        val values = parts(3).split(";").map(_.toDouble)

        if (modelName == "LinearSVC") {
          validateRawPrediction(values, numClasses)
        } else {
          validateProbabilities(values, numClasses)
        }

        (id, (idx, label, values))
      }
    }

    val unionRdd = sc.union(modelRdds)
    val joinedRdd = unionRdd.groupByKey().map { case (id, iter) =>
      val seq = iter.toSeq
      require(seq.length == 5, s"ID $id no tiene exactamente 5 modelos en $target $split (tiene ${seq.length})")
      val modelsPresent = seq.map(_._1).toSet
      require(modelsPresent.size == 5, s"ID $id tiene modelos duplicados o faltantes: $modelsPresent")
      val labels = seq.map(_._2).toSet
      require(labels.size == 1, s"ID $id tiene etiquetas inconsistentes entre modelos: $labels")
      val label = labels.head

      val sorted = seq.sortBy(_._1)
      val outputMap = sorted.map { case (idx, _, vals) => (BaseModels(idx), vals) }.toMap

      //Concatenacion en orden estricto: LR, SVC (rawPrediction), NB, RF_Weighted, MLP
      val concatenated = sorted.flatMap(_._3).toArray
      val metaVec = Vectors.dense(concatenated)

      //Asignacion determinista de fold (0 a 4)
      val fold = math.abs(scala.util.hashing.MurmurHash3.stringHash(s"$id-42")) % 5

      EnsembleItem(id, label, metaVec, outputMap, fold)
    }.cache()

    val actualCount = joinedRdd.count()
    println(s"[$target $split] Filas cargadas y verificadas: $actualCount (esperado: $expectedCount)")
    require(actualCount == expectedCount, s"Conteo erroneo en $target $split: $actualCount != $expectedCount")

    val distinctIds = joinedRdd.map(_.id).distinct().count()
    require(distinctIds == actualCount, s"Existen IDs repetidos en $target $split: $distinctIds vs $actualCount")

    joinedRdd
  }

  def argmax(arr: Array[Double]): Int = {
    var best = 0
    var maxVal = arr(0)
    var i = 1
    while (i < arr.length) {
      if (arr(i) > maxVal) {
        maxVal = arr(i)
        best = i
      }
      i += 1
    }
    best
  }

  def argmaxWeighted(arr: Array[Double], w: Array[Double]): Int = {
    var best = 0
    var maxVal = arr(0) * w(0)
    var i = 1
    while (i < arr.length) {
      val v = arr(i) * w(i)
      if (v > maxVal) {
        maxVal = v
        best = i
      }
      i += 1
    }
    best
  }

  def evaluatePredictions(predAndLabels: RDD[(Double, Double)], numClasses: Int): MetricsResult = {
    val countsMap = predAndLabels.map { case (pred, lbl) =>
      ((pred.toInt, lbl.toInt), 1L)
    }.reduceByKey(_ + _).collectAsMap()

    val total = countsMap.values.sum.toDouble
    val matrix = Array.ofDim[Long](numClasses, numClasses)
    for (p <- 0 until numClasses; l <- 0 until numClasses) {
      matrix(l)(p) = countsMap.getOrElse((p, l), 0L)
    }

    var correct = 0L
    val f1s = collection.mutable.Map[Int, Double]()
    val precisions = collection.mutable.Map[Int, Double]()
    val recalls = collection.mutable.Map[Int, Double]()

    for (c <- 0 until numClasses) {
      val tp = countsMap.getOrElse((c, c), 0L)
      correct += tp
      var predTotal = 0L
      var trueTotal = 0L
      for (l <- 0 until numClasses) predTotal += countsMap.getOrElse((c, l), 0L)
      for (p <- 0 until numClasses) trueTotal += countsMap.getOrElse((p, c), 0L)

      val prec = if (predTotal > 0) tp.toDouble / predTotal else 0.0
      val rec = if (trueTotal > 0) tp.toDouble / trueTotal else 0.0
      val f1 = if (prec + rec > 0.0) 2.0 * prec * rec / (prec + rec) else 0.0

      precisions(c) = prec
      recalls(c) = rec
      f1s(c) = f1
    }

    val acc = if (total > 0) correct.toDouble / total else 0.0
    val macroF1 = f1s.values.sum / numClasses
    val macroP = precisions.values.sum / numClasses
    val macroR = recalls.values.sum / numClasses

    MetricsResult(acc, macroF1, macroP, macroR, f1s.toMap, precisions.toMap, recalls.toMap, matrix)
  }

  def tuneWeights(
      probAndLabels: RDD[(Array[Double], Double)],
      numClasses: Int,
      numPasses: Int = 3
  ): Array[Double] = {
    var w = Array.fill(numClasses)(1.0)
    for (pass <- 1 to numPasses) {
      for (c <- 0 until numClasses) {
        val bW = probAndLabels.sparkContext.broadcast(w)
        val bGrid = probAndLabels.sparkContext.broadcast(WeightGrid)
        val targetClass = c

        val counts = probAndLabels.mapPartitions { iter =>
          val curW = bW.value.clone()
          val grid = bGrid.value
          val localMap = collection.mutable.Map[(Int, Int, Int), Long]() // (gIdx, pred, label) -> count

          while (iter.hasNext) {
            val (probs, lbl) = iter.next()
            val lInt = lbl.toInt
            var g = 0
            while (g < grid.length) {
              val saved = curW(targetClass)
              curW(targetClass) = grid(g)

              var bestIdx = 0
              var bestVal = curW(0) * probs(0)
              var k = 1
              while (k < numClasses) {
                val v = curW(k) * probs(k)
                if (v > bestVal) {
                  bestVal = v
                  bestIdx = k
                }
                k += 1
              }
              curW(targetClass) = saved

              val key = (g, bestIdx, lInt)
              localMap.put(key, localMap.getOrElse(key, 0L) + 1L)
              g += 1
            }
          }
          localMap.iterator
        }.reduceByKey(_ + _).collectAsMap()

        var bestG = 4 // indice de 1.0 por defecto
        var bestMacro = -1.0
        for (g <- WeightGrid.indices) {
          var f1Sum = 0.0
          for (cls <- 0 until numClasses) {
            val tp = counts.getOrElse((g, cls, cls), 0L)
            var predTotal = 0L
            var trueTotal = 0L
            for (l <- 0 until numClasses) predTotal += counts.getOrElse((g, cls, l), 0L)
            for (p <- 0 until numClasses) trueTotal += counts.getOrElse((g, p, cls), 0L)

            val p = if (predTotal > 0) tp.toDouble / predTotal else 0.0
            val r = if (trueTotal > 0) tp.toDouble / trueTotal else 0.0
            val f = if (p + r > 0.0) 2.0 * p * r / (p + r) else 0.0
            f1Sum += f
          }
          val macroF1 = f1Sum / numClasses
          if (macroF1 > bestMacro) {
            bestMacro = macroF1
            bestG = g
          }
        }
        w(c) = WeightGrid(bestG)
      }
    }
    w
  }

  def evaluateNestedWeights(
      oofProbs: RDD[(Long, Double, Int, Array[Double])], // (id, label, fold, probs)
      numClasses: Int
  ): (MetricsResult, Array[Double]) = {
    val sc = oofProbs.sparkContext

    //5 particiones exteriores: entrenar w con 4 folds
    val nestedPredRdds = (0 until 5).map { testFold =>
      val trainRdd = oofProbs.filter(_._3 != testFold).map(x => (x._4, x._2)).cache()
      val foldW = tuneWeights(trainRdd, numClasses)
      trainRdd.unpersist()

      val bFoldW = sc.broadcast(foldW)
      oofProbs.filter(_._3 == testFold).map { case (_, lbl, _, probs) =>
        (argmaxWeighted(probs, bFoldW.value).toDouble, lbl)
      }
    }

    val combinedNestedPreds = sc.union(nestedPredRdds).cache()
    val nestedMetrics = evaluatePredictions(combinedNestedPreds, numClasses)
    combinedNestedPreds.unpersist()

    //El vector w final se ajusta con todo val
    val allValProbRdd = oofProbs.map(x => (x._4, x._2)).cache()
    val finalW = tuneWeights(allValProbRdd, numClasses)
    allValProbRdd.unpersist()

    (nestedMetrics, finalW)
  }

  def verifyFoldStratification(items: RDD[EnsembleItem], numClasses: Int): Unit = {
    val countsMap = items.map(it => ((it.fold, it.label.toInt), 1L))
      .reduceByKey(_ + _)
      .collectAsMap()

    println("  Verificando distribucion por fold y clase:")
    for (f <- 0 until 5) {
      print(f"    Fold $f: ")
      for (c <- 0 until numClasses) {
        val cnt = countsMap.getOrElse((f, c), 0L)
        print(f"C$c=$cnt%4d | ")
        require(cnt >= 50, s"Fold $f tiene representacion insuficiente de clase $c: $cnt")
      }
      println()
    }
  }

  def verifyOofIntegrity(
      candName: String,
      oofRdd: RDD[(Long, Double, Int, Array[Double])],
      expectedItems: RDD[EnsembleItem],
      expectedCount: Int,
      numClasses: Int
  ): Unit = {
    val actualCount = oofRdd.count()
    require(actualCount == expectedCount, s"OOF $candName conteo invalido: $actualCount != $expectedCount")

    val distinctIds = oofRdd.map(_._1).distinct().count()
    require(distinctIds == expectedCount, s"OOF $candName contiene IDs duplicados o faltantes: $distinctIds vs $expectedCount")

    val mismatches = oofRdd.map(x => (x._1, x._2))
      .join(expectedItems.map(it => (it.id, it.label)))
      .filter { case (_, (oofLbl, origLbl)) => oofLbl != origLbl }
      .count()
    require(mismatches == 0, s"OOF $candName tiene $mismatches discrepancias de etiquetas con la verdad de val")

    oofRdd.foreach { case (id, _, _, probs) =>
      require(probs.length == numClasses, s"Dimension erronea en OOF $candName para ID $id: ${probs.length} != $numClasses")
      var i = 0
      while (i < probs.length) {
        val p = probs(i)
        require(!p.isNaN && !p.isInfinity, s"NaN/Inf en OOF $candName para ID $id")
        i += 1
      }
    }
  }

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("EnsembleRunner")
      .master("local[*]")
      .config("spark.driver.memory", "8g")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    val resultsDir = new File("info_data/ensemble_results")
    resultsDir.mkdirs()

    val targets = Seq(
      ("Polarity", 5, 25),
      ("Type", 3, 15)
    )

    try {
      for ((target, numClasses, dimMeta) <- targets) {
        println(s"INICIANDO ENSAMBLE PARA OBJETIVO: $target (Clases: $numClasses, Dimension Meta: $dimMeta)")

        //Cargar datos val y test
        val valItems = loadData(spark, target, "val", 41756, numClasses).cache()
        val testItems = loadData(spark, target, "test", 20775, numClasses).cache()

        //Verificar estratificacion de folds en val
        verifyFoldStratification(valItems, numClasses)
        val valOptions = collection.mutable.ArrayBuffer[PipelineOption]()

        //Referencias individuales
        println(s"\n--- Evaluando Referencias Base para $target en val ---")
        val baseMetrics = collection.mutable.Map[String, (MetricsResult, MetricsResult, Array[Double])]()

        for (m <- BaseModels) {
          val isSVC = m == "LinearSVC"
          val rawPredRdd = valItems.map { it =>
            (argmax(it.baseOutputs(m)).toDouble, it.label)
          }
          val rawMet = evaluatePredictions(rawPredRdd, numClasses)

          if (!isSVC) {
            val oofLike = valItems.map(it => (it.id, it.label, it.fold, it.baseOutputs(m))).cache()
            val (wMet, wFinal) = evaluateNestedWeights(oofLike, numClasses)
            oofLike.unpersist()
            baseMetrics(m) = (rawMet, wMet, wFinal)
            println(f"  $m%-22s -> Raw Val F1: ${rawMet.f1Macro}%.4f, Acc: ${rawMet.accuracy}%.4f | Weighted Val F1: ${wMet.f1Macro}%.4f, Acc: ${wMet.accuracy}%.4f (w: [${wFinal.mkString(", ")}])")
            valOptions += PipelineOption(s"Base_$m", useWeights = false, rawMet.f1Macro, rawMet.accuracy, simplicityRank = 10, Array.fill(numClasses)(1.0), isCandidate = false)
            valOptions += PipelineOption(s"Base_$m", useWeights = true, wMet.f1Macro, wMet.accuracy, simplicityRank = 10, wFinal, isCandidate = false)
          } else {
            baseMetrics(m) = (rawMet, rawMet, Array.fill(numClasses)(1.0))
            println(f"  $m%-22s -> Raw Val F1: ${rawMet.f1Macro}%.4f, Acc: ${rawMet.accuracy}%.4f | Weighted Val F1: N/A (rawPrediction)")
            valOptions += PipelineOption(s"Base_$m", useWeights = false, rawMet.f1Macro, rawMet.accuracy, simplicityRank = 10, Array.fill(numClasses)(1.0), isCandidate = false)
          }
        }

        //Referencia Promedio Simple de probabilidades (sin SVC)
        println(s"\n--- Evaluando Referencia Promedio Simple (sin SVC) ---")
        val simpleAvgOof = valItems.map { it =>
          val probVecs = ProbModels.map(m => it.baseOutputs(m))
          val avg = combineProbabilitiesSimple(probVecs)
          (it.id, it.label, it.fold, avg)
        }.cache()

        val simpleAvgRawPred = simpleAvgOof.map(x => (argmax(x._4).toDouble, x._2))
        val simpleAvgRawMet = evaluatePredictions(simpleAvgRawPred, numClasses)
        val (simpleAvgWMet, simpleAvgW) = evaluateNestedWeights(simpleAvgOof, numClasses)
        println(f"  Ref_SimpleAverage      -> Raw Val F1: ${simpleAvgRawMet.f1Macro}%.4f, Acc: ${simpleAvgRawMet.accuracy}%.4f | Weighted Val F1: ${simpleAvgWMet.f1Macro}%.4f, Acc: ${simpleAvgWMet.accuracy}%.4f (w: [${simpleAvgW.mkString(", ")}])")
        valOptions += PipelineOption("Ref_SimpleAverage", useWeights = false, simpleAvgRawMet.f1Macro, simpleAvgRawMet.accuracy, simplicityRank = 1, Array.fill(numClasses)(1.0), isCandidate = true)
        valOptions += PipelineOption("Ref_SimpleAverage", useWeights = true, simpleAvgWMet.f1Macro, simpleAvgWMet.accuracy, simplicityRank = 1, simpleAvgW, isCandidate = true)

        //Referencia Promedio Ponderado por F1 macro aprendido SOLO en folds de entrenamiento
        println(s"\n--- Evaluando Referencia Promedio Ponderado por desempeno en folds de entrenamiento ---")
        val weightedFoldRdds = (0 until 5).map { testFold =>
          val trainItems = valItems.filter(_.fold != testFold)
          val foldModelF1 = ProbModels.map { m =>
            val predRdd = trainItems.map(it => (argmax(it.baseOutputs(m)).toDouble, it.label))
            val met = evaluatePredictions(predRdd, numClasses)
            (m, met.f1Macro)
          }.toMap
          val sumF1 = foldModelF1.values.sum
          val foldWeights = ProbModels.map(m => foldModelF1(m) / sumF1).toArray

          val holdoutItems = valItems.filter(_.fold == testFold)
          holdoutItems.map { it =>
            val probVecs = ProbModels.map(m => it.baseOutputs(m))
            val weighted = combineProbabilitiesWeighted(probVecs, foldWeights)
            (it.id, it.label, it.fold, weighted)
          }
        }
        val weightedAvgOof = spark.sparkContext.union(weightedFoldRdds).cache()

        val weightedAvgRawPred = weightedAvgOof.map(x => (argmax(x._4).toDouble, x._2))
        val weightedAvgRawMet = evaluatePredictions(weightedAvgRawPred, numClasses)
        val (weightedAvgWMet, weightedAvgW) = evaluateNestedWeights(weightedAvgOof, numClasses)
        println(f"  Ref_WeightedAverage    -> Raw Val F1: ${weightedAvgRawMet.f1Macro}%.4f, Acc: ${weightedAvgRawMet.accuracy}%.4f | Weighted Val F1: ${weightedAvgWMet.f1Macro}%.4f, Acc: ${weightedAvgWMet.accuracy}%.4f (w: [${weightedAvgW.mkString(", ")}])")
        valOptions += PipelineOption("Ref_WeightedAverage", useWeights = false, weightedAvgRawMet.f1Macro, weightedAvgRawMet.accuracy, simplicityRank = 2, Array.fill(numClasses)(1.0), isCandidate = true)
        valOptions += PipelineOption("Ref_WeightedAverage", useWeights = true, weightedAvgWMet.f1Macro, weightedAvgWMet.accuracy, simplicityRank = 2, weightedAvgW, isCandidate = true)

        //Meta-modelos candidatos en 5-fold CV con StandardScaler entrenado estrictamente en train
        println(s"\n--- Entrenando y evaluando Meta-Modelos Candidatos (5 Folds CV con Escalador) ---")

        case class CandidateSpec(
            name: String,
            simplicityRank: Int,
            buildEstimator: (Int) => org.apache.spark.ml.Estimator[_]
        )

        val candidates = Seq(
          CandidateSpec(
            "Meta_LR_reg0.01",
            3,
            _ => {
              val cfg = Models.ModelConfig(
                classifierType = Models.LogisticRegression,
                regParam = 0.01,
                elasticNetParam = 0.0,
                weightCol = Some("class_weight")
              )
              Models.buildLogisticRegression(cfg)
            }
          ),
          CandidateSpec(
            "Meta_LR_reg0.1",
            4,
            _ => {
              val cfg = Models.ModelConfig(
                classifierType = Models.LogisticRegression,
                regParam = 0.1,
                elasticNetParam = 0.0,
                weightCol = Some("class_weight")
              )
              Models.buildLogisticRegression(cfg)
            }
          ),
          CandidateSpec(
            "Meta_LR_reg1.0",
            5,
            _ => {
              val cfg = Models.ModelConfig(
                classifierType = Models.LogisticRegression,
                regParam = 1.0,
                elasticNetParam = 0.0,
                weightCol = Some("class_weight")
              )
              Models.buildLogisticRegression(cfg)
            }
          ),
          CandidateSpec(
            "Meta_RandomForest",
            6,
            _ => {
              val cfg = Models.ModelConfig(
                classifierType = Models.RandomForest,
                weightCol = Some("class_weight")
              )
              val rf = Models.buildRandomForest(cfg)
              rf.setWeightCol("class_weight")
              rf
            }
          ),
          CandidateSpec(
            "Meta_MLP",
            7,
            dim => {
              val layers = Array(dim, 100, 50, numClasses)
              val cfg = Models.ModelConfig(
                classifierType = Models.MLP,
                mlpUserLayers = Some(layers),
                weightCol = None
              )
              Models.buildMLP(cfg, dim)
            }
          )
        )

        val candidateOofs = collection.mutable.Map[String, RDD[(Long, Double, Int, Array[Double])]]()

        println("Ejecutando ajuste por particion con escalador Standard (fold 0 al 4)...")
        for (fold <- 0 until 5) {
          println(s"  Procesando Fold $fold...")
          val trainRdd = valItems.filter(_.fold != fold).cache()
          val valRdd = valItems.filter(_.fold == fold).cache()

          val trainCounts = trainRdd.map(_.label).countByValue()
          val trainTotal = trainCounts.values.sum.toDouble
          val classWeights = (0 until numClasses).map { c =>
            val cnt = trainCounts.getOrElse(c.toDouble, 1L).toDouble
            c.toDouble -> (trainTotal / (numClasses * cnt))
          }.toMap

          val bWeights = spark.sparkContext.broadcast(classWeights)

          val trainDf = spark.createDataFrame(
            trainRdd.map(it => MetaRow(it.id, it.label, it.metaVector, bWeights.value(it.label)))
          ).cache()

          val valDf = spark.createDataFrame(
            valRdd.map(it => MetaRow(it.id, it.label, it.metaVector, 1.0))
          ).cache()

          // Escalador Spark ML ajustado EXCLUSIVAMENTE con el conjunto de entrenamiento de este fold
          val scaler = new StandardScaler()
            .setInputCol("features")
            .setOutputCol("scaledFeatures")
            .setWithMean(true)
            .setWithStd(true)

          val scalerModel = scaler.fit(trainDf)

          val scaledTrainDf = scalerModel.transform(trainDf)
            .drop("features")
            .withColumnRenamed("scaledFeatures", "features")
            .cache()

          val scaledValDf = scalerModel.transform(valDf)
            .drop("features")
            .withColumnRenamed("scaledFeatures", "features")
            .cache()

          trainDf.unpersist()
          valDf.unpersist()

          for (cand <- candidates) {
            val estimator = cand.buildEstimator(dimMeta)
            val model = estimator.fit(scaledTrainDf)

            val predDf = model.asInstanceOf[org.apache.spark.ml.Transformer].transform(scaledValDf)
            val foldPreds = predDf.select("id", "label", "probability").rdd.map { row =>
              val id = row.getLong(0)
              val label = row.getDouble(1)
              val prob = row.getAs[org.apache.spark.ml.linalg.Vector](2).toArray
              (id, label, fold, prob)
            }

            candidateOofs(cand.name) = candidateOofs.get(cand.name) match {
              case Some(existing) => existing.union(foldPreds)
              case None => foldPreds
            }
          }

          scaledTrainDf.unpersist()
          scaledValDf.unpersist()
          trainRdd.unpersist()
          valRdd.unpersist()
        }

        // Cachear y verificar integridad OOF de cada meta-modelo candidato
        for (cand <- candidates) {
          candidateOofs(cand.name) = candidateOofs(cand.name).cache()
          verifyOofIntegrity(cand.name, candidateOofs(cand.name), valItems, 41756, numClasses)

          val oof = candidateOofs(cand.name)
          val rawPredRdd = oof.map(x => (argmax(x._4).toDouble, x._2))
          val rawMet = evaluatePredictions(rawPredRdd, numClasses)
          val (wMet, finalW) = evaluateNestedWeights(oof, numClasses)
          println(f"  ${cand.name}%-22s -> Raw OOF F1: ${rawMet.f1Macro}%.4f, Acc: ${rawMet.accuracy}%.4f | Weighted OOF F1: ${wMet.f1Macro}%.4f, Acc: ${wMet.accuracy}%.4f (w: [${finalW.mkString(", ")}])")

          valOptions += PipelineOption(cand.name, useWeights = false, rawMet.f1Macro, rawMet.accuracy, cand.simplicityRank, Array.fill(numClasses)(1.0), isCandidate = true)
          valOptions += PipelineOption(cand.name, useWeights = true, wMet.f1Macro, wMet.accuracy, cand.simplicityRank, finalW, isCandidate = true)
        }
        val candidateOptions = valOptions.filter(_.isCandidate)
        val chosenPipeline = candidateOptions.sortWith { (a, b) =>
          if (math.abs(a.f1Macro - b.f1Macro) > 1e-6) a.f1Macro > b.f1Macro
          else if (math.abs(a.accuracy - b.accuracy) > 1e-6) a.accuracy > b.accuracy
          else if (a.simplicityRank != b.simplicityRank) a.simplicityRank < b.simplicityRank
          else if (a.useWeights != b.useWeights) (!a.useWeights && b.useWeights)
          else a.method < b.method
        }.head

        println("\n" + "*" * 85)
        println(s"PIPELINE ELEGIDO PARA $target: ${chosenPipeline.method} (Con pesos: ${chosenPipeline.useWeights})")
        println(f"  F1 Macro OOF en val: ${chosenPipeline.f1Macro}%.4f | Accuracy OOF: ${chosenPipeline.accuracy}%.4f")
        println(s"  Pesos finales w: [${chosenPipeline.finalWeights.mkString(", ")}]")
        println("*" * 85)

        //Evaluacion en Test tras bloquear la seleccion en validacion
        println(s"\n--- Evaluando modelos en TEST tras bloquear decision en validacion ---")

        //Preparar escalador ajustado con TODO val (41,756 filas) y aplicado a Test
        val allValCounts = valItems.map(_.label).countByValue()
        val allValTotal = allValCounts.values.sum.toDouble
        val allValWeights = (0 until numClasses).map { c =>
          val cnt = allValCounts.getOrElse(c.toDouble, 1L).toDouble
          c.toDouble -> (allValTotal / (numClasses * cnt))
        }.toMap

        val bAllValWeights = spark.sparkContext.broadcast(allValWeights)

        val fullValDf = spark.createDataFrame(
          valItems.map(it => MetaRow(it.id, it.label, it.metaVector, bAllValWeights.value(it.label)))
        ).cache()

        val testDf = spark.createDataFrame(
          testItems.map(it => MetaRow(it.id, it.label, it.metaVector, 1.0))
        ).cache()

        val fullScaler = new StandardScaler()
          .setInputCol("features")
          .setOutputCol("scaledFeatures")
          .setWithMean(true)
          .setWithStd(true)

        val fullScalerModel = fullScaler.fit(fullValDf)

        val fullValScaledDf = fullScalerModel.transform(fullValDf)
          .drop("features")
          .withColumnRenamed("scaledFeatures", "features")
          .cache()

        val testScaledDf = fullScalerModel.transform(testDf)
          .drop("features")
          .withColumnRenamed("scaledFeatures", "features")
          .cache()

        val testOptions = collection.mutable.ArrayBuffer[PipelineOption]()

        //Evaluar modelos base en test
        for (m <- BaseModels) {
          val isSVC = m == "LinearSVC"
          val rawPredRdd = testItems.map(it => (argmax(it.baseOutputs(m)).toDouble, it.label))
          val rawMet = evaluatePredictions(rawPredRdd, numClasses)
          testOptions += PipelineOption(s"Base_$m", useWeights = false, rawMet.f1Macro, rawMet.accuracy, simplicityRank = 10, Array.emptyDoubleArray, isCandidate = false)

          if (!isSVC) {
            val baseW = valOptions.find(o => o.method == s"Base_$m" && o.useWeights).map(_.finalWeights).getOrElse(Array.fill(numClasses)(1.0))
            val bW = spark.sparkContext.broadcast(baseW)
            val wPredRdd = testItems.map(it => (argmaxWeighted(it.baseOutputs(m), bW.value).toDouble, it.label))
            val wMet = evaluatePredictions(wPredRdd, numClasses)
            testOptions += PipelineOption(s"Base_$m", useWeights = true, wMet.f1Macro, wMet.accuracy, simplicityRank = 10, baseW, isCandidate = false)
          }
        }

        //Evaluar Ref_SimpleAverage en test
        val simpleTestProbs = testItems.map { it =>
          val probVecs = ProbModels.map(m => it.baseOutputs(m))
          (it.id, it.label, combineProbabilitiesSimple(probVecs))
        }.cache()
        val simpleTestRawPred = simpleTestProbs.map(x => (argmax(x._3).toDouble, x._2))
        val simpleTestRawMet = evaluatePredictions(simpleTestRawPred, numClasses)
        testOptions += PipelineOption("Ref_SimpleAverage", useWeights = false, simpleTestRawMet.f1Macro, simpleTestRawMet.accuracy, simplicityRank = 1, Array.emptyDoubleArray, isCandidate = true)

        val simpleW = valOptions.find(o => o.method == "Ref_SimpleAverage" && o.useWeights).get.finalWeights
        val bSimpleW = spark.sparkContext.broadcast(simpleW)
        val simpleTestWPred = simpleTestProbs.map(x => (argmaxWeighted(x._3, bSimpleW.value).toDouble, x._2))
        val simpleTestWMet = evaluatePredictions(simpleTestWPred, numClasses)
        testOptions += PipelineOption("Ref_SimpleAverage", useWeights = true, simpleTestWMet.f1Macro, simpleTestWMet.accuracy, simplicityRank = 1, simpleW, isCandidate = true)

        // Evaluar Ref_WeightedAverage en test
        val fullModelF1 = ProbModels.map { m =>
          val predRdd = valItems.map(it => (argmax(it.baseOutputs(m)).toDouble, it.label))
          (m, evaluatePredictions(predRdd, numClasses).f1Macro)
        }.toMap
        val sumFullF1 = fullModelF1.values.sum
        val fullModelWeights = ProbModels.map(m => fullModelF1(m) / sumFullF1).toArray

        val weightedTestProbs = testItems.map { it =>
          val probVecs = ProbModels.map(m => it.baseOutputs(m))
          (it.id, it.label, combineProbabilitiesWeighted(probVecs, fullModelWeights))
        }.cache()
        val weightedTestRawPred = weightedTestProbs.map(x => (argmax(x._3).toDouble, x._2))
        val weightedTestRawMet = evaluatePredictions(weightedTestRawPred, numClasses)
        testOptions += PipelineOption("Ref_WeightedAverage", useWeights = false, weightedTestRawMet.f1Macro, weightedTestRawMet.accuracy, simplicityRank = 2, Array.emptyDoubleArray, isCandidate = true)

        val weightedW = valOptions.find(o => o.method == "Ref_WeightedAverage" && o.useWeights).get.finalWeights
        val bWeightedW = spark.sparkContext.broadcast(weightedW)
        val weightedTestWPred = weightedTestProbs.map(x => (argmaxWeighted(x._3, bWeightedW.value).toDouble, x._2))
        val weightedTestWMet = evaluatePredictions(weightedTestWPred, numClasses)
        testOptions += PipelineOption("Ref_WeightedAverage", useWeights = true, weightedTestWMet.f1Macro, weightedTestWMet.accuracy, simplicityRank = 2, weightedW, isCandidate = true)

        // Evaluar meta-modelos candidatos en test ajustados sobre TODO val con escalador
        var chosenTestPredRdd: RDD[(Long, Double, Int)] = null

        for (cand <- candidates) {
          val estimator = cand.buildEstimator(dimMeta)
          val model = estimator.fit(fullValScaledDf)
          val predDf = model.asInstanceOf[org.apache.spark.ml.Transformer].transform(testScaledDf)
          val testPredProbs = predDf.select("id", "label", "probability").rdd.map { row =>
            val id = row.getLong(0)
            val label = row.getDouble(1)
            val probs = row.getAs[org.apache.spark.ml.linalg.Vector](2).toArray
            (id, label, probs)
          }.cache()

          val rawPredRdd = testPredProbs.map(x => (argmax(x._3).toDouble, x._2))
          val rawMet = evaluatePredictions(rawPredRdd, numClasses)
          testOptions += PipelineOption(cand.name, useWeights = false, rawMet.f1Macro, rawMet.accuracy, cand.simplicityRank, Array.emptyDoubleArray, isCandidate = true)

          val candW = valOptions.find(o => o.method == cand.name && o.useWeights).get.finalWeights
          val bCandW = spark.sparkContext.broadcast(candW)
          val wPredRdd = testPredProbs.map(x => (argmaxWeighted(x._3, bCandW.value).toDouble, x._2))
          val wMet = evaluatePredictions(wPredRdd, numClasses)
          testOptions += PipelineOption(cand.name, useWeights = true, wMet.f1Macro, wMet.accuracy, cand.simplicityRank, candW, isCandidate = true)

          if (cand.name == chosenPipeline.method) {
            val bFinalW = spark.sparkContext.broadcast(chosenPipeline.finalWeights)
            chosenTestPredRdd = testPredProbs.map { case (id, label, probs) =>
              val pred = if (chosenPipeline.useWeights) argmaxWeighted(probs, bFinalW.value) else argmax(probs)
              (id, label, pred)
            }.cache()
          }
          testPredProbs.unpersist()
        }
        if (chosenTestPredRdd == null) {
          if (chosenPipeline.method == "Ref_SimpleAverage") {
            val bW = spark.sparkContext.broadcast(chosenPipeline.finalWeights)
            chosenTestPredRdd = simpleTestProbs.map { case (id, label, probs) =>
              val pred = if (chosenPipeline.useWeights) argmaxWeighted(probs, bW.value) else argmax(probs)
              (id, label, pred)
            }.cache()
          } else if (chosenPipeline.method == "Ref_WeightedAverage") {
            val bW = spark.sparkContext.broadcast(chosenPipeline.finalWeights)
            chosenTestPredRdd = weightedTestProbs.map { case (id, label, probs) =>
              val pred = if (chosenPipeline.useWeights) argmaxWeighted(probs, bW.value) else argmax(probs)
              (id, label, pred)
            }.cache()
          }
        }
        val chosenTestMet = evaluatePredictions(chosenTestPredRdd.map(x => (x._3.toDouble, x._2)), numClasses)
        println(f"Pipeline Seleccionado: ${chosenPipeline.method} (use_class_weights=${chosenPipeline.useWeights})")
        println(f"Test F1 Macro: ${chosenTestMet.f1Macro}%.4f | Test Accuracy: ${chosenTestMet.accuracy}%.4f")

        println("\nDetalle por Clase en Test (Pipeline Elegido):")
        println(f"${"Clase"}%-8s ${"Precision"}%-12s ${"Recall"}%-12s ${"F1-Score"}%-12s")
        for (c <- 0 until numClasses) {
          println(f"$c%-8d ${chosenTestMet.perClassPrecision(c)}%-12.4f ${chosenTestMet.perClassRecall(c)}%-12.4f ${chosenTestMet.perClassF1(c)}%-12.4f")
        }

        println("\nMatriz de Confusion en Test (Filas = Real, Columnas = Prediccion):")
        for (p <- 0 until numClasses) print(f"Pred $p%-4d")
        println()
        for (l <- 0 until numClasses) {
          print(f"Real $l%-2d")
          for (p <- 0 until numClasses) {
            print(f" ${chosenTestMet.confusionMatrix(l)(p)}%-7d")
          }
          println()
        }
        val wFile = new File(resultsDir, s"${target}_chosen_weights.csv")
        val pwW = new PrintWriter(wFile, "UTF-8")
        try {
          pwW.println("class,weight")
          for (c <- 0 until numClasses) {
            pwW.println(s"$c,${chosenPipeline.finalWeights(c)}")
          }
        } finally {
          pwW.close()
        }
        println(s"Guardado: ${wFile.getPath}")

        //Tabla de comparacion en validacion
        val compValFile = new File(resultsDir, s"${target}_ensemble_comparison.csv")
        val pwCompVal = new PrintWriter(compValFile, "UTF-8")
        try {
          pwCompVal.println("method,use_class_weights,val_f1_macro,val_accuracy,selected")
          for (opt <- valOptions) {
            val isSel = (opt.method == chosenPipeline.method && opt.useWeights == chosenPipeline.useWeights)
            pwCompVal.println(f"${opt.method},${opt.useWeights},${opt.f1Macro}%.6f,${opt.accuracy}%.6f,$isSel")
          }
        } finally {
          pwCompVal.close()
        }
        println(s"Guardado: ${compValFile.getPath}")

        //Tabla de comparacion en test
        val compTestFile = new File(resultsDir, s"${target}_test_comparison.csv")
        val pwCompTest = new PrintWriter(compTestFile, "UTF-8")
        try {
          pwCompTest.println("method,use_class_weights,test_f1_macro,test_accuracy,selected")
          for (opt <- testOptions) {
            val isSel = (opt.method == chosenPipeline.method && opt.useWeights == chosenPipeline.useWeights)
            pwCompTest.println(f"${opt.method},${opt.useWeights},${opt.f1Macro}%.6f,${opt.accuracy}%.6f,$isSel")
          }
        } finally {
          pwCompTest.close()
        }
        println(s"Guardado: ${compTestFile.getPath}")

        //Registro puntual del pipeline seleccionado
        val selPipeFile = new File(resultsDir, s"${target}_selected_pipeline.csv")
        val pwSel = new PrintWriter(selPipeFile, "UTF-8")
        try {
          pwSel.println("target,method,use_class_weights,val_f1_macro,val_accuracy,test_f1_macro,test_accuracy")
          pwSel.println(f"$target,${chosenPipeline.method},${chosenPipeline.useWeights},${chosenPipeline.f1Macro}%.6f,${chosenPipeline.accuracy}%.6f,${chosenTestMet.f1Macro}%.6f,${chosenTestMet.accuracy}%.6f")
        } finally {
          pwSel.close()
        }
        println(s"Guardado: ${selPipeFile.getPath}")

        //Predicciones OOF de validacion del pipeline elegido
        val chosenOofProbs: RDD[(Long, Double, Int, Array[Double])] =
          if (chosenPipeline.method == "Ref_SimpleAverage") simpleAvgOof
          else if (chosenPipeline.method == "Ref_WeightedAverage") weightedAvgOof
          else candidateOofs(chosenPipeline.method)

        val bFinalOofW = spark.sparkContext.broadcast(chosenPipeline.finalWeights)
        val oofPredFile = new File(resultsDir, s"${target}_ensemble_val_oof_predictions.csv")
        val pwOof = new PrintWriter(oofPredFile, "UTF-8")
        var oofCount = 0
        try {
          pwOof.println("id,label,prediction")
          val iter = chosenOofProbs.toLocalIterator
          while (iter.hasNext) {
            val (id, label, _, probs) = iter.next()
            val pred = if (chosenPipeline.useWeights) argmaxWeighted(probs, bFinalOofW.value) else argmax(probs)
            pwOof.println(s"$id,$label,$pred")
            oofCount += 1
          }
        } finally {
          pwOof.close()
        }
        println(s"Guardado: ${oofPredFile.getPath} con $oofCount registros (esperado: 41756)")
        require(oofCount == 41756, s"Conteo de predicciones OOF en val no coincide: $oofCount != 41756")

        // 9.5 Predicciones en test del pipeline elegido (20,775 registros)
        val testPredFile = new File(resultsDir, s"${target}_ensemble_test_predictions.csv")
        val pwPred = new PrintWriter(testPredFile, "UTF-8")
        var testCount = 0
        try {
          pwPred.println("id,label,prediction")
          val iter = chosenTestPredRdd.toLocalIterator
          while (iter.hasNext) {
            val (id, label, pred) = iter.next()
            pwPred.println(s"$id,$label,$pred")
            testCount += 1
          }
        } finally {
          pwPred.close()
        }
        println(s"Guardado: ${testPredFile.getPath} con $testCount registros (esperado: 20775)")
        require(testCount == 20775, s"Conteo de predicciones en test no coincide: $testCount != 20775")

        // Limpieza de memoria
        chosenTestPredRdd.unpersist()
        simpleTestProbs.unpersist()
        weightedTestProbs.unpersist()
        fullValScaledDf.unpersist()
        testScaledDf.unpersist()
        fullValDf.unpersist()
        testDf.unpersist()
        simpleAvgOof.unpersist()
        weightedAvgOof.unpersist()
        for (cand <- candidates) candidateOofs(cand.name).unpersist()
        valItems.unpersist()
        testItems.unpersist()
      }

      println("\n" + "=" * 105)
      println("PROCESO DE ENSAMBLE FINALIZADO EXITOSAMENTE PARA POLARITY Y TYPE")
      println("=" * 105)

    } finally {
      spark.stop()
    }
  }
}
