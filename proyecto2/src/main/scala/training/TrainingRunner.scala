package training
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.rdd.RDD
import org.apache.spark.mllib.linalg.Vector
import org.apache.spark.ml.classification._
import ml.{Models, Evaluator, ModelComparison}
import features.selection.{TargetVariable, LabelEncoder}
import features.FeatureEngineeringRunner
import DataDocuments.Document

case class ModelInputRow(
    id: Long,
    label: Double,
    features: org.apache.spark.ml.linalg.Vector,
    class_weight: Double
)
case class ExperimentSummaryRow(
    target: String,
    model: String,
    valF1Macro: Option[Double],
    valAccuracy: Option[Double],
    testF1Macro: Option[Double],
    testAccuracy: Option[Double],
    trainTimeSec: Double,
    f1RoutesMatch: Boolean,
    status: String,
    errorMessage: Option[String]
)
object TrainingRunner {

  val OutputDir: String = "info_data/training_results"

  def main(args: Array[String]): Unit = {
    var targetArg = "both"
    var modelArg = "all"
    var sampleFraction: Option[Double] = None

    args.foreach {
      case s if s.startsWith("--target=") => targetArg = s.stripPrefix("--target=").toLowerCase
      case s if s.startsWith("--model=") => modelArg = s.stripPrefix("--model=").toLowerCase
      case s if s.startsWith("--sample=") => sampleFraction = Some(s.stripPrefix("--sample=").toDouble)
      case "--only-sample" => sampleFraction = Some(0.05)
      case other => println(s"Argumento ignorado o no reconocido: $other")
    }

    val spark = SparkSession.builder()
      .appName("TrainingRunnerOfficial")
      .master("local[*]")
      .config("spark.driver.memory", "8g")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")
    import spark.implicits._

    new java.io.File(OutputDir).mkdirs()

    val t0Total = System.currentTimeMillis()

    println("ENTRENAMIENTO Y EVALUACIÓN CON LOS 5 MODELOS DEL BASELINE")
    println(s"Objetivo: $targetArg | Modelos: $modelArg | Fracción muestreo train: ${sampleFraction.map(f => f"$f%.2f").getOrElse("1.00 (Completo)")}")

    try {
      println("\nPreparando Particiones y Matrices de Características")
      val datasetPath = FeatureEngineeringRunner.resolveDatasetPath()

      val dfRaw = spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("multiLine", "true")
        .option("escape", "\"")
        .csv(datasetPath)

      val (rddWithId, schemaWithId) = FeatureEngineeringRunner.ensureDeterministicIdRDD(dfRaw.rdd, dfRaw.schema, spark)
      val (validDocsRDD, totalUniverse, validCount, _) = DataPartitioning.parseAndFilterUniverse(rddWithId, schemaWithId)
      val (trainDocs, valDocs, testDocs) = DataPartitioning.stratifiedSplit702010(validDocsRDD, seed = 42L)

      //Extracción y escalado de Numéricas 
      val trainNumRaw = FeaturePipelines.extractNumericalFeatures(trainDocs).cache()
      val valNumRaw = FeaturePipelines.extractNumericalFeatures(valDocs).cache()
      val testNumRaw = FeaturePipelines.extractNumericalFeatures(testDocs).cache()
      val numScaler = FeaturePipelines.ScaleModel.fit(trainNumRaw)
      val trainNum = numScaler.transformRDD(trainNumRaw).cache()
      val valNum = numScaler.transformRDD(valNumRaw).cache()
      val testNum = numScaler.transformRDD(testNumRaw).cache()

      //Extracción y escalado de Sentimiento 
      val trainSentRaw = FeaturePipelines.extractSentimentFeatures(trainDocs).cache()
      val valSentRaw = FeaturePipelines.extractSentimentFeatures(valDocs).cache()
      val testSentRaw = FeaturePipelines.extractSentimentFeatures(testDocs).cache()
      val sentScaler = FeaturePipelines.ScaleModel.fit(trainSentRaw)
      val trainSent = sentScaler.transformRDD(trainSentRaw).cache()
      val valSent = sentScaler.transformRDD(valSentRaw).cache()
      val testSent = sentScaler.transformRDD(testSentRaw).cache()

      //Unigramas TF-IDF Sublineal
      val trainUniTokens = FeaturePipelines.tokenizeUnigrams(trainDocs).cache()
      val valUniTokens = FeaturePipelines.tokenizeUnigrams(valDocs).cache()
      val testUniTokens = FeaturePipelines.tokenizeUnigrams(testDocs).cache()
      val uniModel = FeaturePipelines.SublinearTfIdfModel.fit(trainUniTokens, minFrequency = 5L)
      val trainUniTfidf = uniModel.computeTfidfRDD(trainUniTokens).cache()
      val valUniTfidf = uniModel.computeTfidfRDD(valUniTokens).cache()
      val testUniTfidf = uniModel.computeTfidfRDD(testUniTokens).cache()
      val trainUniBinary = uniModel.computeBinaryRDD(trainUniTokens).cache()

      val chiUniPol = FeaturePipelines.fitChiSquareSelector(trainUniBinary, trainDocs, TargetVariable.Polarity, uniModel.vocabData, 2000)
      val trainUniPol = FeaturePipelines.applySelection(trainUniTfidf, chiUniPol).cache()
      val valUniPol = FeaturePipelines.applySelection(valUniTfidf, chiUniPol).cache()
      val testUniPol = FeaturePipelines.applySelection(testUniTfidf, chiUniPol).cache()

      val chiUniType = FeaturePipelines.fitChiSquareSelector(trainUniBinary, trainDocs, TargetVariable.DocumentType, uniModel.vocabData, 2000)
      val trainUniType = FeaturePipelines.applySelection(trainUniTfidf, chiUniType).cache()
      val valUniType = FeaturePipelines.applySelection(valUniTfidf, chiUniType).cache()
      val testUniType = FeaturePipelines.applySelection(testUniTfidf, chiUniType).cache()

      //Bigramas TF-IDF Sublineal
      val trainBiTokens = FeaturePipelines.tokenizeBigrams(trainDocs).cache()
      val valBiTokens = FeaturePipelines.tokenizeBigrams(valDocs).cache()
      val testBiTokens = FeaturePipelines.tokenizeBigrams(testDocs).cache()
      val biModel = FeaturePipelines.SublinearTfIdfModel.fit(trainBiTokens, minFrequency = 5L)
      val trainBiTfidf = biModel.computeTfidfRDD(trainBiTokens).cache()
      val valBiTfidf = biModel.computeTfidfRDD(valBiTokens).cache()
      val testBiTfidf = biModel.computeTfidfRDD(testBiTokens).cache()
      val trainBiBinary = biModel.computeBinaryRDD(trainBiTokens).cache()

      val chiBiPol = FeaturePipelines.fitChiSquareSelector(trainBiBinary, trainDocs, TargetVariable.Polarity, biModel.vocabData, 2000)
      val trainBiPol = FeaturePipelines.applySelection(trainBiTfidf, chiBiPol).cache()
      val valBiPol = FeaturePipelines.applySelection(valBiTfidf, chiBiPol).cache()
      val testBiPol = FeaturePipelines.applySelection(testBiTfidf, chiBiPol).cache()

      val chiBiType = FeaturePipelines.fitChiSquareSelector(trainBiBinary, trainDocs, TargetVariable.DocumentType, biModel.vocabData, 2000)
      val trainBiType = FeaturePipelines.applySelection(trainBiTfidf, chiBiType).cache()
      val valBiType = FeaturePipelines.applySelection(valBiTfidf, chiBiType).cache()
      val testBiType = FeaturePipelines.applySelection(testBiTfidf, chiBiType).cache()

      //Ensambladores de matrices completas
      val assemblerPolarity = new DatasetAssembler(
        familiesData = Map(
          FeatureFamily.Numerical -> PartitionFeatureData(trainNum, valNum, testNum, 19),
          FeatureFamily.Sentiment -> PartitionFeatureData(trainSent, valSent, testSent, 15),
          FeatureFamily.Unigrams -> PartitionFeatureData(trainUniPol, valUniPol, testUniPol, chiUniPol.outputDimension),
          FeatureFamily.Bigrams -> PartitionFeatureData(trainBiPol, valBiPol, testBiPol, chiBiPol.outputDimension)
        ),
        trainDocs = trainDocs,
        valDocs = valDocs,
        testDocs = testDocs
      )

      val assemblerType = new DatasetAssembler(
        familiesData = Map(
          FeatureFamily.Numerical -> PartitionFeatureData(trainNum, valNum, testNum, 19),
          FeatureFamily.Sentiment -> PartitionFeatureData(trainSent, valSent, testSent, 15),
          FeatureFamily.Unigrams -> PartitionFeatureData(trainUniType, valUniType, testUniType, chiUniType.outputDimension),
          FeatureFamily.Bigrams -> PartitionFeatureData(trainBiType, valBiType, testBiType, chiBiType.outputDimension)
        ),
        trainDocs = trainDocs,
        valDocs = valDocs,
        testDocs = testDocs
      )

      val datasetPolAll = assemblerPolarity.assemble(TargetVariable.Polarity, FeatureFamily.All)
      val datasetTypeAll = assemblerType.assemble(TargetVariable.DocumentType, FeatureFamily.All)
      val datasetPolNoNeg = assemblerPolarity.assembleNonNegative(TargetVariable.Polarity)
      val datasetTypeNoNeg = assemblerType.assembleNonNegative(TargetVariable.DocumentType)

      println(s"Matrices preparadas exitosamente. Dimensión total: ${datasetPolAll.dimension} características (NoNeg: ${datasetPolNoNeg.dimension}).")
      val targetsToRun: Seq[(String, TargetVariable, AssembledDataset, AssembledDataset, Int, Map[Double, String])] = targetArg match {
        case "polarity" => Seq(("Polarity", TargetVariable.Polarity, datasetPolAll, datasetPolNoNeg, 5, Map(0.0 -> "1", 1.0 -> "2", 2.0 -> "3", 3.0 -> "4", 4.0 -> "5")))
        case "type" => Seq(("Type", TargetVariable.DocumentType, datasetTypeAll, datasetTypeNoNeg, 3, Map(0.0 -> "Hotel", 1.0 -> "Restaurant", 2.0 -> "Attractive")))
        case "both" | _ => Seq(
          ("Polarity", TargetVariable.Polarity, datasetPolAll, datasetPolNoNeg, 5, Map(0.0 -> "1", 1.0 -> "2", 2.0 -> "3", 3.0 -> "4", 4.0 -> "5")),
          ("Type", TargetVariable.DocumentType, datasetTypeAll, datasetTypeNoNeg, 3, Map(0.0 -> "Hotel", 1.0 -> "Restaurant", 2.0 -> "Attractive"))
        )
      }

      //Orden estricto del baseline requerido: lr, nb, svc, rf, mlp
      val allModelKeys = Seq("lr", "nb", "svc", "rf", "mlp")
      val modelsToRun: Seq[String] = modelArg match {
        case "all" => allModelKeys
        case m if allModelKeys.contains(m) => Seq(m)
        case other =>
          println(s"Modelo desconocido '$other'. Ejecutando todos por defecto.")
          allModelKeys
      }
      val summaryRows = scala.collection.mutable.ArrayBuffer[ExperimentSummaryRow]()

      for ((targetName, targetVar, dataset, datasetNoNeg, numClasses, labelMapping) <- targetsToRun) {
        println(s"ENTRENANDO MODELOS PARA OBJETIVO: $targetName (Clases: $numClasses)")

        // Submuestreo de train si fue solicitado con --sample
        val effectiveTrainRdd: RDD[(Long, Double, Vector)] = sampleFraction match {
          case Some(frac) if frac < 1.0 =>
            println(f"Aplicando submuestreo de train al $frac%.2f (semilla 42)...")
            dataset.train.sample(withReplacement = false, fraction = frac, seed = 42L).cache()
          case _ =>
            dataset.train
        }

        val effectiveTrainNoNegRdd: RDD[(Long, Double, Vector)] = sampleFraction match {
          case Some(frac) if frac < 1.0 =>
            datasetNoNeg.train.sample(withReplacement = false, fraction = frac, seed = 42L).cache()
          case _ =>
            datasetNoNeg.train
        }

        val trainRowsCount = effectiveTrainRdd.count()
        val valRowsCount = dataset.validation.count()
        val testRowsCount = dataset.test.count()
        println(s"Registros para entrenamiento: $trainRowsCount%,d | Val: $valRowsCount%,d | Test: $testRowsCount%,d")

        // Frontera RDD -> DataFrame requerida exclusivamente para fit/transform de Spark ML
        val broadcastWeights = spark.sparkContext.broadcast(dataset.classWeights)
        val trainDf: DataFrame = spark.createDataFrame(
          effectiveTrainRdd.map { case (id, label, vec) =>
            ModelInputRow(id, label, vec.asML, broadcastWeights.value.getOrElse(label, 1.0))
          }
        ).cache()

        val valDf: DataFrame = spark.createDataFrame(
          dataset.validation.map { case (id, label, vec) =>
            ModelInputRow(id, label, vec.asML, broadcastWeights.value.getOrElse(label, 1.0))
          }
        ).cache()

        val testDf: DataFrame = spark.createDataFrame(
          dataset.test.map { case (id, label, vec) =>
            ModelInputRow(id, label, vec.asML, broadcastWeights.value.getOrElse(label, 1.0))
          }
        ).cache()

        // DataFrames no negativos para Naive Bayes (excluye Sentiment con valores negativos)
        val trainNoNegDf: DataFrame = spark.createDataFrame(
          effectiveTrainNoNegRdd.map { case (id, label, vec) =>
            ModelInputRow(id, label, vec.asML, 1.0)
          }
        ).cache()

        val valNoNegDf: DataFrame = spark.createDataFrame(
          datasetNoNeg.validation.map { case (id, label, vec) =>
            ModelInputRow(id, label, vec.asML, 1.0)
          }
        ).cache()

        val testNoNegDf: DataFrame = spark.createDataFrame(
          datasetNoNeg.test.map { case (id, label, vec) =>
            ModelInputRow(id, label, vec.asML, 1.0)
          }
        ).cache()

        val dimReal = dataset.dimension

        for (modelKey <- modelsToRun) {
          println("\n" + "-" * 75)
          println(s"Ejecutando: $targetName — Modelo: $modelKey")
          println("-" * 75)

          val t0Model = System.currentTimeMillis()

          try {
            // Configuración estricta de estimadores según el baseline
            val (trainedModel, modelName) = modelKey match {
              case "lr" =>
                val cfg = Models.ModelConfig(
                  classifierType = Models.LogisticRegression,
                  weightCol = Some("class_weight")
                )
                val estimator = Models.buildLogisticRegression(cfg)
                (estimator.fit(trainDf), "LogisticRegression")

              case "nb" =>
                val cfg = Models.ModelConfig(
                  classifierType = Models.NaiveBayes,
                  weightCol = None
                )
                val estimator = Models.buildNaiveBayes(cfg)
                (estimator.fit(trainNoNegDf), "NaiveBayes")

              case "svc" =>
                val cfg = Models.ModelConfig(
                  classifierType = Models.LinearSVC,
                  weightCol = Some("class_weight")
                )
                val estimator = Models.buildOneVsRest(cfg, dimReal)
                cfg.weightCol.foreach(estimator.setWeightCol)
                (estimator.fit(trainDf), "LinearSVC")

              case "rf" =>
                val cfg = Models.ModelConfig(
                  classifierType = Models.RandomForest,
                  weightCol = None
                )
                val estimator = Models.buildRandomForest(cfg)
                (estimator.fit(trainDf), "RandomForest")

              case "mlp" =>
                val layers = Array(dimReal, 100, 50, numClasses)
                val cfg = Models.ModelConfig(
                  classifierType = Models.MLP,
                  mlpUserLayers = Some(layers),
                  weightCol = None
                )
                val estimator = Models.buildMLP(cfg, dimReal)
                (estimator.fit(trainDf), "MLP")
            }

            val trainTimeSec = (System.currentTimeMillis() - t0Model) / 1000.0
            val trainTimeMs = System.currentTimeMillis() - t0Model

            println(f"Entrenamiento de $modelName completado en $trainTimeSec%.2f s.")

            // Transformaciones en val y test (Spark ML)
            val inputValDf = if (modelKey == "nb") valNoNegDf else valDf
            val inputTestDf = if (modelKey == "nb") testNoNegDf else testDf

            val valPredictionsDf = trainedModel match {
              case ovr: OneVsRestModel => ovr.transform(inputValDf)
              case tr: org.apache.spark.ml.Model[_] => tr.transform(inputValDf)
            }

            val testPredictionsDf = trainedModel match {
              case ovr: OneVsRestModel => ovr.transform(inputTestDf)
              case tr: org.apache.spark.ml.Model[_] => tr.transform(inputTestDf)
            }

            // Frontera Spark ML -> RDD: extracción inmediata de pares (predicción, etiqueta) a RDD
            val valPredLabelsRDD = Evaluator.predictionAndLabelsRDD(valPredictionsDf)
            val testPredLabelsRDD = Evaluator.predictionAndLabelsRDD(testPredictionsDf)

            // Evaluación detallada mediante ambas rutas
            val detailedVal = Evaluator.evaluateDetailed(valPredictionsDf)
            val rddVal = Evaluator.computeRDDBasedMetrics(valPredLabelsRDD)

            val detailedTest = Evaluator.evaluateDetailed(testPredictionsDf)
            val rddTest = Evaluator.computeRDDBasedMetrics(testPredLabelsRDD)

            // Verificación de coincidencia de F1 macro entre ambas rutas
            val diffVal = math.abs(detailedVal.f1Macro - rddVal.getOrElse("f1_macro", Double.NaN))
            val diffTest = math.abs(detailedTest.f1Macro - rddTest.getOrElse("f1_macro", Double.NaN))
            val f1Match = diffVal <= 1e-6 && diffTest <= 1e-6

            println(f"Verificación F1 Macro (Val): Spark ML=${detailedVal.f1Macro}%.6f | RDD=${rddVal("f1_macro")}%.6f | Coincide: ${diffVal <= 1e-6} (diff=$diffVal%.2e)")
            println(f"Verificación F1 Macro (Test): Spark ML=${detailedTest.f1Macro}%.6f | RDD=${rddTest("f1_macro")}%.6f | Coincide: ${diffTest <= 1e-6} (diff=$diffTest%.2e)")

            // Impresión de métricas detalladas
            println(s"\nMétricas en Validación ($targetName - $modelName)")
            Evaluator.printMetrics(detailedVal, Some(labelMapping))

            println(s"\nMétricas en Prueba ($targetName - $modelName)")
            Evaluator.printMetrics(detailedTest, Some(labelMapping))
            Evaluator.saveMetrics(detailedVal, OutputDir, s"${targetName}_${modelName}", "val", spark)
            Evaluator.saveMetrics(detailedTest, OutputDir, s"${targetName}_${modelName}", "test", spark)

            //Persistencia de vectores de predicción para VAL y TEST
            val predDir = new java.io.File(OutputDir, "predictions")
            predDir.mkdirs()
            val hasProb = valPredictionsDf.columns.contains("probability")
            val colVector = if (hasProb) "probability" else "rawPrediction"

            def persistPreds(df: DataFrame, suffix: String): Unit = {
              val f = new java.io.File(predDir, s"${targetName}_${modelName}_${suffix}_predictions.csv")
              val pw = new java.io.PrintWriter(f, "UTF-8")
              try {
                pw.println("id,label,vector_type,values")
                val iter = df.select("id", "label", colVector).toLocalIterator()
                while (iter.hasNext) {
                  val row = iter.next()
                  val id = row.getLong(0)
                  val label = row.getDouble(1)
                  val vec = row.getAs[org.apache.spark.ml.linalg.Vector](2)
                  pw.println(s"$id,$label,$colVector,${vec.toArray.mkString(";")}")
                }
              } finally {
                pw.close()
              }
            }
            persistPreds(valPredictionsDf, "val")
            persistPreds(testPredictionsDf, "test")

            val hasWeights = modelKey == "lr" || modelKey == "svc"
            ModelComparison.logExperiment(
              ModelComparison.ExperimentResult(
                modelName = s"${targetName}_${modelName}",
                featureConfig = s"All_$dimReal",
                balanceConfig = if (hasWeights) "class_weights" else "none",
                metrics = detailedTest,
                trainingTimeMs = trainTimeMs
              ),
              OutputDir,
              spark
            )

            summaryRows += ExperimentSummaryRow(
              target = targetName,
              model = modelName,
              valF1Macro = Some(detailedVal.f1Macro),
              valAccuracy = Some(detailedVal.accuracy),
              testF1Macro = Some(detailedTest.f1Macro),
              testAccuracy = Some(detailedTest.accuracy),
              trainTimeSec = trainTimeSec,
              f1RoutesMatch = f1Match,
              status = "OK",
              errorMessage = None
            )

          } catch {
            case e: Throwable =>
              val elapsed = (System.currentTimeMillis() - t0Model) / 1000.0
              val literalError = Option(e.getMessage).getOrElse(e.toString)
              println(s"\n[FALLO OBSERVADO] Error durante el procesamiento de $targetName con $modelKey:")
              println(s"  Tipo de error: ${e.getClass.getName}")
              println(s"  Mensaje literal: $literalError")

              summaryRows += ExperimentSummaryRow(
                target = targetName,
                model = modelKey.toUpperCase,
                valF1Macro = None,
                valAccuracy = None,
                testF1Macro = None,
                testAccuracy = None,
                trainTimeSec = elapsed,
                f1RoutesMatch = false,
                status = "FAILED",
                errorMessage = Some(literalError)
              )
          }
        }

        trainDf.unpersist()
        valDf.unpersist()
        testDf.unpersist()
        trainNoNegDf.unpersist()
        valNoNegDf.unpersist()
        testNoNegDf.unpersist()
        if (effectiveTrainRdd ne dataset.train) effectiveTrainRdd.unpersist()
        if (effectiveTrainNoNegRdd ne datasetNoNeg.train) effectiveTrainNoNegRdd.unpersist()
      }

      val totalElapsed = (System.currentTimeMillis() - t0Total) / 1000.0
      println("TABLA CONSOLIDADA DE RESULTADOS (10 CASOS: 2 OBJETIVOS × 5 MODELOS)")
      println(f"${"Objetivo"}%-10s | ${"Modelo"}%-18s | ${"Val F1-Macro"}%-13s | ${"Val Acc"}%-9s | ${"Test F1-Macro"}%-14s | ${"Test Acc"}%-9s | ${"Tiempo(s)"}%-9s | ${"Estado"}%-8s")

      summaryRows.foreach { r =>
        val sValF1 = r.valF1Macro.map(v => f"$v%10.4f").getOrElse("     N/A  ")
        val sValAcc = r.valAccuracy.map(v => f"$v%7.4f").getOrElse("   N/A  ")
        val sTestF1 = r.testF1Macro.map(v => f"$v%10.4f").getOrElse("     N/A  ")
        val sTestAcc = r.testAccuracy.map(v => f"$v%7.4f").getOrElse("   N/A  ")
        val sTime = f"${r.trainTimeSec}%7.2f s"

        println(f"${r.target}%-10s | ${r.model}%-18s | $sValF1%-13s | $sValAcc%-9s | $sTestF1%-14s | $sTestAcc%-9s | $sTime%-9s | ${r.status}%-8s")
      }
      println(f"Tiempo Total de la Sesión: $totalElapsed%.2f s (${totalElapsed / 60.0}%.2f min)")
      println(s"Resultados y métricas persistidos en: $OutputDir/")

      //Reporte
      val failedCases = summaryRows.filter(_.status == "FAILED")
      if (failedCases.nonEmpty) {
        println("\n--- Detalle de Errores Literales Observados ---")
        failedCases.foreach { f =>
          println(s"[${f.target} - ${f.model}]:")
          println(s"  ${f.errorMessage.getOrElse("Sin mensaje")}")
        }
      }
    } finally {
      spark.stop()
    }
  }
}
