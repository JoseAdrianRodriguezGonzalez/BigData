package inference
import org.apache.spark.sql.{DataFrame, SparkSession, Row}
import org.apache.spark.rdd.RDD
import org.apache.spark.mllib.linalg.Vector
import org.apache.spark.ml.linalg.Vectors
import org.apache.spark.ml.classification._
import org.apache.spark.ml.feature.StandardScalerModel
import features.selection.FeatureSelectionModel
import training.{FeaturePipelines, DatasetAssembler, FeatureFamily, PartitionFeatureData}
import DataDocuments.Document
import java.io.{File, BufferedWriter, OutputStreamWriter, FileOutputStream}
import java.nio.charset.StandardCharsets

object PredictRunner {

  case class PredictionInputRow(
      id: Long,
      features: org.apache.spark.ml.linalg.Vector
  )

  case class MetaRow(
      id: Long,
      features: org.apache.spark.ml.linalg.Vector
  )

  //Modelos Base (LR, SVC, NB, RF)
  val BaseModels = Seq(
    "LogisticRegression",
    "LinearSVC",
    "NaiveBayes",
    "RandomForest_Weighted"
  )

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

  def resolveMajorityClasses(modelsDir: String): (Int, String) = {
    val artifactPath = "majority_classes.bin"
    if (ModelStore.exists(artifactPath)) {
      val config = ModelStore.load[MajorityConfig](artifactPath)
      println(s"[Fallback] Clases mayoritarias cargadas desde artefacto: Polarity=${config.majorityPolarity}, Type=${config.majorityType}")
      (config.majorityPolarity, config.majorityType)
    } else {
      val polFile = new File("info_data/distribucion/tabla_polarity.csv")
      val typFile = new File("info_data/distribucion/tabla_type.csv")

      val majPol = if (polFile.exists()) {
        val lines = scala.io.Source.fromFile(polFile, "UTF-8").getLines().drop(1).map(_.trim).filter(_.nonEmpty).toSeq
        val countRows = lines.flatMap { l =>
          val p = l.split(",")
          try { Some((p(0).toDouble.toInt, p(1).toLong)) } catch { case _: Exception => None }
        }
        if (countRows.nonEmpty) countRows.maxBy(_._2)._1 else 5
      } else 5

      val majTyp = if (typFile.exists()) {
        val lines = scala.io.Source.fromFile(typFile, "UTF-8").getLines().drop(1).map(_.trim).filter(_.nonEmpty).toSeq
        val countRows = lines.flatMap { l =>
          val p = l.split(",")
          try { Some((p(0).trim, p(1).toLong)) } catch { case _: Exception => None }
        }
        if (countRows.nonEmpty) countRows.maxBy(_._2)._1 else "Restaurant"
      } else "Restaurant"

      val config = MajorityConfig(majPol, majTyp)
      ModelStore.save(config, artifactPath)
      println(s"[Fallback] Clases mayoritarias resueltas desde datos y persistidas en models: Polarity=$majPol, Type=$majTyp")
      (majPol, majTyp)
    }
  }

  def main(args: Array[String]): Unit = {
    var inputPath: String = null
    var outputPath: String = null
    var modelsDir: String = "models"
    var includeId: Boolean = false

    var i = 0
    while (i < args.length) {
      args(i) match {
        case "--input" if i + 1 < args.length =>
          inputPath = args(i + 1)
          i += 2
        case "--output" if i + 1 < args.length =>
          outputPath = args(i + 1)
          i += 2
        case "--models-dir" if i + 1 < args.length =>
          modelsDir = args(i + 1)
          i += 2
        case "--include-id" =>
          includeId = true
          i += 1
        case other =>
          i += 1
      }
    }

    require(inputPath != null, "Parámetro obligatorio faltante: --input <ruta_al_csv>")
    require(outputPath != null, "Parámetro obligatorio faltante: --output <ruta_de_salida_csv>")

    println("=" * 80)
    println("INICIANDO PROCESO DE PREDICCIÓN / CALIFICACIÓN (inference.PredictRunner)")
    println(s"  Archivo de entrada : $inputPath")
    println(s"  Archivo de salida  : $outputPath")
    println(s"  Directorio modelos : $modelsDir")
    println("=" * 80)

    val startTime = System.currentTimeMillis()
    ModelStore.baseDir = modelsDir

    val spark = SparkSession.builder()
      .appName("PredictRunner")
      .master("local[*]")
      .config("spark.driver.memory", "16g")
      .config("spark.driver.maxResultSize", "4g")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    try {
      //Cargar CSV 
      val rawDf = spark.read
        .option("header", "true")
        .option("inferSchema", "false")
        .option("multiLine", "true")
        .option("escape", "\"")
        .csv(inputPath)

      //Detección insensible a mayúsculas y tolerante
      val cleanCols = rawDf.columns.map(c => c.replace("\uFEFF", "").trim)
      val revColOpt = rawDf.columns.find(c => c.replace("\uFEFF", "").trim.equalsIgnoreCase("Review"))
      val revColName = revColOpt.getOrElse(
        throw new IllegalArgumentException(
          s"Error crítico: Columna obligatoria 'Review' no encontrada en el CSV de entrada. " +
          s"Columnas detectadas: [${cleanCols.mkString(", ")}]"
        )
      )

      val revColIndex = rawDf.schema.fieldIndex(revColName)

      //Asignar ID 
      val indexedRows = rawDf.rdd.zipWithIndex().map { case (row, idx) =>
        val isNull = row.isNullAt(revColIndex)
        val textVal = if (isNull) null else row.getString(revColIndex)
        (idx, textVal)
      }.cache()

      val totalInputRows = indexedRows.count()
      println(s"Total de filas leídas: $totalInputRows")

      //Filtrar filas válidas vs vacías/nulas
      val emptyOrNull = indexedRows.filter { case (_, text) => text == null || text.trim.isEmpty }
      val validRows = indexedRows.filter { case (_, text) => text != null && text.trim.nonEmpty }.cache()
      val validCount = validRows.count()
      val emptyCount = totalInputRows - validCount
      println(s"Filas con texto válido: $validCount | Filas vacías/nulas (fallback): $emptyCount")

      //Cargar clase mayoritaria real desde artefactos / datos de distribución
      val (majPolarity, majType) = resolveMajorityClasses(modelsDir)

      //Fallback a clase mayoritaria real (Polarity = majPolarity, Type = majType)
      val fallbackPreds: RDD[(Long, (Int, String))] = emptyOrNull.map { case (idx, _) =>
        (idx, (majPolarity, majType))
      }

      val allFinalPreds: RDD[(Long, (Int, String))] = if (validCount == 0L) {
        fallbackPreds
      } else {
        //Documentos de valid/test para el extractor de RDD
        val validDocsRDD = validRows.map { case (idx, text) =>
          Document(
            id = idx,
            title = "",
            text = text,
            polarity = majPolarity.toDouble,
            town = "",
            region = "",
            documentType = majType
          )
        }.cache()

        println("\nCargando preprocesadores")
        val numScaler = ModelStore.load[FeaturePipelines.ScaleModel]("preprocessors/num_scaler.bin")
        val sentScaler = ModelStore.load[FeaturePipelines.ScaleModel]("preprocessors/sent_scaler.bin")
        val uniModel = ModelStore.load[FeaturePipelines.SublinearTfIdfModel]("preprocessors/uni_model.bin")
        val biModel = ModelStore.load[FeaturePipelines.SublinearTfIdfModel]("preprocessors/bi_model.bin")

        println("Extrayendo características numéricas y de sentimiento")
        val numFeats = numScaler.transformRDD(FeaturePipelines.extractNumericalFeatures(validDocsRDD)).cache()
        val sentFeats = sentScaler.transformRDD(FeaturePipelines.extractSentimentFeatures(validDocsRDD)).cache()

        println("Tokenizando y calculando TF-IDF unigramas y bigramas")
        val uniTokens = FeaturePipelines.tokenizeUnigrams(validDocsRDD).cache()
        val biTokens = FeaturePipelines.tokenizeBigrams(validDocsRDD).cache()
        val uniTfidf = uniModel.computeTfidfRDD(uniTokens).cache()
        val biTfidf = biModel.computeTfidfRDD(biTokens).cache()

        //Función de inferencia para un target específico
        def runInferenceForTarget(targetName: String, numClasses: Int): RDD[(Long, Int)] = {
          println(s"\n--- Procesando inferencia para objetivo: $targetName (4 Modelos Base) ---")
          val chiUni = ModelStore.load[FeatureSelectionModel](s"preprocessors/${targetName}_chi_uni.bin")
          val chiBi = ModelStore.load[FeatureSelectionModel](s"preprocessors/${targetName}_chi_bi.bin")

          val selUni = FeaturePipelines.applySelection(uniTfidf, chiUni).cache()
          val selBi = FeaturePipelines.applySelection(biTfidf, chiBi).cache()

          //Ensamblado de vectores (All y NoNeg)
          val allRDD = numFeats.join(sentFeats).join(selUni).join(selBi).map {
            case (id, (((num, sent), uni), bi)) =>
              val totalArr = num.toArray ++ sent.toArray ++ uni.toArray ++ bi.toArray
              (id, Vectors.dense(totalArr))
          }.cache()

          val noNegRDD = numFeats.join(selUni).join(selBi).map {
            case (id, ((num, uni), bi)) =>
              val totalArr = num.toArray ++ uni.toArray ++ bi.toArray
              (id, Vectors.dense(totalArr))
          }.cache()

          val allDf = spark.createDataFrame(allRDD.map(x => PredictionInputRow(x._1, x._2))).cache()
          val noNegDf = spark.createDataFrame(noNegRDD.map(x => PredictionInputRow(x._1, x._2))).cache()

          //Modelos base
          println(s"Cargando 4 modelos base para $targetName")
          val lr = ModelStore.load[LogisticRegressionModel](s"base_models/${targetName}_LogisticRegression.bin")
          val svc = ModelStore.load[OneVsRestModel](s"base_models/${targetName}_LinearSVC.bin")
          val nb = ModelStore.load[NaiveBayesModel](s"base_models/${targetName}_NaiveBayes.bin")
          val rf = ModelStore.load[RandomForestClassificationModel](s"base_models/${targetName}_RandomForest_Weighted.bin")

          //Generar predicciones de modelos base
          val lrPred = lr.transform(allDf).select("id", "probability").rdd.map(r => (r.getLong(0), (0, r.getAs[org.apache.spark.ml.linalg.Vector](1).toArray)))
          val svcPred = svc.transform(allDf).select("id", "rawPrediction").rdd.map(r => (r.getLong(0), (1, r.getAs[org.apache.spark.ml.linalg.Vector](1).toArray)))
          val nbPred = nb.transform(noNegDf).select("id", "probability").rdd.map(r => (r.getLong(0), (2, r.getAs[org.apache.spark.ml.linalg.Vector](1).toArray)))
          val rfPred = rf.transform(allDf).select("id", "probability").rdd.map(r => (r.getLong(0), (3, r.getAs[org.apache.spark.ml.linalg.Vector](1).toArray)))

          //Concatenación del meta-vector en orden estricto: LR, SVC, NB, RF
          val metaVecsRDD = spark.sparkContext.union(Seq(lrPred, svcPred, nbPred, rfPred))
            .groupByKey()
            .map { case (id, iter) =>
              val sorted = iter.toSeq.sortBy(_._1)
              val concatenated = sorted.flatMap(_._2).toArray
              (id, Vectors.dense(concatenated))
            }.cache()

          val metaDf = spark.createDataFrame(metaVecsRDD.map(x => MetaRow(x._1, x._2))).cache()

          //Cargar meta-escalador y meta-modelo
          println(s"Cargando meta-escalador y meta-modelo para $targetName...")
          val metaScaler = ModelStore.load[StandardScalerModel](s"meta_models/${targetName}_meta_scaler.bin")
          val metaConfig = ModelStore.load[MetaConfig](s"meta_models/${targetName}_meta_config.bin")
          val metaLR = ModelStore.load[LogisticRegressionModel](s"meta_models/${targetName}_meta_model.bin")

          val metaScaledDf = metaScaler.transform(metaDf)
            .drop("features")
            .withColumnRenamed("scaledFeatures", "features")
            .cache()

          val classPreds: RDD[(Long, Int)] = metaLR.transform(metaScaledDf).select("id", "probability").rdd.map { r =>
            val id = r.getLong(0)
            val probs = r.getAs[org.apache.spark.ml.linalg.Vector](1).toArray
            val c = if (metaConfig.useWeights) argmaxWeighted(probs, metaConfig.weights) else argmax(probs)
            (id, c)
          }

          //Limpieza de memoria intermedia
          allDf.unpersist()
          noNegDf.unpersist()
          allRDD.unpersist()
          noNegRDD.unpersist()
          selUni.unpersist()
          selBi.unpersist()
          metaVecsRDD.unpersist()
          metaDf.unpersist()
          metaScaledDf.unpersist()

          classPreds.cache()
        }

        //Ejecutar inferencia para Polarity
        val polarityPreds = runInferenceForTarget("Polarity", 5).mapValues(c => c + 1).cache()

        //Ejecutar inferencia para Type
        val typePreds = runInferenceForTarget("Type", 3).mapValues {
          case 0 => "Hotel"
          case 1 => "Restaurant"
          case 2 => "Attractive"
          case other => majType
        }.cache()

        val validCombined = polarityPreds.join(typePreds).map { case (id, (pol, typ)) =>
          (id, (pol, typ))
        }

        fallbackPreds.union(validCombined)
      }

      //CSV
      val outFile = new File(outputPath)
      val parentDir = outFile.getParentFile
      if (parentDir != null && !parentDir.exists()) {
        parentDir.mkdirs()
      }

      println(s"\nEscribiendo salida: $outputPath")
      val fos = new FileOutputStream(outFile)
      val writer = new BufferedWriter(new OutputStreamWriter(fos, StandardCharsets.UTF_8))

      val (writerConIdOpt, fosConIdOpt, conIdPathOpt) = if (!includeId && outFile.getName.equalsIgnoreCase("ADRIAN.csv")) {
        val f = new File(parentDir, "ADRIAN_ID.csv")
        println(s"Escribiendo simultáneamente versión con ID en: ${f.getAbsolutePath} ...")
        val fosId = new FileOutputStream(f)
        (Some(new BufferedWriter(new OutputStreamWriter(fosId, StandardCharsets.UTF_8))), Some(fosId), Some(f.getAbsolutePath))
      } else {
        (None, None, None)
      }

      var writtenCount = 0L

      try {
        if (includeId) {
          writer.write("ID,Polarity,Type\n")
        } else {
          writer.write("Polarity,Type\n")
        }
        writerConIdOpt.foreach(_.write("ID,Polarity,Type\n"))

        val iter = allFinalPreds.sortByKey(ascending = true).toLocalIterator
        while (iter.hasNext) {
          val (rowId, (pol, typ)) = iter.next()
          if (includeId) {
            writer.write(s"$rowId,$pol,$typ\n")
          } else {
            writer.write(s"$pol,$typ\n")
          }
          writerConIdOpt.foreach(_.write(s"$rowId,$pol,$typ\n"))
          writtenCount += 1L
        }
      } finally {
        writer.close()
        fos.close()
        writerConIdOpt.foreach(_.close())
        fosConIdOpt.foreach(_.close())
      }

      val totalTimeSec = (System.currentTimeMillis() - startTime) / 1000.0
      val msPerRow = if (writtenCount > 0) (totalTimeSec * 1000.0) / writtenCount else 0.0

      println(f"PROCESO DE CALIFICACIÓN")
      println(f"Filas procesadas : $writtenCount (esperado: $totalInputRows)")
      println(f"Tiempo total     : $totalTimeSec%.2f s")
      println(f"Tiempo por fila  : $msPerRow%.2f ms/reseña")
      println(s"Archivo generado : ${outFile.getAbsolutePath}")
      conIdPathOpt.foreach(p => println(s"  Archivo con ID: $p"))
      require(writtenCount == totalInputRows, s"Error crítico: Filas escritas ($writtenCount) != Filas leídas ($totalInputRows)")
    } finally {
      spark.stop()
    }
  }
}
