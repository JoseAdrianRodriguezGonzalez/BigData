package features
import org.apache.spark.sql.{DataFrame, SparkSession, Row}
import org.apache.spark.sql.functions._
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.types.StructType
import java.io.{File, BufferedWriter, OutputStreamWriter, FileOutputStream}
import java.nio.file.{Files, StandardCopyOption}
import DataDocuments.NGramExperimentSummary

// Extracción, benchmark y exportación de n-gramas de palabras vía RDD
object WordNGramRunner {

  val DefaultPreviewLimit: Int = 5

  // Configuraciones
  val BenchmarkConfigs: Seq[NGramConfig] = Seq(
    NGramConfig.Unigram,
    NGramConfig.Bigram,
    NGramConfig.Trigram,
    NGramConfig.UnigramBigram,
    NGramConfig.UnigramBigramTrigram
  )

  // Metricas
  case class ExtendedSummaryRow(
      datasetType: String,
      configurationName: String,
      orders: String,
      reviewsProcessed: Long,
      totalOccurrences: Long,
      distinctTerms: Long,
      elapsedTimeMs: Long,
      elapsedTimeSec: Double
  )

  // CSV limpio
  def exportCsvClean(
      lines: Seq[String],
      outputPath: String,
      header: String
  ): Unit = {
    val destFile = new File(outputPath)
    val parentDir = destFile.getParentFile
    if (!parentDir.exists()) {
      parentDir.mkdirs()
    }

    val stagingFile = new File(parentDir, s"_staging_${destFile.getName}")
    if (stagingFile.exists()) stagingFile.delete()

    val writer = new BufferedWriter(new OutputStreamWriter(new FileOutputStream(stagingFile), "UTF-8"))
    try {
      writer.write(header + "\n")
      for (line <- lines) {
        writer.write(line + "\n")
      }
    } finally {
      writer.close()
    }

    try {
      Files.move(stagingFile.toPath, destFile.toPath, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
    } catch {
      case _: Exception =>
        Files.move(stagingFile.toPath, destFile.toPath, StandardCopyOption.REPLACE_EXISTING)
    }
  }

  // Columnas de identificacion, conteos totales y vistas previas delimitadas
  def projectFeaturesForExport(
      dfTransformed: DataFrame,
      previewLimit: Int = DefaultPreviewLimit
  ): DataFrame = {
    // Genera preview de terminos delimitados por punto y coma sin alterar los conteos completos
    val previewUdf = udf((tokens: Seq[String], limit: Int) => {
      if (tokens == null || tokens.isEmpty) ""
      else tokens.take(limit).mkString("; ")
    })

    val hasPolarity = dfTransformed.columns.contains("Polarity")
    val hasType = dfTransformed.columns.contains("Type")

    val polarityCol = if (hasPolarity) col("Polarity") else lit(0.0).as("Polarity")
    val typeCol = if (hasType) col("Type") else lit("").as("Type")

    dfTransformed.select(
      col("id"),
      polarityCol,
      typeCol,
      when(col("unigrams").isNull, lit(0)).otherwise(size(col("unigrams"))).as("unigram_count"),
      when(col("bigrams").isNull, lit(0)).otherwise(size(col("bigrams"))).as("bigram_count"),
      when(col("trigrams").isNull, lit(0)).otherwise(size(col("trigrams"))).as("trigram_count"),
      previewUdf(col("unigrams"), lit(previewLimit)).as("unigrams_preview"),
      previewUdf(col("bigrams"), lit(previewLimit)).as("bigrams_preview"),
      previewUdf(col("trigrams"), lit(previewLimit)).as("trigrams_preview")
    )
  }

  // Resultados por reseña operando con DataFrame resultante de RDD
  def exportFeaturesPerReviewCsv(
      dfTransformed: DataFrame,
      outputPath: String,
      previewLimit: Int = DefaultPreviewLimit
  ): Long = {
    val destFile = new File(outputPath)
    val parentDir = destFile.getParentFile
    if (!parentDir.exists()) {
      parentDir.mkdirs()
    }

    val stagingFile = new File(parentDir, s"_staging_${destFile.getName}")
    if (stagingFile.exists()) stagingFile.delete()

    def escape(str: String): String = {
      if (str == null) ""
      else if (str.contains(",") || str.contains("\"") || str.contains("\n") || str.contains("\r")) {
        "\"" + str.replace("\"", "\"\"") + "\""
      } else {
        str
      }
    }

    val projectedDf = projectFeaturesForExport(dfTransformed, previewLimit).orderBy("id")

    val writer = new BufferedWriter(new OutputStreamWriter(new FileOutputStream(stagingFile), "UTF-8"))
    var exportedCount = 0L
    try {
      writer.write("id,Polarity,Type,unigram_count,bigram_count,trigram_count,unigrams_preview,bigrams_preview,trigrams_preview\n")

      val iter = projectedDf.toLocalIterator()
      while (iter.hasNext) {
        val row = iter.next()
        val id = row.getLong(0)
        val polarity = row.getDouble(1)
        val docType = if (row.isNullAt(2)) "" else row.getString(2)
        val uCount = if (row.isNullAt(3)) 0 else row.getInt(3)
        val bCount = if (row.isNullAt(4)) 0 else row.getInt(4)
        val tCount = if (row.isNullAt(5)) 0 else row.getInt(5)
        val uPreview = if (row.isNullAt(6)) "" else row.getString(6)
        val bPreview = if (row.isNullAt(7)) "" else row.getString(7)
        val tPreview = if (row.isNullAt(8)) "" else row.getString(8)

        val line = s"$id,$polarity,${escape(docType)},$uCount,$bCount,$tCount,${escape(uPreview)},${escape(bPreview)},${escape(tPreview)}"
        writer.write(line + "\n")
        exportedCount += 1
      }
    } finally {
      writer.close()
    }

    try {
      Files.move(stagingFile.toPath, destFile.toPath, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING)
    } catch {
      case _: Exception =>
        Files.move(stagingFile.toPath, destFile.toPath, StandardCopyOption.REPLACE_EXISTING)
    }

    exportedCount
  }

  // Benchmark sobre un RDD o DataFrame con n-gramas
  def runBenchmarkOnExtracted(
      dfAll: DataFrame,
      totalRecords: Long,
      datasetLabel: String
  ): Seq[ExtendedSummaryRow] = {
    println(s"\nEvaluando métricas agregadas sobre $datasetLabel ($totalRecords registros) ---")

    BenchmarkConfigs.map { config =>
      val colName = config match {
        case NGramConfig.Unigram => "unigrams"
        case NGramConfig.Bigram => "bigrams"
        case NGramConfig.Trigram => "trigrams"
        case NGramConfig.UnigramBigram => "unigrams_bigrams"
        case NGramConfig.UnigramBigramTrigram => "unigrams_bigrams_trigrams"
      }
      println(s"Evaluando configuración: ${config.description} (columna: $colName)...")

      val t0 = System.currentTimeMillis()
      val occurrences = WordNGramExtractor.countOccurrences(dfAll, colName)
      val distinctCount = WordNGramExtractor.countDistinctTerms(dfAll, colName)
      val elapsedMs = System.currentTimeMillis() - t0
      val elapsedSec = elapsedMs / 1000.0

      println(f"Ocurrencias totales: $occurrences%,d | Vocabulario único: $distinctCount%,d | Tiempo: $elapsedSec%.2f s")

      ExtendedSummaryRow(
        datasetType = datasetLabel,
        configurationName = config.name,
        orders = config.orders.mkString("+"),
        reviewsProcessed = totalRecords,
        totalOccurrences = occurrences,
        distinctTerms = distinctCount,
        elapsedTimeMs = elapsedMs,
        elapsedTimeSec = elapsedSec
      )
    }
  }

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("WordNGramOfficialRunner")
      .master("local[*]")
      .config("spark.driver.memory", "4g")
      .config("spark.sql.adaptive.enabled", "true")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    val datasetPath = FeatureEngineeringRunner.resolveDatasetPath()
    val outputDir = "info_data/feature_engineering"
    val summaryCsvPath = s"$outputDir/ngram_configurations_summary.csv"
    val sampleCsvPath = s"$outputDir/ngram_features_sample_500.csv"
    val fullCsvPath = s"$outputDir/ngram_features_full.csv"
    println(s"Dataset origen: $datasetPath")
    println(s"Directorio de salida: $outputDir")

    try {
      val dfRaw = spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("multiLine", "true")
        .option("escape", "\"")
        .csv(datasetPath)

      // Asignación determinista de ID mediante RDD
      val (rddWithId, schemaWithId) = FeatureEngineeringRunner.ensureDeterministicIdRDD(dfRaw.rdd, dfRaw.schema, spark)
      val cachedRddWithId = rddWithId.cache()
      val totalRows = cachedRddWithId.count()
      println(s"Total de registros disponibles en dataset: $totalRows")

      val dfWithId = spark.createDataFrame(cachedRddWithId, schemaWithId)

      // 500 registros vía RDD / Filtro RDD utilizando índice ordinal seguro (row.getLong(0))
      println("\nProcesando muestra oficial de 500 registros vía RDD")
      val sampleRdd = cachedRddWithId.filter(row => row.getLong(0) < 500L).cache()
      val sampleDf = spark.createDataFrame(sampleRdd, schemaWithId)

      val sampleAll = WordNGramExtractor.extractAllConfigurations(sampleDf, textCol = "Review").cache()
      val sampleCount = sampleAll.count()

      val sampleResults = runBenchmarkOnExtracted(sampleAll, sampleCount, "sample_500")

      println(s"\nExportando muestra representativa de 500 registros a: $sampleCsvPath")
      val t0SampleExp = System.currentTimeMillis()
      val sampleExported = exportFeaturesPerReviewCsv(sampleAll, sampleCsvPath, DefaultPreviewLimit)
      val timeSampleExp = (System.currentTimeMillis() - t0SampleExp) / 1000.0
      println(f"  Archivo de muestra generado: $sampleCsvPath ($sampleExported%,d registros) en $timeSampleExp%.2f s")

      sampleAll.unpersist()
      sampleDf.unpersist()
      sampleRdd.unpersist()

      // Dataset completo
      val (fullResults, fullExported) = if (args.contains("--only-sample")) {
        (Seq.empty[ExtendedSummaryRow], 0L)
      } else {
        println(s"\nProcesando dataset completo ($totalRows registros) vía RDD")
        val t0ExtractFull = System.currentTimeMillis()
        val fullDf = spark.createDataFrame(cachedRddWithId, schemaWithId)
        val fullAll = WordNGramExtractor.extractAllConfigurations(fullDf, textCol = "Review").cache()
        fullAll.count()
        val timeExtractFull = (System.currentTimeMillis() - t0ExtractFull) / 1000.0
        println(f"  Extracción paralela de n-gramas completada en $timeExtractFull%.2f s")

        val fResults = runBenchmarkOnExtracted(fullAll, totalRows, "full_dataset")

        println(s"\nExportando dataset completo por reseña a: $fullCsvPath")
        val t0FullExp = System.currentTimeMillis()
        val fExported = exportFeaturesPerReviewCsv(fullAll, fullCsvPath, DefaultPreviewLimit)
        val timeFullExp = (System.currentTimeMillis() - t0FullExp) / 1000.0
        println(f"Archivo completo generado: $fullCsvPath ($fExported%,d registros) en $timeFullExp%.2f s")

        fullAll.unpersist()
        (fResults, fExported)
      }

      cachedRddWithId.unpersist()

      // Resumen
      val allResults = sampleResults ++ fullResults
      val csvLines = allResults.map { r =>
        s"${r.datasetType},${r.configurationName},${r.orders},${r.reviewsProcessed},${r.totalOccurrences},${r.distinctTerms},${r.elapsedTimeMs},${r.elapsedTimeSec}"
      }
      val header = "dataset_type,configuration_name,orders,reviews_processed,total_occurrences,distinct_terms,elapsed_time_ms,elapsed_time_sec"

      exportCsvClean(csvLines, summaryCsvPath, header)
      println(s"\nResumen de configuraciones guardado exitosamente en: $summaryCsvPath")

      // Resumen en consola
      println(f"${"Dataset"}%-14s | ${"Configuración"}%-24s | ${"Órdenes"}%-8s | ${"Registros"}%-10s | ${"Ocurrencias"}%-14s | ${"Vocabulario"}%-12s | ${"Tiempo (s)"}%-10s")
      println("-" * 105)
      for (r <- allResults) {
        println(f"${r.datasetType}%-14s | ${r.configurationName}%-24s | ${r.orders}%-8s | ${r.reviewsProcessed}%-10d | ${r.totalOccurrences}%-14d | ${r.distinctTerms}%-12d | ${r.elapsedTimeSec}%-10.2f")
      }
      println(s"Artefactos generados:")
      println(s"  1. $summaryCsvPath (${allResults.length} configuraciones)")
      println(s"  2. $sampleCsvPath ($sampleExported registros)")
      if (!args.contains("--only-sample")) {
        println(s"  3. $fullCsvPath ($fullExported registros)")
      }
    } finally {
      spark.stop()
    }
  }
}
