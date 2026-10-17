package features
import org.apache.spark.sql.{SparkSession, DataFrame, Row}
import org.apache.spark.sql.types.{StructType, StructField, LongType}
import org.apache.spark.sql.functions._
import org.apache.spark.rdd.RDD
import java.io.{File, BufferedWriter, OutputStreamWriter, FileOutputStream}
import java.nio.file.{Files, StandardCopyOption}

object FeatureEngineeringRunner {

  val LexicalColsToExport: Seq[String] = Seq(
    "id",
    "Polarity",
    "Type",
    "total_tokens",
    "unique_tokens",
    "avg_word_length",
    "max_word_length",
    "long_word_count",
    "stopword_count",
    "stopword_ratio",
    "ttr"
  )

  val SyntacticColsToExport: Seq[String] = Seq(
    "id",
    "Polarity",
    "Type",
    "pronoun_ratio",
    "verb_ratio",
    "adjective_ratio",
    "adverb_ratio",
    "noun_ratio"
  )

  val StructuralColsToExport: Seq[String] = Seq(
    "id",
    "Polarity",
    "Type",
    "char_length",
    "uppercase_ratio",
    "punctuation_ratio",
    "exclamation_ratio",
    "question_ratio",
    "emphasis_score"
  )

  // Resuelve la ruta del dataset verificando su existencia o lanza excepción descriptiva
  def resolveDatasetPath(
      primary: String = "data/restmex.csv",
      fallback: String = "data/Rest-Mex_2025_train.csv"
  ): String = {
    if (new File(primary).exists()) {
      primary
    } else if (new File(fallback).exists()) {
      fallback
    } else {
      throw new java.io.FileNotFoundException(
        s"No se encontró el dataset en '$primary' ni en '$fallback'. Por favor coloque el archivo en una de esas ubicaciones."
      )
    }
  }

  // Asigna un identificador determinista y reproducible basado en el orden físico del dataset (Trabajando con RDD)
  def ensureDeterministicId(dfRaw: DataFrame, spark: SparkSession): DataFrame = {
    if (dfRaw.columns.contains("id")) {
      dfRaw
    } else {
      val rddWithId: RDD[Row] = dfRaw.rdd.zipWithIndex().map { case (row, index) =>
        Row.fromSeq(index +: row.toSeq)
      }
      val newSchema = StructType(
        StructField("id", LongType, nullable = false) +: dfRaw.schema.fields
      )
      spark.createDataFrame(rddWithId, newSchema)
    }
  }

  // Versión puramente basada en RDD para asignar ID si se prefiere entrar y salir con RDD
  def ensureDeterministicIdRDD(rddRaw: RDD[Row], schema: StructType, spark: SparkSession): (RDD[Row], StructType) = {
    if (schema.fieldNames.contains("id")) {
      (rddRaw, schema)
    } else {
      val rddWithId = rddRaw.zipWithIndex().map { case (row, index) =>
        Row.fromSeq(index +: row.toSeq)
      }
      val newSchema = StructType(
        StructField("id", LongType, nullable = false) +: schema.fields
      )
      (rddWithId, newSchema)
    }
  }

  // Exporta un DataFrame/RDD a un archivo CSV
  def exportSingleCsv(
      df: DataFrame,
      outputPath: String,
      columnsToExport: Seq[String]
  ): Unit = {
    val destFile = new File(outputPath)
    val parentDir = destFile.getParentFile
    if (!parentDir.exists()) {
      parentDir.mkdirs()
    }

    val stagingFile = new File(parentDir, s"_staging_${destFile.getName}")
    if (stagingFile.exists()) stagingFile.delete()

    // Si id está en las columnas se ordena por id antes de iterar
    val orderedDf = if (columnsToExport.contains("id")) {
      df.orderBy("id")
    } else {
      df
    }

    // Escapa campos de texto si contienen coma, comilla o salto de línea
    def escapeField(value: Any): String = {
      if (value == null) ""
      else {
        val str = value.toString
        if (str.contains(",") || str.contains("\"") || str.contains("\n") || str.contains("\r")) {
          "\"" + str.replace("\"", "\"\"") + "\""
        } else {
          str
        }
      }
    }

    try {
      val writer = new BufferedWriter(new OutputStreamWriter(new FileOutputStream(stagingFile), "UTF-8"))
      try {
        writer.write(columnsToExport.mkString(",") + "\n")
        val selectedDf = orderedDf.select(columnsToExport.map(col): _*)
        val iter = selectedDf.toLocalIterator()
        while (iter.hasNext) {
          val row = iter.next()
          val line = (0 until columnsToExport.length).map { i =>
            escapeField(row.get(i))
          }.mkString(",")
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
    } catch {
      case ex: Throwable =>
        if (stagingFile.exists()) {
          stagingFile.delete()
        }
        throw ex
    }
  }

  // Muestra de 500 registros recibiendo y operando con RDDs
  def runSampleGenerationRDD(
      rddWithId: RDD[Row],
      schema: StructType,
      spark: SparkSession,
      outputDir: String
  ): (Long, Double, Double, Double) = {
    println("\n=== Generación Oficial de Muestra (500 registros) via RDD ===")
    
    // Filtrar mediante RDD utilizando índice ordinal seguro (row.getLong(0))
    val rddSample = rddWithId.filter(row => row.getLong(0) < 500L).cache()
    val sampleCount = rddSample.count()
    println(s"Registros en muestra: $sampleCount")

    val dfSample = spark.createDataFrame(rddSample, schema)

    // Extracción Léxica
    val t0Lex = System.currentTimeMillis()
    val lexicalExtractor = new LexicalFeatureExtractor()
    val dfLexSample = lexicalExtractor.extractDataFrame(dfSample, textCol = "Review", assembleVector = false)
    val lexSamplePath = s"$outputDir/lexical_features_sample_500.csv"
    exportSingleCsv(dfLexSample, lexSamplePath, LexicalColsToExport)
    val elapsedLex = (System.currentTimeMillis() - t0Lex) / 1000.0
    println(f"Archivo léxico generado: $lexSamplePath en $elapsedLex%.2f s.")

    // Extracción Sintáctica
    val t0Syn = System.currentTimeMillis()
    val syntacticExtractor = new SyntacticFeatureExtractor()
    val dfSynSample = syntacticExtractor.extractDataFrame(dfSample, textCol = "Review", assembleVector = false)
    val synSamplePath = s"$outputDir/syntactic_features_sample_500.csv"
    exportSingleCsv(dfSynSample, synSamplePath, SyntacticColsToExport)
    val elapsedSyn = (System.currentTimeMillis() - t0Syn) / 1000.0
    println(f"Archivo sintáctico generado: $synSamplePath en $elapsedSyn%.2f s.")

    // Extracción Estructural
    val t0Str = System.currentTimeMillis()
    val structuralExtractor = new StructuralFeatureExtractor()
    val dfStrSample = structuralExtractor.extractDataFrame(dfSample, textCol = "Review", assembleVector = false)
    val strSamplePath = s"$outputDir/structural_features_sample_500.csv"
    exportSingleCsv(dfStrSample, strSamplePath, StructuralColsToExport)
    val elapsedStr = (System.currentTimeMillis() - t0Str) / 1000.0
    println(f"Archivo estructural generado: $strSamplePath en $elapsedStr%.2f s.")

    (sampleCount, elapsedLex, elapsedSyn, elapsedStr)
  }

  // Compatibilidad con DataFrame
  def runSampleGeneration(
      dfWithId: DataFrame,
      outputDir: String
  ): (Long, Double, Double, Double) = {
    val spark = dfWithId.sparkSession
    runSampleGenerationRDD(dfWithId.rdd, dfWithId.schema, spark, outputDir)
  }

  def runSampleGeneration(
      spark: SparkSession,
      datasetPath: String,
      outputDir: String
  ): (Long, Double, Double, Double) = {
    val dfRaw = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .option("multiLine", "true")
      .option("escape", "\"")
      .csv(datasetPath)
    val dfWithId = ensureDeterministicId(dfRaw, spark)
    runSampleGeneration(dfWithId, outputDir)
  }

  // Dataset completo operando mediante RDD
  def runFullGenerationRDD(
      rddWithId: RDD[Row],
      schema: StructType,
      spark: SparkSession,
      outputDir: String
  ): (Long, Double, Double, Double) = {
    println("\n=== Generación Oficial del Dataset Completo via RDD ===")
    val cachedRdd = rddWithId.cache()
    val totalRecords = cachedRdd.count()
    println(s"Total de registros a procesar: $totalRecords")

    val dfFull = spark.createDataFrame(cachedRdd, schema)

    // Extracción Léxica Completa
    println("\nIniciando extracción de características léxicas completas...")
    val t0Lex = System.currentTimeMillis()
    val lexicalExtractor = new LexicalFeatureExtractor()
    val dfLexFull = lexicalExtractor.extractDataFrame(dfFull, textCol = "Review", assembleVector = false)
    val lexFullPath = s"$outputDir/lexical_features_full.csv"
    exportSingleCsv(dfLexFull, lexFullPath, LexicalColsToExport)
    val elapsedLex = (System.currentTimeMillis() - t0Lex) / 1000.0
    val rpsLex = if (elapsedLex > 0) totalRecords / elapsedLex else 0.0
    println(f"Archivo léxico completo generado: $lexFullPath ($totalRecords%,d filas) en $elapsedLex%.2f s ($rpsLex%,.0f reg/s).")

    // Extracción Sintáctica Completa
    println("\nIniciando extracción de características sintácticas completas...")
    val t0Syn = System.currentTimeMillis()
    val syntacticExtractor = new SyntacticFeatureExtractor()
    val dfSynFull = syntacticExtractor.extractDataFrame(dfFull, textCol = "Review", assembleVector = false)
    val synFullPath = s"$outputDir/syntactic_features_full.csv"
    exportSingleCsv(dfSynFull, synFullPath, SyntacticColsToExport)
    val elapsedSyn = (System.currentTimeMillis() - t0Syn) / 1000.0
    val rpsSyn = if (elapsedSyn > 0) totalRecords / elapsedSyn else 0.0
    println(f"Archivo sintáctico completo generado: $synFullPath ($totalRecords%,d filas) en $elapsedSyn%.2f s ($rpsSyn%,.0f reg/s).")

    // Extracción Estructural Completa
    println("\nIniciando extracción de características estructurales completas...")
    val t0Str = System.currentTimeMillis()
    val structuralExtractor = new StructuralFeatureExtractor()
    val dfStrFull = structuralExtractor.extractDataFrame(dfFull, textCol = "Review", assembleVector = false)
    val strFullPath = s"$outputDir/structural_features_full.csv"
    exportSingleCsv(dfStrFull, strFullPath, StructuralColsToExport)
    val elapsedStr = (System.currentTimeMillis() - t0Str) / 1000.0
    val rpsStr = if (elapsedStr > 0) totalRecords / elapsedStr else 0.0
    println(f"Archivo estructural completo generado: $strFullPath ($totalRecords%,d filas) en $elapsedStr%.2f s ($rpsStr%,.0f reg/s).")

    (totalRecords, elapsedLex, elapsedSyn, elapsedStr)
  }

  def runFullGeneration(
      dfWithId: DataFrame,
      outputDir: String
  ): (Long, Double, Double, Double) = {
    val spark = dfWithId.sparkSession
    runFullGenerationRDD(dfWithId.rdd, dfWithId.schema, spark, outputDir)
  }

  def runFullGeneration(
      spark: SparkSession,
      datasetPath: String,
      outputDir: String
  ): (Long, Double, Double, Double) = {
    val dfRaw = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .option("multiLine", "true")
      .option("escape", "\"")
      .csv(datasetPath)
    val dfWithId = ensureDeterministicId(dfRaw, spark).cache()
    runFullGeneration(dfWithId, outputDir)
  }

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("FeatureEngineeringOfficialRunner")
      .master("local[*]")
      .config("spark.driver.memory", "4g")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    val datasetPath = resolveDatasetPath()
    val outputDir = "info_data/feature_engineering"

    try {
      println("FEATURE ENGINEERING")
      println(s"Dataset de entrada: $datasetPath")

      val dfRaw = spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("multiLine", "true")
        .option("escape", "\"")
        .csv(datasetPath)

      // Convertimos la fuente de datos cruda a RDD y aplicamos ID determinista vía RDD
      val (rddWithId, schemaWithId) = ensureDeterministicIdRDD(dfRaw.rdd, dfRaw.schema, spark)
      val cachedRddWithId = rddWithId.cache()
      val fullCount = cachedRddWithId.count()

      // Muestra de 500 registros usando RDD
      val (sampleCount, timeLexSample, timeSynSample, timeStrSample) = runSampleGenerationRDD(cachedRddWithId, schemaWithId, spark, outputDir)

      // Dataset completo usando RDD
      val (_, timeLexFull, timeSynFull, timeStrFull) = runFullGenerationRDD(cachedRddWithId, schemaWithId, spark, outputDir)

      println(f"Muestra (500 registros):")
      println(f"  - Lexical:    $timeLexSample%.2f s")
      println(f"  - Syntactic:  $timeSynSample%.2f s")
      println(f"  - Structural: $timeStrSample%.2f s")
      println(f"Dataset completo ($fullCount%,d registros):")
      println(f"  - Lexical:    $timeLexFull%.2f s")
      println(f"  - Syntactic:  $timeSynFull%.2f s")
      println(f"  - Structural: $timeStrFull%.2f s")
      println(s"Directorio de salida: $outputDir")
      println("Archivos generados exitosamente:")
      println(s"  - $outputDir/lexical_features_sample_500.csv")
      println(s"  - $outputDir/syntactic_features_sample_500.csv")
      println(s"  - $outputDir/structural_features_sample_500.csv")
      println(s"  - $outputDir/lexical_features_full.csv")
      println(s"  - $outputDir/syntactic_features_full.csv")
      println(s"  - $outputDir/structural_features_full.csv")
    } finally {
      spark.stop()
    }
  }
}
