package features
import org.apache.spark.sql.{SparkSession, DataFrame, Row}
import org.apache.spark.sql.types.{StructType, StructField, LongType}
import org.apache.spark.sql.functions._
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

  //Resuelve la ruta del dataset verificando su existencia o lanza excepcion descriptiva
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
        s"No se encontro el dataset en '$primary' ni en '$fallback'. Por favor coloque el archivo en una de esas ubicaciones."
      )
    }
  }

  //Asigna un identificador determinista y reproducible basado en el orden fisico del dataset
  def ensureDeterministicId(dfRaw: DataFrame, spark: SparkSession): DataFrame = {
    if (dfRaw.columns.contains("id")) {
      dfRaw
    } else {
      val rddWithId = dfRaw.rdd.zipWithIndex().map { case (row, index) =>
        Row.fromSeq(index +: row.toSeq)
      }
      val newSchema = StructType(
        StructField("id", LongType, nullable = false) +: dfRaw.schema.fields
      )
      spark.createDataFrame(rddWithId, newSchema)
    }
  }

  //Exporta un DataFrame a un archivo CSV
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

    //Si id esta en las columnas se ordena por id antes de iterar
    val orderedDf = if (columnsToExport.contains("id")) {
      df.orderBy("id")
    } else {
      df
    }

    //Escapa campos de texto si contienen coma, comilla o salto de linea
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
        //Transmite particion a particion con consumo de memoria O(1)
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

      //Fallback a reemplazo directo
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

  //Muestra de 500 registros
  def runSampleGeneration(
      dfWithId: DataFrame,
      outputDir: String
  ): (Long, Double, Double, Double) = {
    println("\n=== Generacion Oficial de Muestra (500 registros) ===")
    val dfSample = dfWithId.filter(col("id") < 500L).cache()
    val sampleCount = dfSample.count()
    println(s"Registros en muestra: $sampleCount")

    //Extraccion Lexica
    val t0Lex = System.currentTimeMillis()
    val lexicalExtractor = new LexicalFeatureExtractor()
    val dfLexSample = lexicalExtractor.extractDataFrame(dfSample, textCol = "Review", assembleVector = false)
    val lexSamplePath = s"$outputDir/lexical_features_sample_500.csv"
    exportSingleCsv(dfLexSample, lexSamplePath, LexicalColsToExport)
    val elapsedLex = (System.currentTimeMillis() - t0Lex) / 1000.0
    println(f"Archivo lexico generado: $lexSamplePath en $elapsedLex%.2f s.")

    //Extraccion Sintactica
    val t0Syn = System.currentTimeMillis()
    val syntacticExtractor = new SyntacticFeatureExtractor()
    val dfSynSample = syntacticExtractor.extractDataFrame(dfSample, textCol = "Review", assembleVector = false)
    val synSamplePath = s"$outputDir/syntactic_features_sample_500.csv"
    exportSingleCsv(dfSynSample, synSamplePath, SyntacticColsToExport)
    val elapsedSyn = (System.currentTimeMillis() - t0Syn) / 1000.0
    println(f"Archivo sintactico generado: $synSamplePath en $elapsedSyn%.2f s.")

    //Extraccion Estructural
    val t0Str = System.currentTimeMillis()
    val structuralExtractor = new StructuralFeatureExtractor()
    val dfStrSample = structuralExtractor.extractDataFrame(dfSample, textCol = "Review", assembleVector = false)
    val strSamplePath = s"$outputDir/structural_features_sample_500.csv"
    exportSingleCsv(dfStrSample, strSamplePath, StructuralColsToExport)
    val elapsedStr = (System.currentTimeMillis() - t0Str) / 1000.0
    println(f"Archivo estructural generado: $strSamplePath en $elapsedStr%.2f s.")

    (sampleCount, elapsedLex, elapsedSyn, elapsedStr)
  }

  //Lee el dataset y deriva la muestra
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

  //Dataset completo
  def runFullGeneration(
      dfWithId: DataFrame,
      outputDir: String
  ): (Long, Double, Double, Double) = {
    println("\n=== Generacion Oficial del Dataset Completo ===")
    val totalRecords = dfWithId.count()
    println(s"Total de registros a procesar: $totalRecords")

    //Extraccion Lexica Completa
    println("\nIniciando extraccion de caracteristicas lexicas completas...")
    val t0Lex = System.currentTimeMillis()
    val lexicalExtractor = new LexicalFeatureExtractor()
    val dfLexFull = lexicalExtractor.extractDataFrame(dfWithId, textCol = "Review", assembleVector = false)
    val lexFullPath = s"$outputDir/lexical_features_full.csv"
    exportSingleCsv(dfLexFull, lexFullPath, LexicalColsToExport)
    val elapsedLex = (System.currentTimeMillis() - t0Lex) / 1000.0
    val rpsLex = if (elapsedLex > 0) totalRecords / elapsedLex else 0.0
    println(f"Archivo lexico completo generado: $lexFullPath ($totalRecords%,d filas) en $elapsedLex%.2f s ($rpsLex%,.0f reg/s).")

    //Extraccion Sintactica Completa
    println("\nIniciando extraccion de caracteristicas sintacticas completas...")
    val t0Syn = System.currentTimeMillis()
    val syntacticExtractor = new SyntacticFeatureExtractor()
    val dfSynFull = syntacticExtractor.extractDataFrame(dfWithId, textCol = "Review", assembleVector = false)
    val synFullPath = s"$outputDir/syntactic_features_full.csv"
    exportSingleCsv(dfSynFull, synFullPath, SyntacticColsToExport)
    val elapsedSyn = (System.currentTimeMillis() - t0Syn) / 1000.0
    val rpsSyn = if (elapsedSyn > 0) totalRecords / elapsedSyn else 0.0
    println(f"Archivo sintactico completo generado: $synFullPath ($totalRecords%,d filas) en $elapsedSyn%.2f s ($rpsSyn%,.0f reg/s).")

    //Extraccion Estructural Completa
    println("\nIniciando extraccion de caracteristicas estructurales completas...")
    val t0Str = System.currentTimeMillis()
    val structuralExtractor = new StructuralFeatureExtractor()
    val dfStrFull = structuralExtractor.extractDataFrame(dfWithId, textCol = "Review", assembleVector = false)
    val strFullPath = s"$outputDir/structural_features_full.csv"
    exportSingleCsv(dfStrFull, strFullPath, StructuralColsToExport)
    val elapsedStr = (System.currentTimeMillis() - t0Str) / 1000.0
    val rpsStr = if (elapsedStr > 0) totalRecords / elapsedStr else 0.0
    println(f"Archivo estructural completo generado: $strFullPath ($totalRecords%,d filas) en $elapsedStr%.2f s ($rpsStr%,.0f reg/s).")

    (totalRecords, elapsedLex, elapsedSyn, elapsedStr)
  }

  //Sobrecarga de conveniencia que lee el dataset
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

      val dfWithId = ensureDeterministicId(dfRaw, spark).cache()
      val fullCount = dfWithId.count()

      //Muestra de 500 registros
      val (sampleCount, timeLexSample, timeSynSample, timeStrSample) = runSampleGeneration(dfWithId, outputDir)

      //Dataset completo
      val (_, timeLexFull, timeSynFull, timeStrFull) = runFullGeneration(dfWithId, outputDir)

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
