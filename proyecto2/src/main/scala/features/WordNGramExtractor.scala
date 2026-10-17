package features
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.ml.Pipeline
import org.apache.spark.ml.feature.{NGram, HashingTF, IDF, CountVectorizer}
import org.apache.spark.rdd.RDD
import DataDocuments.{Document, NGramExperimentSummary, DocumentNGrams, NGramDocumentFeatures}

// Configuracion sellada para los diferentes ordenes de n-gramas soportados
sealed abstract class NGramConfig(val name: String, val orders: Seq[Int], val description: String) extends Product with Serializable

object NGramConfig {
  case object Unigram extends NGramConfig("unigram", Seq(1), "Unigramas (orden 1)")
  case object Bigram extends NGramConfig("bigram", Seq(2), "Bigramas (orden 2)")
  case object Trigram extends NGramConfig("trigram", Seq(3), "Trigramas (orden 3)")
  case object UnigramBigram extends NGramConfig("unigram_bigram", Seq(1, 2), "Unigramas y Bigramas (ordenes 1 y 2)")
  case object UnigramBigramTrigram extends NGramConfig("unigram_bigram_trigram", Seq(1, 2, 3), "Unigramas, Bigramas y Trigramas (ordenes 1, 2 y 3)")

  val AllConfigurations: Seq[NGramConfig] = Seq(
    Unigram,
    Bigram,
    Trigram,
    UnigramBigram,
    UnigramBigramTrigram
  )

  //Configuracion a partir de cadenas descriptivas
  def fromString(s: String): NGramConfig = s.toLowerCase.trim match {
    case "1" | "unigram" | "unigrams" | "unigrama" | "unigramas" => Unigram
    case "2" | "bigram" | "bigrams" | "bigrama" | "bigramas" => Bigram
    case "3" | "trigram" | "trigrams" | "trigrama" | "trigramas" => Trigram
    case "1+2" | "1,2" | "unigram_bigram" | "unigrams_bigrams" | "unigramas_bigramas" => UnigramBigram
    case "1+2+3" | "1,2,3" | "all" | "unigram_bigram_trigram" | "all_ngrams" => UnigramBigramTrigram
    case other => throw new IllegalArgumentException(s"Configuracion de n-gramas no reconocida: '$other'. Opciones: 1, 2, 3, 1+2, 1+2+3")
  }
}

// Extractor modular de n-gramas de palabras
class WordNGramExtractor(
    val config: NGramConfig = NGramConfig.UnigramBigram,
    val filterStopwords: Boolean = false,
    val customStopwords: Set[String] = Set.empty
) extends Serializable {

  // Tokeniza texto de entrada
  def tokenizeText(text: String): Seq[String] = {
    WordNGramExtractor.tokenize(text, filterStopwords, customStopwords)
  }

  // n-gramas a partir de texto en memoria
  def extractFromText(text: String): Seq[String] = {
    WordNGramExtractor.extractFromText(text, config, filterStopwords, customStopwords)
  }

  /**
   * Transforma un RDD de Documents de forma distribuida para extraer n-gramas.
   */
  def extractRDD(documents: RDD[Document]): RDD[(Long, Seq[String])] = {
    val cfg = config
    val doFilter = filterStopwords
    val stopwords = customStopwords
    documents.map { doc =>
      val ngrams = WordNGramExtractor.extractFromText(doc.text, cfg, doFilter, stopwords)
      (doc.id, ngrams)
    }
  }

  // DataFrame agregando la columna de n-gramas especificada
  def extractDataFrame(
      df: DataFrame,
      textCol: String = "Review",
      outputCol: String = "ngrams"
  ): DataFrame = {
    WordNGramExtractor.extractDataFrame(df, config, textCol, outputCol, filterStopwords, customStopwords)
  }
}

object WordNGramExtractor {

  // Conjunto oficial de palabras de negacion en espanol
  val SpanishNegationWords: Set[String] = Set(
    "no", "nunca", "jamás", "jamas", "tampoco", "sin", "nada", "nadie",
    "ninguno", "ninguna", "ningunos", "ningunas", "ni"
  )

  // Regex para extraccion de tokens alfanumericos preservando tildes y enes
  private val TokenPattern = "[\\p{L}\\p{N}]+".r

  // Tokeniza texto dividiendo por limites de palabras limpias
  def tokenize(
      text: String,
      filterStopwords: Boolean = false,
      customStopwords: Set[String] = Set.empty
  ): Vector[String] = {
    if (text == null || text.trim.isEmpty) {
      Vector.empty[String]
    } else {
      val lower = text.toLowerCase
      val rawTokens = TokenPattern.findAllIn(lower).toVector

      if (filterStopwords && customStopwords.nonEmpty) {
        // Se preservan siempre las palabras de negacion
        val effectiveDiscards = customStopwords -- SpanishNegationWords
        rawTokens.filterNot(effectiveDiscards.contains)
      } else {
        rawTokens
      }
    }
  }

  // n-gramas de orden N a partir de una secuencia de tokens
  def extractNGramsFromTokens(tokens: Seq[String], n: Int): Vector[String] = {
    if (n <= 0 || tokens.length < n) {
      Vector.empty[String]
    } else if (n == 1) {
      tokens.toVector
    } else {
      tokens.sliding(n).map(_.mkString(" ")).toVector
    }
  }

  // n-gramas de texto para una configuracion dada
  def extractFromText(
      text: String,
      config: NGramConfig,
      filterStopwords: Boolean = false,
      customStopwords: Set[String] = Set.empty
  ): Vector[String] = {
    val tokens = tokenize(text, filterStopwords, customStopwords)
    config.orders.flatMap(order => extractNGramsFromTokens(tokens, order)).toVector
  }

  // Extrae todos los órdenes de n-gramas (unigramas, bigramas, trigramas) en un solo pase sobre RDD[Document]
  def extractAllConfigurationsRDD(
      documents: RDD[Document],
      filterStopwords: Boolean = false,
      customStopwords: Set[String] = Set.empty
  ): RDD[DocumentNGrams] = {
    val effectiveDiscards = if (filterStopwords && customStopwords.nonEmpty) {
      customStopwords -- SpanishNegationWords
    } else {
      Set.empty[String]
    }
    val doFilter = filterStopwords && effectiveDiscards.nonEmpty

    documents.map { doc =>
      val tokens = tokenize(doc.text, doFilter, effectiveDiscards)
      val unigrams = tokens
      val bigrams = extractNGramsFromTokens(tokens, 2)
      val trigrams = extractNGramsFromTokens(tokens, 3)
      DocumentNGrams(
        id = doc.id,
        polarity = doc.polarity,
        documentType = doc.documentType,
        unigrams = unigrams,
        bigrams = bigrams,
        trigrams = trigrams
      )
    }
  }

  // Proyecta RDD[DocumentNGrams] a RDD[NGramDocumentFeatures] para auditoría y exportación
  def projectFeaturesForExportRDD(
      rddNGrams: RDD[DocumentNGrams],
      previewLimit: Int = 5
  ): RDD[NGramDocumentFeatures] = {
    rddNGrams.map { doc =>
      val uCount = doc.unigrams.length
      val bCount = doc.bigrams.length
      val tCount = doc.trigrams.length
      val uPreview = if (doc.unigrams.isEmpty) "" else doc.unigrams.take(previewLimit).mkString("; ")
      val bPreview = if (doc.bigrams.isEmpty) "" else doc.bigrams.take(previewLimit).mkString("; ")
      val tPreview = if (doc.trigrams.isEmpty) "" else doc.trigrams.take(previewLimit).mkString("; ")
      NGramDocumentFeatures(
        id = doc.id,
        polarity = doc.polarity,
        documentType = doc.documentType,
        unigramCount = uCount,
        bigramCount = bCount,
        trigramCount = tCount,
        unigramsPreview = uPreview,
        bigramsPreview = bPreview,
        trigramsPreview = tPreview
      )
    }
  }

  // Excepción permitida: Adaptador para pipelines de Spark ML que requieren DataFrame
  def extractDataFrame(
      df: DataFrame,
      config: NGramConfig,
      textCol: String = "Review",
      outputCol: String = "ngrams",
      filterStopwords: Boolean = false,
      customStopwords: Set[String] = Set.empty
  ): DataFrame = {
    val effectiveDiscards = if (filterStopwords && customStopwords.nonEmpty) {
      customStopwords -- SpanishNegationWords
    } else {
      Set.empty[String]
    }
    val doFilter = filterStopwords && effectiveDiscards.nonEmpty

    // UDF de tokenizacion distribuida
    val tokenizeUdf = udf((text: String) => {
      if (text == null || text.trim.isEmpty) {
        Array.empty[String]
      } else {
        val lower = text.toLowerCase
        val rawTokens = TokenPattern.findAllIn(lower).toArray
        if (doFilter) {
          rawTokens.filterNot(effectiveDiscards.contains)
        } else {
          rawTokens
        }
      }
    })

    val dfTokens = df.withColumn("_ngram_tokens", tokenizeUdf(col(textCol)))

    config match {
      case NGramConfig.Unigram =>
        dfTokens.withColumn(outputCol, col("_ngram_tokens")).drop("_ngram_tokens")

      case NGramConfig.Bigram =>
        val ngram2 = new NGram()
          .setInputCol("_ngram_tokens")
          .setOutputCol(outputCol)
          .setN(2)
        ngram2.transform(dfTokens).drop("_ngram_tokens")

      case NGramConfig.Trigram =>
        val ngram3 = new NGram()
          .setInputCol("_ngram_tokens")
          .setOutputCol(outputCol)
          .setN(3)
        ngram3.transform(dfTokens).drop("_ngram_tokens")

      case NGramConfig.UnigramBigram =>
        val ngram2 = new NGram()
          .setInputCol("_ngram_tokens")
          .setOutputCol("_ngram_bigrams")
          .setN(2)
        val dfWithBigrams = ngram2.transform(dfTokens)
        dfWithBigrams
          .withColumn(outputCol, concat(col("_ngram_tokens"), col("_ngram_bigrams")))
          .drop("_ngram_tokens", "_ngram_bigrams")

      case NGramConfig.UnigramBigramTrigram =>
        val ngram2 = new NGram()
          .setInputCol("_ngram_tokens")
          .setOutputCol("_ngram_bigrams")
          .setN(2)
        val ngram3 = new NGram()
          .setInputCol("_ngram_tokens")
          .setOutputCol("_ngram_trigrams")
          .setN(3)
        val dfWithBigrams = ngram2.transform(dfTokens)
        val dfWithBoth = ngram3.transform(dfWithBigrams)
        dfWithBoth
          .withColumn(
            outputCol,
            concat(col("_ngram_tokens"), col("_ngram_bigrams"), col("_ngram_trigrams"))
          )
          .drop("_ngram_tokens", "_ngram_bigrams", "_ngram_trigrams")
    }
  }

  // 5 configuraciones en un solo pase sobre el DataFrame
  def extractAllConfigurations(
      df: DataFrame,
      textCol: String = "Review",
      filterStopwords: Boolean = false,
      customStopwords: Set[String] = Set.empty
  ): DataFrame = {
    val effectiveDiscards = if (filterStopwords && customStopwords.nonEmpty) {
      customStopwords -- SpanishNegationWords
    } else {
      Set.empty[String]
    }
    val doFilter = filterStopwords && effectiveDiscards.nonEmpty

    val tokenizeUdf = udf((text: String) => {
      if (text == null || text.trim.isEmpty) {
        Array.empty[String]
      } else {
        val lower = text.toLowerCase
        val rawTokens = TokenPattern.findAllIn(lower).toArray
        if (doFilter) {
          rawTokens.filterNot(effectiveDiscards.contains)
        } else {
          rawTokens
        }
      }
    })

    val dfTokens = df.withColumn("unigrams", tokenizeUdf(col(textCol)))

    val ngram2 = new NGram()
      .setInputCol("unigrams")
      .setOutputCol("bigrams")
      .setN(2)

    val ngram3 = new NGram()
      .setInputCol("unigrams")
      .setOutputCol("trigrams")
      .setN(3)

    val dfWithBigrams = ngram2.transform(dfTokens)
    val dfWithTrigrams = ngram3.transform(dfWithBigrams)

    dfWithTrigrams
      .withColumn("unigrams_bigrams", concat(col("unigrams"), col("bigrams")))
      .withColumn("unigrams_bigrams_trigrams", concat(col("unigrams"), col("bigrams"), col("trigrams")))
  }

  // Etapa HashingTF para vectorizacion rapida
  def buildHashingTFStage(
      inputCol: String = "ngrams",
      outputCol: String = "rawFeatures",
      numFeatures: Int = 1 << 18
  ): HashingTF = {
    new HashingTF()
      .setInputCol(inputCol)
      .setOutputCol(outputCol)
      .setNumFeatures(numFeatures)
  }

  // Etapa IDF para ponderacion de relevancia inversa
  def buildIDFStage(
      inputCol: String = "rawFeatures",
      outputCol: String = "features",
      minDocFreq: Int = 5
  ): IDF = {
    new IDF()
      .setInputCol(inputCol)
      .setOutputCol(outputCol)
      .setMinDocFreq(minDocFreq)
  }

  // Pipeline completo TF-IDF conectable a un clasificador
  def buildTfIdfPipeline(
      ngramCol: String = "ngrams",
      numFeatures: Int = 1 << 18,
      minDocFreq: Int = 5,
      rawFeaturesCol: String = "rawFeatures",
      featuresCol: String = "features"
  ): Pipeline = {
    val tf = buildHashingTFStage(ngramCol, rawFeaturesCol, numFeatures)
    val idf = buildIDFStage(rawFeaturesCol, featuresCol, minDocFreq)
    new Pipeline().setStages(Array(tf, idf))
  }

  // Etapa CountVectorizer para vocabulario explícito y frecuencias discretas
  def buildCountVectorizerStage(
      inputCol: String = "ngrams",
      outputCol: String = "countFeatures",
      minDF: Double = 5.0,
      vocabSize: Int = 50000
  ): CountVectorizer = {
    new CountVectorizer()
      .setInputCol(inputCol)
      .setOutputCol(outputCol)
      .setMinDF(minDF)
      .setVocabSize(vocabSize)
  }

  // Ensambla representacion TF-IDF Vector directamente sobre el DataFrame
  def assembleTfIdfFeatures(
      df: DataFrame,
      ngramCol: String = "ngrams",
      featuresCol: String = "ngram_features",
      numFeatures: Int = 1 << 18,
      minDocFreq: Int = 5
  ): DataFrame = {
    val pipeline = buildTfIdfPipeline(
      ngramCol = ngramCol,
      numFeatures = numFeatures,
      minDocFreq = minDocFreq,
      rawFeaturesCol = "_raw_features",
      featuresCol = featuresCol
    )
    val model = pipeline.fit(df)
    model.transform(df).drop("_raw_features")
  }

  // Conteo total de ocurrencias de terminos mediante agregacion distribuida pura en RDD
  def countOccurrencesRDD(rddTerms: RDD[Seq[String]]): Long = {
    rddTerms.map(_.length.toLong).reduce(_ + _)
  }

  // Conteo de terminos unicos en el vocabulario mediante deduplicacion distribuida pura en RDD
  def countDistinctTermsRDD(rddTerms: RDD[Seq[String]]): Long = {
    rddTerms.flatMap(identity).filter(_.nonEmpty).distinct().count()
  }

  // Calcula resumen de metricas para una configuracion evaluada sobre RDD
  def computeMetricsRDD(
      rddTerms: RDD[Seq[String]],
      config: NGramConfig,
      totalReviews: Long,
      elapsedTimeMs: Long
  ): NGramExperimentSummary = {
    val totalOccurrences = countOccurrencesRDD(rddTerms)
    val distinctTerms = countDistinctTermsRDD(rddTerms)
    val elapsedTimeSec = elapsedTimeMs / 1000.0

    NGramExperimentSummary(
      configurationName = config.name,
      orders = config.orders.mkString("+"),
      reviewsProcessed = totalReviews,
      totalOccurrences = totalOccurrences,
      distinctTerms = distinctTerms,
      elapsedTimeMs = elapsedTimeMs,
      elapsedTimeSec = elapsedTimeSec
    )
  }

  // Excepcion permitida: Adaptadores para calculo sobre DataFrame cuando la entrada ya es tabular
  def countOccurrences(df: DataFrame, colName: String): Long = {
    val row = df.select(sum(size(col(colName)))).first()
    if (row.isNullAt(0)) 0L else row.getLong(0)
  }

  // Conteo de terminos unicos en el vocabulario mediante deduplicacion distribuida
  def countDistinctTerms(df: DataFrame, colName: String): Long = {
    df.select(explode(col(colName)).as("_term"))
      .filter(length(col("_term")) > 0)
      .distinct()
      .count()
  }

  // Calcula resumen de metricas para una configuracion ejecutada
  def computeMetrics(
      df: DataFrame,
      config: NGramConfig,
      colName: String,
      elapsedTimeMs: Long
  ): NGramExperimentSummary = {
    val totalReviews = df.count()
    val totalOccurrences = countOccurrences(df, colName)
    val distinctTerms = countDistinctTerms(df, colName)
    val elapsedTimeSec = elapsedTimeMs / 1000.0

    NGramExperimentSummary(
      configurationName = config.name,
      orders = config.orders.mkString("+"),
      reviewsProcessed = totalReviews,
      totalOccurrences = totalOccurrences,
      distinctTerms = distinctTerms,
      elapsedTimeMs = elapsedTimeMs,
      elapsedTimeSec = elapsedTimeSec
    )
  }
}
