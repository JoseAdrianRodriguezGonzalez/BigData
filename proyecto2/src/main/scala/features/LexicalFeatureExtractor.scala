package features
import org.apache.spark.sql.{DataFrame, SparkSession, Row}
import org.apache.spark.sql.functions._
import org.apache.spark.ml.feature.VectorAssembler
import org.apache.spark.rdd.RDD
import preprocessing.{BasicTextNormalizer, BasicTokenizer, SpanishStopwordFilter}
import DataDocuments.{Document, LexicalFeatures, LexicalDocumentFeatures}

/**
Extractor de características léxicas y estadísticas

Características extraídas:
   1. total_tokens: Conteo total de tokens tras normalización y tokenización básica.
   2. unique_tokens: Conteo de vocabulario único (|V|).
   3. avg_word_length: Longitud promedio de las palabras (suma de caracteres / total de tokens).
   4. max_word_length: Longitud máxima de una palabra en el documento.
   5. long_word_count: Número de palabras cuya longitud >= umbral (por defecto 7).
   6. stopword_count: Número de tokens que coinciden con el diccionario de stopwords.
   7. stopword_ratio: Proporción de stopwords (stopword_count / total_tokens).
   8. ttr: Type-Token Ratio (|V| / |T| = unique_tokens / total_tokens).
*/
class LexicalFeatureExtractor(
    val longWordThreshold: Int = LexicalFeatureExtractor.DefaultLongWordThreshold,
    stopwordResourcePath: String = "/stopwords/spanish.txt"
) extends Serializable {

  @transient private lazy val normalizer = new BasicTextNormalizer()
  @transient private lazy val tokenizer = new BasicTokenizer()
  @transient private lazy val stopwordFilter = new SpanishStopwordFilter(stopwordResourcePath)

  // Extrae características léxicas a partir de una cadena de texto.
  def extractFromText(text: String, threshold: Int = longWordThreshold): LexicalFeatures = {
    if (text == null || text.trim.isEmpty) {
      LexicalFeatures(
        totalTokens = 0L,
        uniqueTokens = 0L,
        avgWordLength = 0.0,
        maxWordLength = 0,
        longWordCount = 0L,
        stopwordCount = 0L,
        stopwordRatio = 0.0,
        ttr = 0.0
      )
    } else {
      val norm = normalizer.normalize(text)
      val tokens = tokenizer.tokenize(norm)
      val total = tokens.length.toLong

      if (total == 0L) {
        LexicalFeatures(
          totalTokens = 0L,
          uniqueTokens = 0L,
          avgWordLength = 0.0,
          maxWordLength = 0,
          longWordCount = 0L,
          stopwordCount = 0L,
          stopwordRatio = 0.0,
          ttr = 0.0
        )
      } else {
        val unique = tokens.distinct.length.toLong
        val sumLengths = tokens.map(_.length.toDouble).sum
        val avgLength = sumLengths / total.toDouble
        val maxLength = tokens.map(_.length).max
        val longCount = tokens.count(_.length >= threshold).toLong
        val stopCount = tokens.count(token => stopwordFilter.contains(token)).toLong
        val stopRatio = stopCount.toDouble / total.toDouble
        val ttrVal = unique.toDouble / total.toDouble

        LexicalFeatures(
          totalTokens = total,
          uniqueTokens = unique,
          avgWordLength = avgLength,
          maxWordLength = maxLength,
          longWordCount = longCount,
          stopwordCount = stopCount,
          stopwordRatio = stopRatio,
          ttr = ttrVal
        )
      }
    }
  }

  // Extrae características a partir de un Document, preservando id, polarity y documentType.
  def extract(doc: Document): LexicalDocumentFeatures = {
    val feat = extractFromText(doc.text, longWordThreshold)
    LexicalDocumentFeatures(
      id = doc.id,
      totalTokens = feat.totalTokens,
      uniqueTokens = feat.uniqueTokens,
      avgWordLength = feat.avgWordLength,
      maxWordLength = feat.maxWordLength,
      longWordCount = feat.longWordCount,
      stopwordCount = feat.stopwordCount,
      stopwordRatio = feat.stopwordRatio,
      ttr = feat.ttr,
      polarity = doc.polarity,
      documentType = doc.documentType
    )
  }

  /**
   * Transforma un RDD de Documents de forma distribuida para extraer características léxicas.
   */
  def extractRDD(documents: RDD[Document]): RDD[LexicalDocumentFeatures] = {
    val threshold = longWordThreshold
    val resource = stopwordResourcePath
    documents.map { doc =>
      val extractor = LexicalFeatureExtractor.getOrCreateWorkerInstance(threshold, resource)
      extractor.extract(doc)
    }
  }

  /**
   * Transforma un DataFrame de Spark agregando las columnas léxicas individuales
   * y un vector ensamblado 'lexical_features' para Spark ML.
   */
  def extractDataFrame(
      df: DataFrame,
      textCol: String = "Review",
      assembleVector: Boolean = true
  ): DataFrame = {
    val threshold = longWordThreshold
    val resource = stopwordResourcePath

    // UDF distribuido con inicialización segura por worker
    val extractUdf = udf((text: String) => {
      val extractor = LexicalFeatureExtractor.getOrCreateWorkerInstance(threshold, resource)
      val f = extractor.extractFromText(text, threshold)
      (
        f.totalTokens,
        f.uniqueTokens,
        f.avgWordLength,
        f.maxWordLength,
        f.longWordCount,
        f.stopwordCount,
        f.stopwordRatio,
        f.ttr
      )
    })

    val withStruct = df.withColumn("_lex_struct", extractUdf(col(textCol)))
    val withColumns = withStruct
      .withColumn("total_tokens", col("_lex_struct._1"))
      .withColumn("unique_tokens", col("_lex_struct._2"))
      .withColumn("avg_word_length", col("_lex_struct._3"))
      .withColumn("max_word_length", col("_lex_struct._4"))
      .withColumn("long_word_count", col("_lex_struct._5"))
      .withColumn("stopword_count", col("_lex_struct._6"))
      .withColumn("stopword_ratio", col("_lex_struct._7"))
      .withColumn("ttr", col("_lex_struct._8"))
      .drop("_lex_struct")

    if (assembleVector) {
      val assembler = new VectorAssembler()
        .setInputCols(LexicalFeatureExtractor.FeatureColumnNames.toArray)
        .setOutputCol("lexical_features")
      assembler.transform(withColumns)
    } else {
      withColumns
    }
  }
}

object LexicalFeatureExtractor {
  val DefaultLongWordThreshold: Int = 7

  val FeatureColumnNames: Seq[String] = Seq(
    "total_tokens",
    "unique_tokens",
    "avg_word_length",
    "max_word_length",
    "long_word_count",
    "stopword_count",
    "stopword_ratio",
    "ttr"
  )

  // Cache por JVM de extractores asociados a (threshold, resourcePath)
  private val workerCache = new java.util.concurrent.ConcurrentHashMap[(Int, String), LexicalFeatureExtractor]()

  def getOrCreateWorkerInstance(threshold: Int, resourcePath: String): LexicalFeatureExtractor = {
    workerCache.computeIfAbsent((threshold, resourcePath), new java.util.function.Function[(Int, String), LexicalFeatureExtractor] {
      override def apply(k: (Int, String)): LexicalFeatureExtractor = {
        new LexicalFeatureExtractor(k._1, k._2)
      }
    })
  }
}
