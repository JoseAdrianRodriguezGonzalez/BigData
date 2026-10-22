package features
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions._
import org.apache.spark.ml.feature.VectorAssembler
import org.apache.spark.rdd.RDD
import opennlp.tools.postag.{POSModel, POSTaggerME}
import DataDocuments.{Document, SyntacticFeatures, SyntacticDocumentFeatures}

// Extractor de características sintácticas ligeras mediante POS tagging
class SyntacticFeatureExtractor(
    val modelResourcePath: String = SyntacticFeatureExtractor.DefaultModelResourcePath
) extends Serializable {

  // Regex para separar tokens conservando palabras y signos de puntuación
  @transient private lazy val tokenRegex = "([\\p{L}\\p{N}]+|[^\\s\\p{L}\\p{N}])".r

  // Segmenta el texto en oraciones respetando delimitadores oracionales
  private def splitIntoSentences(text: String): Array[String] = {
    text.split("(?<=[.!?])\\s+|[\\r\\n]+").map(_.trim).filter(_.nonEmpty)
  }

  // Extrae las cinco proporciones sintácticas a partir de un texto
  def extractFromText(text: String): SyntacticFeatures = {
    if (text == null || text.trim.isEmpty) {
      SyntacticFeatures(
        pronounRatio = 0.0,
        verbRatio = 0.0,
        adjectiveRatio = 0.0,
        adverbRatio = 0.0,
        nounRatio = 0.0
      )
    } else {
      val sentences = splitIntoSentences(text)
      if (sentences.isEmpty) {
        SyntacticFeatures(
          pronounRatio = 0.0,
          verbRatio = 0.0,
          adjectiveRatio = 0.0,
          adverbRatio = 0.0,
          nounRatio = 0.0
        )
      } else {
        val tagger = SyntacticFeatureExtractor.getTagger(modelResourcePath)

        // Etiqueta cada oración de forma independiente respetando límites oracionales
        val allTaggedPairs = sentences.flatMap { sentence =>
          val tokens = tokenRegex.findAllIn(sentence).toArray
          if (tokens.isEmpty) {
            Array.empty[(String, String)]
          } else {
            val tags = tagger.tag(tokens)
            tokens.zip(tags)
          }
        }

        // Filtra signos de puntuación y símbolos para el denominador léxico
        val lexicalPairs = allTaggedPairs.filter { case (token, tag) =>
          tag != "PUNCT" && tag != "SYM" && token.exists(ch => Character.isLetterOrDigit(ch))
        }

        val totalLexical = lexicalPairs.length.toDouble
        if (totalLexical == 0.0) {
          SyntacticFeatures(
            pronounRatio = 0.0,
            verbRatio = 0.0,
            adjectiveRatio = 0.0,
            adverbRatio = 0.0,
            nounRatio = 0.0
          )
        } else {
          val pronounCount = lexicalPairs.count { case (_, tag) => tag == "PRON" }
          val verbCount = lexicalPairs.count { case (_, tag) => tag == "VERB" || tag == "AUX" }
          val adjCount = lexicalPairs.count { case (_, tag) => tag == "ADJ" }
          val advCount = lexicalPairs.count { case (_, tag) => tag == "ADV" }
          val nounCount = lexicalPairs.count { case (_, tag) => tag == "NOUN" || tag == "PROPN" }

          SyntacticFeatures(
            pronounRatio = pronounCount.toDouble / totalLexical,
            verbRatio = verbCount.toDouble / totalLexical,
            adjectiveRatio = adjCount.toDouble / totalLexical,
            adverbRatio = advCount.toDouble / totalLexical,
            nounRatio = nounCount.toDouble / totalLexical
          )
        }
      }
    }
  }

  // Extrae características a partir de un Document, preservando id, polarity y documentType
  def extract(doc: Document): SyntacticDocumentFeatures = {
    val feat = extractFromText(doc.text)
    SyntacticDocumentFeatures(
      id = doc.id,
      pronounRatio = feat.pronounRatio,
      verbRatio = feat.verbRatio,
      adjectiveRatio = feat.adjectiveRatio,
      adverbRatio = feat.adverbRatio,
      nounRatio = feat.nounRatio,
      polarity = doc.polarity,
      documentType = doc.documentType
    )
  }

  /**
   * Transforma un RDD de Documents de forma distribuida para extraer características sintácticas.
   */
  def extractRDD(documents: RDD[Document]): RDD[SyntacticDocumentFeatures] = {
    val resource = modelResourcePath
    documents.map { doc =>
      val extractor = SyntacticFeatureExtractor.getOrCreateWorkerExtractor(resource)
      extractor.extract(doc)
    }
  }

  // Transforma un DataFrame agregando columnas sintácticas y vector ensamblado
  def extractDataFrame(
      df: DataFrame,
      textCol: String = "Review",
      assembleVector: Boolean = true
  ): DataFrame = {
    val resource = modelResourcePath

    // UDF distribuido con inicialización segura por worker
    val extractUdf = udf((text: String) => {
      val extractor = SyntacticFeatureExtractor.getOrCreateWorkerExtractor(resource)
      val f = extractor.extractFromText(text)
      (
        f.pronounRatio,
        f.verbRatio,
        f.adjectiveRatio,
        f.adverbRatio,
        f.nounRatio
      )
    })

    val withStruct = df.withColumn("_syn_struct", extractUdf(col(textCol)))
    val withColumns = withStruct
      .withColumn("pronoun_ratio", col("_syn_struct._1"))
      .withColumn("verb_ratio", col("_syn_struct._2"))
      .withColumn("adjective_ratio", col("_syn_struct._3"))
      .withColumn("adverb_ratio", col("_syn_struct._4"))
      .withColumn("noun_ratio", col("_syn_struct._5"))
      .drop("_syn_struct")

    if (assembleVector) {
      val assembler = new VectorAssembler()
        .setInputCols(SyntacticFeatureExtractor.FeatureColumnNames.toArray)
        .setOutputCol("syntactic_features")
      assembler.transform(withColumns)
    } else {
      withColumns
    }
  }
}

object SyntacticFeatureExtractor {
  val DefaultModelResourcePath: String = "/models/opennlp-es-ud-gsd-pos-1.2-2.5.0.bin"

  val FeatureColumnNames: Seq[String] = Seq(
    "pronoun_ratio",
    "verb_ratio",
    "adjective_ratio",
    "adverb_ratio",
    "noun_ratio"
  )

  // Cache por JVM de modelos cargados asociados a su ruta
  private val modelCache = new java.util.concurrent.ConcurrentHashMap[String, POSModel]()

  // Cache por JVM de extractores asociados a su ruta
  private val extractorCache = new java.util.concurrent.ConcurrentHashMap[String, SyntacticFeatureExtractor]()

  // Taggers por hilo asociados a cada ruta para evitar concurrencia y recargas
  private val threadLocalTaggers = new ThreadLocal[java.util.Map[String, POSTaggerME]] {
    override def initialValue(): java.util.Map[String, POSTaggerME] = new java.util.HashMap[String, POSTaggerME]()
  }

  def getOrCreateModel(resourcePath: String): POSModel = {
    modelCache.computeIfAbsent(resourcePath, new java.util.function.Function[String, POSModel] {
      override def apply(path: String): POSModel = {
        val stream = getClass.getResourceAsStream(path)
        if (stream == null) {
          throw new IllegalStateException(s"No se encontró el modelo POS en: $path")
        }
        try {
          new POSModel(stream)
        } finally {
          stream.close()
        }
      }
    })
  }

  def getTagger(resourcePath: String): POSTaggerME = {
    val map = threadLocalTaggers.get()
    var tagger = map.get(resourcePath)
    if (tagger == null) {
      val model = getOrCreateModel(resourcePath)
      tagger = new POSTaggerME(model)
      map.put(resourcePath, tagger)
    }
    tagger
  }

  def getOrCreateWorkerExtractor(resourcePath: String): SyntacticFeatureExtractor = {
    extractorCache.computeIfAbsent(resourcePath, new java.util.function.Function[String, SyntacticFeatureExtractor] {
      override def apply(path: String): SyntacticFeatureExtractor = {
        new SyntacticFeatureExtractor(path)
      }
    })
  }
}
