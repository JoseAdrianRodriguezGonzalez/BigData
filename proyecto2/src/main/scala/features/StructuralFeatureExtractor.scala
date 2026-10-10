package features
import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions._
import org.apache.spark.ml.feature.VectorAssembler
import DataDocuments.{Document, StructuralFeatures, StructuralDocumentFeatures}

//Extractor de caracteristicas estructurales y enfasis de la resena
class StructuralFeatureExtractor(
    val alpha: Double = StructuralFeatureExtractor.DefaultAlpha,
    val beta: Double = StructuralFeatureExtractor.DefaultBeta,
    val gamma: Double = StructuralFeatureExtractor.DefaultGamma
) extends Serializable {

  //Regex para detectar 3 o mas caracteres identicos consecutivos
  @transient private lazy val elongatedRegex = "(?i)(.)\\1{2,}".r

  //Comprueba si un caracter es un signo de puntuacion
  private def isPunctuation(c: Char): Boolean = {
    val t = Character.getType(c)
    t == Character.CONNECTOR_PUNCTUATION ||
    t == Character.DASH_PUNCTUATION ||
    t == Character.START_PUNCTUATION ||
    t == Character.END_PUNCTUATION ||
    t == Character.INITIAL_QUOTE_PUNCTUATION ||
    t == Character.FINAL_QUOTE_PUNCTUATION ||
    t == Character.OTHER_PUNCTUATION
  }

  //Calcula metrica de repeticion exagerada de caracteres o palabras consecutivas
  def calculateRepetition(text: String): Double = {
    if (text == null || text.trim.isEmpty) {
      0.0
    } else {
      //Divide en palabras limpias
      val words = text.toLowerCase
        .split("\\s+")
        .map(w => w.replaceAll("[^\\p{L}\\p{N}]", ""))
        .filter(_.nonEmpty)

      if (words.isEmpty) {
        0.0
      } else {
        //Cuenta palabras consecutivas duplicadas
        var repeatedWordCount = 0
        var i = 1
        while (i < words.length) {
          if (words(i) == words(i - 1)) {
            repeatedWordCount += 1
          }
          i += 1
        }

        //Cuenta palabras con alargamiento de caracteres (3 o mas iguales)
        val elongatedWordCount = words.count(w => elongatedRegex.findFirstIn(w).isDefined)

        val totalRepetitive = repeatedWordCount + elongatedWordCount
        val ratio = totalRepetitive.toDouble / words.length.toDouble
        math.min(1.0, math.max(0.0, ratio))
      }
    }
  }

  //Extrae caracteristicas estructurales a partir del texto sin normalizar
  def extractFromText(text: String): StructuralFeatures = {
    if (text == null || text.isEmpty) {
      StructuralFeatures(
        charLength = 0L,
        uppercaseRatio = 0.0,
        punctuationRatio = 0.0,
        exclamationRatio = 0.0,
        questionRatio = 0.0,
        emphasisScore = 0.0
      )
    } else {
      val totalChars = text.length.toLong

      //Conteo de letras para proporcion de mayusculas
      val letterCount = text.count(Character.isLetter)
      val upperCount = text.count(Character.isUpperCase)
      val uppercaseRatio = if (letterCount > 0) upperCount.toDouble / letterCount.toDouble else 0.0

      //Conteo de puntuacion general
      val punctCount = text.count(isPunctuation)
      val punctuationRatio = if (totalChars > 0) punctCount.toDouble / totalChars.toDouble else 0.0

      //Conteo de exclamacion (! e ¡)
      val exclamationCount = text.count(c => c == '!' || c == '¡')
      val exclamationRatio = if (totalChars > 0) exclamationCount.toDouble / totalChars.toDouble else 0.0

      //Conteo de interrogacion (? y ¿)
      val questionCount = text.count(c => c == '?' || c == '¿')
      val questionRatio = if (totalChars > 0) questionCount.toDouble / totalChars.toDouble else 0.0

      //Calcula el enfasis: Emphasis = alpha * E_caps + beta * E_exclamation + gamma * E_repetition
      val repetitionScore = calculateRepetition(text)
      val rawEmphasis = (alpha * uppercaseRatio) + (beta * exclamationRatio) + (gamma * repetitionScore)
      val emphasisScore = math.min(1.0, math.max(0.0, rawEmphasis))

      StructuralFeatures(
        charLength = totalChars,
        uppercaseRatio = uppercaseRatio,
        punctuationRatio = punctuationRatio,
        exclamationRatio = exclamationRatio,
        questionRatio = questionRatio,
        emphasisScore = emphasisScore
      )
    }
  }

  //Extrae caracteristicas a partir de un Document
  def extract(doc: Document): StructuralDocumentFeatures = {
    val feat = extractFromText(doc.text)
    StructuralDocumentFeatures(
      id = doc.id,
      charLength = feat.charLength,
      uppercaseRatio = feat.uppercaseRatio,
      punctuationRatio = feat.punctuationRatio,
      exclamationRatio = feat.exclamationRatio,
      questionRatio = feat.questionRatio,
      emphasisScore = feat.emphasisScore,
      polarity = doc.polarity,
      documentType = doc.documentType
    )
  }

  //Transforma DataFrame agregando columnas estructurales y vector ensamblado
  def extractDataFrame(
      df: DataFrame,
      textCol: String = "Review",
      assembleVector: Boolean = true
  ): DataFrame = {
    val a = alpha
    val b = beta
    val g = gamma

    //UDF distribuido con instancia por worker
    val extractUdf = udf((text: String) => {
      val extractor = StructuralFeatureExtractor.getOrCreateWorkerInstance(a, b, g)
      val f = extractor.extractFromText(text)
      (
        f.charLength,
        f.uppercaseRatio,
        f.punctuationRatio,
        f.exclamationRatio,
        f.questionRatio,
        f.emphasisScore
      )
    })

    val withStruct = df.withColumn("_struct_struct", extractUdf(col(textCol)))
    val withColumns = withStruct
      .withColumn("char_length", col("_struct_struct._1"))
      .withColumn("uppercase_ratio", col("_struct_struct._2"))
      .withColumn("punctuation_ratio", col("_struct_struct._3"))
      .withColumn("exclamation_ratio", col("_struct_struct._4"))
      .withColumn("question_ratio", col("_struct_struct._5"))
      .withColumn("emphasis_score", col("_struct_struct._6"))
      .drop("_struct_struct")

    if (assembleVector) {
      val assembler = new VectorAssembler()
        .setInputCols(StructuralFeatureExtractor.FeatureColumnNames.toArray)
        .setOutputCol("structural_features")
      assembler.transform(withColumns)
    } else {
      withColumns
    }
  }
}

object StructuralFeatureExtractor {
  //Pesos para la formula de enfasis
  val DefaultAlpha: Double = 0.33
  val DefaultBeta: Double = 0.33
  val DefaultGamma: Double = 0.34

  val FeatureColumnNames: Seq[String] = Seq(
    "char_length",
    "uppercase_ratio",
    "punctuation_ratio",
    "exclamation_ratio",
    "question_ratio",
    "emphasis_score"
  )

  //Cache seguro por JVM de extractores asociados a (alpha, beta, gamma)
  private val workerCache = new java.util.concurrent.ConcurrentHashMap[(Double, Double, Double), StructuralFeatureExtractor]()

  def getOrCreateWorkerInstance(alpha: Double, beta: Double, gamma: Double): StructuralFeatureExtractor = {
    workerCache.computeIfAbsent((alpha, beta, gamma), new java.util.function.Function[(Double, Double, Double), StructuralFeatureExtractor] {
      override def apply(k: (Double, Double, Double)): StructuralFeatureExtractor = {
        new StructuralFeatureExtractor(k._1, k._2, k._3)
      }
    })
  }
}
