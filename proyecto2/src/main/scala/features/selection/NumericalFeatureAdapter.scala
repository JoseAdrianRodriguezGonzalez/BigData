package features.selection
import org.apache.spark.sql.SparkSession
import org.apache.spark.rdd.RDD
import org.apache.spark.mllib.linalg.{Vector, Vectors}
import org.apache.spark.mllib.regression.LabeledPoint
import DataDocuments.{
  LexicalDocumentFeatures,
  SyntacticDocumentFeatures,
  StructuralDocumentFeatures
}

object NumericalFeatureAdapter {
  //Nombres de características léxicas
  val LexicalFeatureNames: Array[String] = Array(
    "total_tokens",
    "unique_tokens",
    "avg_word_length",
    "max_word_length",
    "long_word_count",
    "stopword_count",
    "stopword_ratio",
    "ttr"
  )

  //Nombres de características sintácticas
  val SyntacticFeatureNames: Array[String] = Array(
    "pronoun_ratio",
    "verb_ratio",
    "adjective_ratio",
    "adverb_ratio",
    "noun_ratio"
  )

  //Nombres de características estructurales
  val StructuralFeatureNames: Array[String] = Array(
    "char_length",
    "uppercase_ratio",
    "punctuation_ratio",
    "exclamation_ratio",
    "question_ratio",
    "emphasis_score"
  )

  //Nombres
  val CombinedNumericalFeatureNames: Array[String] =
    LexicalFeatureNames ++ SyntacticFeatureNames ++ StructuralFeatureNames

  //LexicalDocumentFeatures a Vector denso
  def lexicalToVector(f: LexicalDocumentFeatures): Vector = {
    Vectors.dense(
      f.totalTokens.toDouble,
      f.uniqueTokens.toDouble,
      f.avgWordLength,
      f.maxWordLength.toDouble,
      f.longWordCount.toDouble,
      f.stopwordCount.toDouble,
      f.stopwordRatio,
      f.ttr
    )
  }

  //SyntacticDocumentFeatures a Vector denso
  def syntacticToVector(f: SyntacticDocumentFeatures): Vector = {
    Vectors.dense(
      f.pronounRatio,
      f.verbRatio,
      f.adjectiveRatio,
      f.adverbRatio,
      f.nounRatio
    )
  }

  //StructuralDocumentFeatures a Vector denso
  def structuralToVector(f: StructuralDocumentFeatures): Vector = {
    Vectors.dense(
      f.charLength.toDouble,
      f.uppercaseRatio,
      f.punctuationRatio,
      f.exclamationRatio,
      f.questionRatio,
      f.emphasisScore
    )
  }

  //Polarity dentro del rango
  def isValidPolarity(polarity: Double): Boolean = {
    !polarity.isNaN && !polarity.isInfinity && polarity >= 1.0 && polarity <= 5.0
  }

  //DocumentType registrada en el codificador
  def isValidType(docType: String, encoder: LabelEncoder): Boolean = {
    encoder.isValid(docType)
  }

  //Validez global de la etiqueta
  def isValidLabel(
      polarity: Double,
      docType: String,
      target: TargetVariable,
      encoder: LabelEncoder = LabelEncoder.RestMexTypeEncoder
  ): Boolean = {
    target match {
      case TargetVariable.Polarity => isValidPolarity(polarity)
      case TargetVariable.DocumentType => isValidType(docType, encoder)
    }
  }

  //Resuelve y valida la etiqueta
  def resolveLabel(
      polarity: Double,
      docType: String,
      target: TargetVariable,
      encoder: LabelEncoder = LabelEncoder.RestMexTypeEncoder
  ): Double = {
    target match {
      case TargetVariable.Polarity =>
        if (!isValidPolarity(polarity)) {
          throw new IllegalArgumentException(
            s"Valor de Polarity inválido o fuera de rango [1.0, 5.0]: $polarity"
          )
        }
        polarity

      case TargetVariable.DocumentType =>
        encoder.encode(docType)
    }
  }

  def toLabeledPointsLexical(
      rddLex: RDD[LexicalDocumentFeatures],
      target: TargetVariable = TargetVariable.Polarity,
      encoder: LabelEncoder = LabelEncoder.RestMexTypeEncoder
  ): RDD[LabeledPoint] = {
    rddLex.flatMap { f =>
      if (isValidLabel(f.polarity, f.documentType, target, encoder)) {
        val label = resolveLabel(f.polarity, f.documentType, target, encoder)
        val features = lexicalToVector(f)
        Some(LabeledPoint(label, features))
      } else None
    }
  }

  def toLabeledPointsSyntactic(
      rddSyn: RDD[SyntacticDocumentFeatures],
      target: TargetVariable = TargetVariable.Polarity,
      encoder: LabelEncoder = LabelEncoder.RestMexTypeEncoder
  ): RDD[LabeledPoint] = {
    rddSyn.flatMap { f =>
      if (isValidLabel(f.polarity, f.documentType, target, encoder)) {
        val label = resolveLabel(f.polarity, f.documentType, target, encoder)
        val features = syntacticToVector(f)
        Some(LabeledPoint(label, features))
      } else None
    }
  }

  def toLabeledPointsStructural(
      rddStr: RDD[StructuralDocumentFeatures],
      target: TargetVariable = TargetVariable.Polarity,
      encoder: LabelEncoder = LabelEncoder.RestMexTypeEncoder
  ): RDD[LabeledPoint] = {
    rddStr.flatMap { f =>
      if (isValidLabel(f.polarity, f.documentType, target, encoder)) {
        val label = resolveLabel(f.polarity, f.documentType, target, encoder)
        val features = structuralToVector(f)
        Some(LabeledPoint(label, features))
      } else None
    }
  }

  //Combina las tres familias numéricas
  def toLabeledPointsCombinedNumerical(
      rddLex: RDD[LexicalDocumentFeatures],
      rddSyn: RDD[SyntacticDocumentFeatures],
      rddStr: RDD[StructuralDocumentFeatures],
      target: TargetVariable = TargetVariable.Polarity,
      encoder: LabelEncoder = LabelEncoder.RestMexTypeEncoder
  ): RDD[LabeledPoint] = {
    val lexById = rddLex.keyBy(_.id)
    val synById = rddSyn.keyBy(_.id)
    val strById = rddStr.keyBy(_.id)

    lexById.join(synById).join(strById).flatMap { case (id, ((lex, syn), str)) =>
      if (isValidLabel(lex.polarity, lex.documentType, target, encoder)) {
        val label = resolveLabel(lex.polarity, lex.documentType, target, encoder)
        val combinedValues = Array(
          lex.totalTokens.toDouble,
          lex.uniqueTokens.toDouble,
          lex.avgWordLength,
          lex.maxWordLength.toDouble,
          lex.longWordCount.toDouble,
          lex.stopwordCount.toDouble,
          lex.stopwordRatio,
          lex.ttr,
          syn.pronounRatio,
          syn.verbRatio,
          syn.adjectiveRatio,
          syn.adverbRatio,
          syn.nounRatio,
          str.charLength.toDouble,
          str.uppercaseRatio,
          str.punctuationRatio,
          str.exclamationRatio,
          str.questionRatio,
          str.emphasisScore
        )
        Some(LabeledPoint(label, Vectors.dense(combinedValues)))
      } else None
    }
  }

//Características léxicas desde un CSV y las convierte a RDD
  def readLexicalCsvRDD(spark: SparkSession, path: String): RDD[LexicalDocumentFeatures] = {
    val df = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv(path)

    df.rdd.map { row =>
      LexicalDocumentFeatures(
        id = row.getAs[Number]("id").longValue(),
        totalTokens = row.getAs[Number]("total_tokens").longValue(),
        uniqueTokens = row.getAs[Number]("unique_tokens").longValue(),
        avgWordLength = row.getAs[Number]("avg_word_length").doubleValue(),
        maxWordLength = row.getAs[Number]("max_word_length").intValue(),
        longWordCount = row.getAs[Number]("long_word_count").longValue(),
        stopwordCount = row.getAs[Number]("stopword_count").longValue(),
        stopwordRatio = row.getAs[Number]("stopword_ratio").doubleValue(),
        ttr = row.getAs[Number]("ttr").doubleValue(),
        polarity = row.getAs[Number]("Polarity").doubleValue(),
        documentType = row.getAs[String]("Type")
      )
    }
  }

  def readSyntacticCsvRDD(spark: SparkSession, path: String): RDD[SyntacticDocumentFeatures] = {
    val df = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv(path)

    df.rdd.map { row =>
      SyntacticDocumentFeatures(
        id = row.getAs[Number]("id").longValue(),
        pronounRatio = row.getAs[Number]("pronoun_ratio").doubleValue(),
        verbRatio = row.getAs[Number]("verb_ratio").doubleValue(),
        adjectiveRatio = row.getAs[Number]("adjective_ratio").doubleValue(),
        adverbRatio = row.getAs[Number]("adverb_ratio").doubleValue(),
        nounRatio = row.getAs[Number]("noun_ratio").doubleValue(),
        polarity = row.getAs[Number]("Polarity").doubleValue(),
        documentType = row.getAs[String]("Type")
      )
    }
  }

  def readStructuralCsvRDD(spark: SparkSession, path: String): RDD[StructuralDocumentFeatures] = {
    val df = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .csv(path)

    df.rdd.map { row =>
      StructuralDocumentFeatures(
        id = row.getAs[Number]("id").longValue(),
        charLength = row.getAs[Number]("char_length").longValue(),
        uppercaseRatio = row.getAs[Number]("uppercase_ratio").doubleValue(),
        punctuationRatio = row.getAs[Number]("punctuation_ratio").doubleValue(),
        exclamationRatio = row.getAs[Number]("exclamation_ratio").doubleValue(),
        questionRatio = row.getAs[Number]("question_ratio").doubleValue(),
        emphasisScore = row.getAs[Number]("emphasis_score").doubleValue(),
        polarity = row.getAs[Number]("Polarity").doubleValue(),
        documentType = row.getAs[String]("Type")
      )
    }
  }
}
