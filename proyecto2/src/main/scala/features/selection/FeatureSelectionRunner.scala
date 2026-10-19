package features.selection
import org.apache.spark.sql.{SparkSession, Row}
import org.apache.spark.sql.types.StructType
import org.apache.spark.rdd.RDD
import org.apache.spark.mllib.regression.LabeledPoint
import java.io.File
import DataDocuments.{
  Document,
  LexicalDocumentFeatures,
  SyntacticDocumentFeatures,
  StructuralDocumentFeatures,
  TokenizedDocument
}
import features.FeatureEngineeringRunner
import features.{WordNGramExtractor, NGramConfig}
import vocabulary.Vocabulary
import vocabulary.BagOfWords

//Separa, ajusta y evalúa estadísticamente la selección de características
object FeatureSelectionRunner {

  //Parseo
  def parseDocumentsRDD(rddWithId: RDD[Row], schemaWithId: StructType): RDD[Document] = {
    val idIdx = schemaWithId.fieldIndex("id")
    val titleIdx = schemaWithId.fieldIndex("Title")
    val reviewIdx = schemaWithId.fieldIndex("Review")
    val polIdx = schemaWithId.fieldIndex("Polarity")
    val townIdx = schemaWithId.fieldIndex("Town")
    val regIdx = schemaWithId.fieldIndex("Region")
    val typeIdx = schemaWithId.fieldIndex("Type")

    rddWithId.map { row =>
      val id = row.getLong(idIdx)
      val title = if (row.isNullAt(titleIdx)) "" else row.getString(titleIdx)
      val review = if (row.isNullAt(reviewIdx)) "" else row.getString(reviewIdx)
      val polarity = if (row.isNullAt(polIdx)) Double.NaN else {
        row.get(polIdx) match {
          case d: java.lang.Double => d.doubleValue()
          case f: java.lang.Float => f.doubleValue()
          case i: java.lang.Integer => i.toDouble
          case l: java.lang.Long => l.toDouble
          case s: java.lang.Short => s.toDouble
          case b: java.lang.Byte => b.toDouble
          case str: String => scala.util.Try(str.toDouble).getOrElse(Double.NaN)
          case _ => Double.NaN
        }
      }
      val town = if (row.isNullAt(townIdx)) "" else row.getString(townIdx)
      val region = if (row.isNullAt(regIdx)) "" else row.getString(regIdx)
      val docType = if (row.isNullAt(typeIdx)) "" else row.getString(typeIdx)

      Document(id, title, review, polarity, town, region, docType)
    }
  }

  //Extracción estructural
  //Parámetros alpha, beta y gamma tomados de FeatureEngineeringRunner
  def extractStructuralRDD(docs: RDD[Document]): RDD[StructuralDocumentFeatures] = {
    docs.map { doc =>
      val extractor = features.StructuralFeatureExtractor.getOrCreateWorkerInstance(
        features.StructuralFeatureExtractor.DefaultAlpha,
        features.StructuralFeatureExtractor.DefaultBeta,
        features.StructuralFeatureExtractor.DefaultGamma
      )
      extractor.extract(doc)
    }
  }

  def main(args: Array[String]): Unit = {
    val isSample = args.contains("--only-sample")
    val forceLiveExtract = args.contains("--extract-live")

    val spark = SparkSession.builder()
      .appName("FeatureSelectionOfficialRunner")
      .master("local[*]")
      .config("spark.driver.memory", "4g")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    val datasetPath = FeatureEngineeringRunner.resolveDatasetPath()
    println("SELECCIÓN ESTADÍSTICA DE CARACTERÍSTICAS")
    println(s"Dataset origen: $datasetPath")
    println(s"Modo de ejecución: ${if (isSample) "Muestra reducida (500 registros)" else "Corpus Completo Oficial"}")

    try {
      //Lectura y conversión del df
      val dfRaw = spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("multiLine", "true")
        .option("escape", "\"")
        .csv(datasetPath)

      val rddRaw = dfRaw.rdd

      //Asignación determinista de ID y mapeo
      val (rddWithId, schemaWithId) = FeatureEngineeringRunner.ensureDeterministicIdRDD(rddRaw, dfRaw.schema, spark)
      val allDocsRDD = parseDocumentsRDD(rddWithId, schemaWithId)
      val documentsRDD = (if (isSample) {
        allDocsRDD.filter(_.id < 500L)
      } else {
        allDocsRDD
      }).cache()

      val totalRecords = documentsRDD.count()
      println(s"Total de documentos a procesar: $totalRecords")

      //Partición de entrenamiento
      println("\nParticionando dataset 80/20")
      val Array(trainDocsRDD, testDocsRDD) = documentsRDD.randomSplit(Array(0.8, 0.2), seed = 2025L)
      trainDocsRDD.cache()
      testDocsRDD.cache()
      val trainCount = trainDocsRDD.count()
      val testCount = testDocsRDD.count()
      println(s"- Entrenamiento: $trainCount registros")
      println(s"- Prueba: $testCount registros")
      println("FAMILIA 1: CARACTERÍSTICAS NUMÉRICAS CONTINUAS")

      val suffix = if (isSample) "sample_500.csv" else "full.csv"
      val lexCsvPath = s"info_data/feature_engineering/lexical_features_$suffix"
      val synCsvPath = s"info_data/feature_engineering/syntactic_features_$suffix"
      val strCsvPath = s"info_data/feature_engineering/structural_features_$suffix"

      val precomputedExist = !forceLiveExtract &&
        new File(lexCsvPath).exists() &&
        new File(synCsvPath).exists() &&
        new File(strCsvPath).exists()

      val (trainLexRDD, trainSynRDD, trainStrRDD, testLexRDD, testSynRDD, testStrRDD) = if (precomputedExist) {
        println(s"Cargando características numéricas: $suffix")
        val allLexRDD = NumericalFeatureAdapter.readLexicalCsvRDD(spark, lexCsvPath)
        val allSynRDD = NumericalFeatureAdapter.readSyntacticCsvRDD(spark, synCsvPath)
        val allStrRDD = NumericalFeatureAdapter.readStructuralCsvRDD(spark, strCsvPath)

        val trainKeysRDD = trainDocsRDD.map(d => (d.id, ())).cache()
        val testKeysRDD = testDocsRDD.map(d => (d.id, ())).cache()

        val trLex = allLexRDD.keyBy(_.id).join(trainKeysRDD).map(_._2._1).cache()
        val trSyn = allSynRDD.keyBy(_.id).join(trainKeysRDD).map(_._2._1).cache()
        val trStr = allStrRDD.keyBy(_.id).join(trainKeysRDD).map(_._2._1).cache()

        val teLex = allLexRDD.keyBy(_.id).join(testKeysRDD).map(_._2._1).cache()
        val teSyn = allSynRDD.keyBy(_.id).join(testKeysRDD).map(_._2._1).cache()
        val teStr = allStrRDD.keyBy(_.id).join(testKeysRDD).map(_._2._1).cache()

        trainKeysRDD.unpersist()
        testKeysRDD.unpersist()

        (trLex, trSyn, trStr, teLex, teSyn, teStr)
      } else {
        println("Extrayendo características")
        val lexicalExtractor = new features.LexicalFeatureExtractor()
        val syntacticExtractor = new features.SyntacticFeatureExtractor()

        val trLex = lexicalExtractor.extractRDD(trainDocsRDD).cache()
        val trSyn = syntacticExtractor.extractRDD(trainDocsRDD).cache()
        val trStr = extractStructuralRDD(trainDocsRDD).cache()

        val teLex = lexicalExtractor.extractRDD(testDocsRDD).cache()
        val teSyn = syntacticExtractor.extractRDD(testDocsRDD).cache()
        val teStr = extractStructuralRDD(testDocsRDD).cache()

        (trLex, trSyn, trStr, teLex, teSyn, teStr)
      }
      println("EVALUACIÓN 1.A: POLARITY (Rating 1.0 - 5.0) -> Correlación de Pearson")

      val trainLpPolarity = NumericalFeatureAdapter.toLabeledPointsCombinedNumerical(
        trainLexRDD, trainSynRDD, trainStrRDD, TargetVariable.Polarity
      ).cache()
      val testLpPolarity = NumericalFeatureAdapter.toLabeledPointsCombinedNumerical(
        testLexRDD, testSynRDD, testStrRDD, TargetVariable.Polarity
      ).cache()

      val corrPolarityConfig = FeatureSelectorConfig(
        method = SelectionMethod.Correlation(correlationType = "pearson", numTopFeatures = Some(10)),
        target = TargetVariable.Polarity,
        featureNames = Some(NumericalFeatureAdapter.CombinedNumericalFeatureNames)
      )

      val corrPolaritySelector = new StatisticalFeatureSelector(corrPolarityConfig)
      val corrPolarityModel = corrPolaritySelector.fit(trainLpPolarity)
      println(corrPolarityModel.summary)

      val reducedTestPolarity = corrPolarityModel.transform(testLpPolarity)
      println(s"Conjunto de prueba transformado exitosamente a dimensión: ${reducedTestPolarity.first().features.size}")
      println("EVALUACIÓN 1.B: DOCUMENT TYPE (Nominal) -> ANOVA F-test de un factor")
      println("Justificación: Type es categórica nominal. ANOVA F-test mide la razón de")
      println("varianza interclase vs intraclase y es matemáticamente invariante a permutaciones.")

      val trainLpType = NumericalFeatureAdapter.toLabeledPointsCombinedNumerical(
        trainLexRDD, trainSynRDD, trainStrRDD, TargetVariable.DocumentType
      ).cache()
      val testLpType = NumericalFeatureAdapter.toLabeledPointsCombinedNumerical(
        testLexRDD, testSynRDD, testStrRDD, TargetVariable.DocumentType
      ).cache()

      val anovaTypeConfig = FeatureSelectorConfig(
        method = SelectionMethod.AnovaF(numTopFeatures = Some(10)),
        target = TargetVariable.DocumentType,
        featureNames = Some(NumericalFeatureAdapter.CombinedNumericalFeatureNames)
      )

      val anovaTypeSelector = new StatisticalFeatureSelector(anovaTypeConfig)
      val anovaTypeModel = anovaTypeSelector.fit(trainLpType)
      println(anovaTypeModel.summary)

      val reducedTestType = anovaTypeModel.transform(testLpType)
      println(s"Conjunto de prueba transformado exitosamente a dimensión: ${reducedTestType.first().features.size}")

      //Liberación 
      trainLpPolarity.unpersist()
      testLpPolarity.unpersist()
      trainLpType.unpersist()
      testLpType.unpersist()
      trainLexRDD.unpersist()
      trainSynRDD.unpersist()
      trainStrRDD.unpersist()
      testLexRDD.unpersist()
      testSynRDD.unpersist()
      testStrRDD.unpersist()

      println("FAMILIA 2: VECTORES DISPERSOS DE TÉRMINOS (BAG OF WORDS - UNIGRAMAS)")
      println("Método: Chi-Cuadrada de Independencia con Estadísticas Reales")

      val minFreq = if (totalRecords < 1000) 2 else 5
      println(s"\nConstruyendo vocabulario de palabras exclusivamente a partir de trainDocsRDD (frecuencia mínima = $minFreq)")
      val tokenizer = new preprocessing.BasicTokenizer()
      val normalizer = new preprocessing.BasicTextNormalizer()
      val stopwordFilter = new preprocessing.SpanishStopwordFilter()

      val trainTokenizedRDD: RDD[TokenizedDocument] = trainDocsRDD.map { doc =>
        val norm = normalizer.normalize(doc.text)
        val tokens = tokenizer.tokenize(norm)
        val filtered = stopwordFilter.remove(tokens)
        TokenizedDocument(doc.id, filtered)
      }.cache()

      val vocabData = Vocabulary.build(trainTokenizedRDD, minFrequency = minFreq)
      val vocabSize = vocabData.tokenToId.size
      println(s"Tamaño del vocabulario de palabras aprendido exclusivamente en train: $vocabSize términos")

      // BoW para entrenamiento con representación BINARIA para Chi-Cuadrada
      val trainBowRDD = BagOfWords.build(trainTokenizedRDD, vocabData)
      val trainLabelsRDD = trainDocsRDD.map(d => (d.id, (d.polarity, d.documentType)))
      val trainLpBinaryTerms = TermFeatureAdapter.toBinaryLabeledPointsBow(
        trainBowRDD, trainLabelsRDD, vocabSize, TargetVariable.DocumentType
      ).cache()

      //BoW para prueba
      val testTokenizedRDD: RDD[TokenizedDocument] = testDocsRDD.map { doc =>
        val norm = normalizer.normalize(doc.text)
        val tokens = tokenizer.tokenize(norm)
        val filtered = stopwordFilter.remove(tokens)
        TokenizedDocument(doc.id, filtered)
      }
      val testBowRDD = BagOfWords.build(testTokenizedRDD, vocabData)
      val testLabelsRDD = testDocsRDD.map(d => (d.id, (d.polarity, d.documentType)))
      val testLpBinaryTerms = TermFeatureAdapter.toBinaryLabeledPointsBow(
        testBowRDD, testLabelsRDD, vocabSize, TargetVariable.DocumentType
      ).cache()

      println("\nAjustando ChiSqSelector para seleccionar los Top 50 términos discriminantes de Type")
      val chiSqConfig = FeatureSelectorConfig(
        method = SelectionMethod.ChiSquare(selectorType = "numTopFeatures", numTopFeatures = 50),
        target = TargetVariable.DocumentType,
        vocabulary = Some(vocabData.idToToken)
      )

      val chiSqSelector = new StatisticalFeatureSelector(chiSqConfig)
      val chiSqModel = chiSqSelector.fit(trainLpBinaryTerms)
      println(chiSqModel.summary)

      val reducedTestTerms = chiSqModel.transform(testLpBinaryTerms)
      println(s"Conjunto de prueba transformado exitosamente a dimensión reducida: ${reducedTestTerms.first().features.size}")

      //Chi2 y formato explícito de p-value
      println("\nTop 15 términos unigramas más discriminantes para DocumentType:")
      val topScores = chiSqModel.featureScores.filter(_.selected).sortBy(-_.score).take(15)
      topScores.zipWithIndex.foreach { case (fs, i) =>
        println(f"  ${i + 1}%2d. '${fs.featureName}%-20s'  Chi2 = ${fs.score}%10.2f  (p-val: ${fs.formattedPValue})")
      }
      trainTokenizedRDD.unpersist()
      trainLpBinaryTerms.unpersist()
      testLpBinaryTerms.unpersist()

      println("FAMILIA 3: EXPERIMENTO INDEPENDIENTE CON N-GRAMAS DE PALABRAS (BIGRAMAS)")
      println("Método: Extracción de Bigramas + Chi-Cuadrada sobre Presencia Binaria")

      val bigramExtractor = new WordNGramExtractor(NGramConfig.Bigram)

      //Extracción distribuida de bigramas a partir del texto
      val trainBigramsRDD: RDD[TokenizedDocument] = bigramExtractor.extractRDD(trainDocsRDD).map {
        case (id, bigrams) => TokenizedDocument(id, bigrams)
      }.cache()

      val bigramMinFreq = if (totalRecords < 1000) 2 else 5
      println(s"Construyendo vocabulario de bigramas exclusivamente en train (frecuencia mínima = $bigramMinFreq)")
      val bigramVocab = Vocabulary.build(trainBigramsRDD, minFrequency = bigramMinFreq)
      val bigramVocabSize = bigramVocab.tokenToId.size
      println(s"Tamaño del vocabulario de bigramas aprendido en train: $bigramVocabSize bigramas")

      //Representación BoW y proyección binaria para bigramas en train
      val trainBowBigrams = BagOfWords.build(trainBigramsRDD, bigramVocab)
      val trainLpBinaryBigrams = TermFeatureAdapter.toBinaryLabeledPointsBow(
        trainBowBigrams, trainLabelsRDD, bigramVocabSize, TargetVariable.DocumentType
      ).cache()

      //Extracción y proyección de bigramas en test con el vocabulario previamente fijado de train
      val testBigramsRDD: RDD[TokenizedDocument] = bigramExtractor.extractRDD(testDocsRDD).map {
        case (id, bigrams) => TokenizedDocument(id, bigrams)
      }
      val testBowBigrams = BagOfWords.build(testBigramsRDD, bigramVocab)
      val testLpBinaryBigrams = TermFeatureAdapter.toBinaryLabeledPointsBow(
        testBowBigrams, testLabelsRDD, bigramVocabSize, TargetVariable.DocumentType
      ).cache()

      println("\nAjustando ChiSqSelector para seleccionar los Top 50 bigramas discriminantes de Type")
      val chiBigramConfig = FeatureSelectorConfig(
        method = SelectionMethod.ChiSquare(selectorType = "numTopFeatures", numTopFeatures = 50),
        target = TargetVariable.DocumentType,
        vocabulary = Some(bigramVocab.idToToken)
      )

      val chiBigramSelector = new StatisticalFeatureSelector(chiBigramConfig)
      val chiBigramModel = chiBigramSelector.fit(trainLpBinaryBigrams)
      println(chiBigramModel.summary)

      val reducedTestBigrams = chiBigramModel.transform(testLpBinaryBigrams)
      println(s"Conjunto de prueba transformado exitosamente a dimensión reducida: ${reducedTestBigrams.first().features.size}")

      println("\nTop 15 bigramas más discriminantes para DocumentType:")
      val topBigramScores = chiBigramModel.featureScores.filter(_.selected).sortBy(-_.score).take(15)
      topBigramScores.zipWithIndex.foreach { case (fs, i) =>
        println(f"  ${i + 1}%2d. '${fs.featureName}%-30s'  Chi2 = ${fs.score}%10.2f  (p-val: ${fs.formattedPValue})")
      }

      trainBigramsRDD.unpersist()
      trainLpBinaryBigrams.unpersist()
      testLpBinaryBigrams.unpersist()

      trainDocsRDD.unpersist()
      testDocsRDD.unpersist()
      documentsRDD.unpersist()
    } finally {
      spark.stop()
    }
  }
}
