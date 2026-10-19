package training
import org.apache.spark.sql.{SparkSession, DataFrame, Row}
import org.apache.spark.sql.functions._
import org.apache.spark.rdd.RDD
import org.apache.spark.mllib.linalg.{Vector => MllibVector, Vectors => MllibVectors, DenseVector => MllibDense, SparseVector => MllibSparse}
import org.apache.spark.ml.linalg.{Vector => MlVector, Vectors => MlVectors}
import org.apache.spark.ml.classification.{LogisticRegression, MultilayerPerceptronClassifier}
import org.apache.spark.ml.feature.StandardScaler
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator
import org.apache.spark.mllib.regression.LabeledPoint
import java.io.{File, PrintWriter}
import scala.collection.mutable.ArrayBuffer
import scala.io.Source
import DataDocuments.{Document, TokenizedDocument, VocabularyData, NamedEntity}
import features.{FeatureEngineeringRunner, WordNGramExtractor, NGramConfig, StructuralFeatureExtractor}
import features.selection.{TargetVariable, LabelEncoder, FeatureSelectionModel}
import analysis.{SentimentAnalyzer, NERCoOccurrence}
import preprocessing.{BasicTextNormalizer, BasicTokenizer}

object FamilyEnsembleRunner {
  val OutputDir: String = "info_data/family_ensemble_results"

  case class MetaRow(id: Long, label: Double, fold: Int, features: MlVector)

  case class BaseFamilyResult(
      familyName: String,
      dimension: Int,
      valProbs: Map[Long, Array[Double]],
      testProbs: Map[Long, Array[Double]],
      valMacroF1: Double,
      valAcc: Double,
      testMacroF1: Double,
      testAcc: Double
  )

  case class OofCandidateResult(
      name: String,
      valOofMacroF1: Double,
      valOofAcc: Double,
      oofPredictions: Map[Long, Int]
  )

  //Regex para repetición de 3 o más caracteres idénticos consecutivos
  private val ElongatedRegex = "(?i)(.)\\1{2,}".r

  // Comprueba si un carácter es un signo de puntuación
  private def isPunctuationChar(c: Char): Boolean = {
    val t = Character.getType(c)
    t == Character.CONNECTOR_PUNCTUATION ||
    t == Character.DASH_PUNCTUATION ||
    t == Character.START_PUNCTUATION ||
    t == Character.END_PUNCTUATION ||
    t == Character.INITIAL_QUOTE_PUNCTUATION ||
    t == Character.FINAL_QUOTE_PUNCTUATION ||
    t == Character.OTHER_PUNCTUATION
  }

  // Vocabulario geográfico / entidades comunes en reseñas turísticas mexicanas extraídas de Review
  private val KnownGeoTerms: Set[String] = Set(
    "cancun", "cancún", "guadalajara", "oaxaca", "cdmx", "mexico", "méxico", "monterrey", "puebla",
    "merida", "mérida", "acapulco", "mazatlan", "mazatlán", "puerto vallarta", "vallarta", "los cabos",
    "cabo", "playa del carmen", "tulum", "cozumel", "guanajuato", "san miguel de allende", "queretaro",
    "querétaro", "chapas", "veracruz", "morelia", "zacatecas", "hidalgo", "taxco", "toluca", "playa",
    "centro", "malecon", "malecón", "bahia", "bahía", "parque", "catedral", "museo", "isla", "zona hotelera"
  )

  private val KnownPersonTitles: Set[String] = Set("don", "doña", "señor", "señora", "sr", "sra", "mesero", "gerente")
  private val KnownOrgTerms: Set[String] = Set("hotel", "restaurant", "restaurante", "hostal", "posada", "resort", "bar", "cafeteria", "cafetería", "aeromexico", "volaris")

  //Extracción de Familia C
  def extractDomainFeaturesSingle(doc: Document): MllibVector = {
    //características de sentimiento base
    val analyzer = new SentimentAnalyzer(maxNegationWindow = 3)
    val text = if (doc.text != null) doc.text else ""
    val tokens = text.split("\\s+").filter(_.nonEmpty).toSeq
    val f = analyzer.extractFeatures(tokens)

    val sentValues = Array(
      f.positiveDensity,
      f.negativeDensity,
      f.positiveCount.toDouble,
      f.negativeCount.toDouble,
      f.lexicalSentimentScore,
      f.sentimentIntensity,
      f.intensifierCount.toDouble,
      f.intensifierDensity,
      f.negationCount.toDouble,
      f.negatedPositiveCount.toDouble,
      f.negatedNegativeCount.toDouble,
      f.negatedSentimentScore,
      f.averageNegationScope,
      f.transitionRate,
      f.adversarialConnectorCount.toDouble
    )

    //Detección heurística de entidades/geografía
    if (text.trim.isEmpty) {
      val entityZeros = Array.fill(8)(0.0)
      MllibVectors.dense(sentValues ++ entityZeros)
    } else {
      val lower = text.toLowerCase
      val wordTokens = lower.split("\\s+").map(_.replaceAll("[^\\p{L}\\p{N}]", "")).filter(_.nonEmpty)
      val totalTokens = math.max(1, wordTokens.length)

      // Identificación de menciones geográficas / LOC
      val geoMatches = KnownGeoTerms.filter(term => lower.contains(term))
      val locCount = geoMatches.size.toDouble
      val uniqueLocCount = geoMatches.size.toDouble

      // Identificación de menciones de personas / PER
      val perMatches = wordTokens.count(t => KnownPersonTitles.contains(t))
      val perCount = perMatches.toDouble

      // Identificación de menciones de organizaciones / ORG
      val orgMatches = wordTokens.count(t => KnownOrgTerms.contains(t))
      val orgCount = orgMatches.toDouble

      // Identificación de misceláneos / MISC
      val miscCount = if (lower.contains("festival") || lower.contains("tour") || lower.contains("excursion") || lower.contains("museo")) 1.0 else 0.0

      val totalEntities = locCount + perCount + orgCount + miscCount
      val entityRate = totalEntities / totalTokens.toDouble
      val geoMentionsCount = locCount

      val entityValues = Array(
        totalEntities,
        entityRate,
        locCount,
        perCount,
        orgCount,
        miscCount,
        uniqueLocCount,
        geoMentionsCount
      )

      MllibVectors.dense(sentValues ++ entityValues)
    }
  }

  def extractDomainFeatures(docsRDD: RDD[Document]): RDD[(Long, MllibVector)] = {
    docsRDD.map(doc => (doc.id, extractDomainFeaturesSingle(doc)))
  }

  //Extracción de Familia D
  def extractStructuralFeaturesSingle(doc: Document): MllibVector = {
    val text = if (doc.text != null) doc.text else ""
    if (text.isEmpty) {
      MllibVectors.dense(new Array[Double](12))
    } else {
      val charLen = text.length.toDouble
      val words = text.toLowerCase.split("\\s+").map(_.replaceAll("[^\\p{L}\\p{N}]", "")).filter(_.nonEmpty)
      val tokenCount = words.length.toDouble
      val avgTokenLen = if (words.nonEmpty) words.map(_.length).sum.toDouble / words.length.toDouble else 0.0

      val punctCount = text.count(isPunctuationChar).toDouble
      val punctRatio = punctCount / charLen

      val exclCount = text.count(c => c == '!' || c == '¡').toDouble
      val exclamationRatio = exclCount / charLen

      val questCount = text.count(c => c == '?' || c == '¿').toDouble
      val questionRatio = questCount / charLen

      val letterCount = text.count(Character.isLetter)
      val upperCount = text.count(Character.isUpperCase)
      val uppercaseRatio = if (letterCount > 0) upperCount.toDouble / letterCount.toDouble else 0.0

      //Repetición y énfasis
      val strExtractor = StructuralFeatureExtractor.getOrCreateWorkerInstance(0.33, 0.33, 0.34)
      val emphasisScore = strExtractor.extractFromText(text).emphasisScore

      //Longitud máxima de racha de caracteres idénticos consecutivos
      var maxCharRun = 1
      var currentRun = 1
      var i = 1
      while (i < text.length) {
        if (text(i) == text(i - 1) && Character.isLetterOrDigit(text(i))) {
          currentRun += 1
          if (currentRun > maxCharRun) maxCharRun = currentRun
        } else {
          currentRun = 1
        }
        i += 1
      }
      val charRepMaxRun = maxCharRun.toDouble

      // Palabras con alargamiento
      val elongatedWordsCount = words.count(w => ElongatedRegex.findFirstIn(w).isDefined).toDouble

      // Repetición de palabras adyacentes
      var adjWordRepeatCount = 0
      var j = 1
      while (j < words.length) {
        if (words(j) == words(j - 1)) {
          adjWordRepeatCount += 1
        }
        j += 1
      }
      val adjWordRepRatio = if (tokenCount > 0) adjWordRepeatCount.toDouble / tokenCount else 0.0

      val values = Array(
        charLen,
        tokenCount,
        avgTokenLen,
        punctRatio,
        exclamationRatio,
        questionRatio,
        uppercaseRatio,
        emphasisScore,
        charRepMaxRun,
        elongatedWordsCount,
        adjWordRepeatCount.toDouble,
        adjWordRepRatio
      )
      MllibVectors.dense(values)
    }
  }

  def extractStructuralFeatures(docsRDD: RDD[Document]): RDD[(Long, MllibVector)] = {
    docsRDD.map(doc => (doc.id, extractStructuralFeaturesSingle(doc)))
  }

  // --- 3. Tokenización y Trigramas para Familia B ---
  def tokenizeTrigrams(docsRDD: RDD[Document]): RDD[TokenizedDocument] = {
    val trigramExtractor = new WordNGramExtractor(NGramConfig.Trigram)
    trigramExtractor.extractRDD(docsRDD).map { case (id, trigrams) =>
      TokenizedDocument(id, trigrams)
    }
  }

  // Concatena tres vectores de Mllib preservando dispersión
  def concatenateThreeVectors(v1: MllibVector, v2: MllibVector, v3: MllibVector): MllibVector = {
    val totalSize = v1.size + v2.size + v3.size
    val indices = new ArrayBuffer[Int]()
    val values = new ArrayBuffer[Double]()

    def appendVector(v: MllibVector, offset: Int): Unit = {
      v match {
        case sv: MllibSparse =>
          var i = 0
          while (i < sv.indices.length) {
            val valAt = sv.values(i)
            if (valAt != 0.0) {
              indices += (offset + sv.indices(i))
              values += valAt
            }
            i += 1
          }
        case dv: MllibDense =>
          var i = 0
          while (i < dv.values.length) {
            val valAt = dv.values(i)
            if (valAt != 0.0) {
              indices += (offset + i)
              values += valAt
            }
            i += 1
          }
      }
    }

    appendVector(v1, 0)
    appendVector(v2, v1.size)
    appendVector(v3, v1.size + v2.size)

    MllibVectors.sparse(totalSize, indices.toArray, values.toArray)
  }

  //X = [P(A), P(B), P(C), P(D)]
  def assembleMetaVector(
      probA: Array[Double],
      probB: Array[Double],
      probC: Array[Double],
      probD: Array[Double]
  ): MlVector = {
    require(probA.length == probB.length && probB.length == probC.length && probC.length == probD.length,
      s"Dimensiones incompatibles de probabilidades: ${probA.length}, ${probB.length}, ${probC.length}, ${probD.length}")
    val combined = probA ++ probB ++ probC ++ probD
    MlVectors.dense(combined)
  }

  def isValidProbability(probs: Array[Double]): Boolean = {
    if (probs == null || probs.isEmpty) false
    else {
      val isNonNeg = probs.forall(p => !p.isNaN && !p.isInfinity && p >= 0.0)
      val sum = probs.sum
      isNonNeg && math.abs(sum - 1.0) < 1e-3
    }
  }

  // Calcula pesos de clase inversamente proporcionales a la frecuencia en Train
  def computeClassWeights(labels: Seq[Double]): Map[Double, Double] = {
    val total = labels.length.toDouble
    val counts = labels.groupBy(identity).mapValues(_.length.toDouble)
    val numClasses = counts.size.toDouble
    counts.map { case (label, count) =>
      val weight = total / (numClasses * count)
      label -> weight
    }
  }

  //Spark ML Vector
  def mllibToMlVector(v: MllibVector): MlVector = {
    v match {
      case sv: MllibSparse => MlVectors.sparse(sv.size, sv.indices, sv.values)
      case dv: MllibDense  => MlVectors.dense(dv.values)
    }
  }

  //Macro F1 y Accuracy
  def evaluatePredictions(df: DataFrame, labelCol: String = "label", predCol: String = "prediction"): (Double, Double) = {
    val f1Eval = new MulticlassClassificationEvaluator()
      .setLabelCol(labelCol)
      .setPredictionCol(predCol)
      .setMetricName("f1") // weighted/macro según evaluator; calculamos macro exacto manual para rigor

    val accEval = new MulticlassClassificationEvaluator()
      .setLabelCol(labelCol)
      .setPredictionCol(predCol)
      .setMetricName("accuracy")

    val acc = accEval.evaluate(df)

    //Macro F1 no ponderado exacto
    val rddPairs = df.select(col(labelCol).cast("int"), col(predCol).cast("int")).rdd.map(r => (r.getInt(0), r.getInt(1)))
    val numClasses = df.select(col(labelCol)).distinct().count().toInt
    val counts = Array.ofDim[Long](numClasses, numClasses)
    rddPairs.collect().foreach { case (lbl, prd) =>
      if (lbl >= 0 && lbl < numClasses && prd >= 0 && prd < numClasses) {
        counts(lbl)(prd) += 1L
      }
    }
    val macroF1 = ensemble.PairedBootstrapRunner.computeMacroF1(counts, numClasses)
    (macroF1, acc)
  }

  //Ejecución completa
  def runExperimentForTarget(
      spark: SparkSession,
      target: TargetVariable,
      trainDocs: RDD[Document],
      valDocs: RDD[Document],
      testDocs: RDD[Document]
  ): Unit = {
    val targetName = target match {
      case TargetVariable.Polarity => "Polarity"
      case TargetVariable.DocumentType => "Type"
    }
    val numClasses = target match {
      case TargetVariable.Polarity => 5
      case TargetVariable.DocumentType => 3
    }
    println(s"STACKING POR FAMILIAS DE CARACTERÍSTICAS — OBJETIVO: $targetName ($numClasses Clases)")

    val resolveLabelFunc: Document => Double = doc => target match {
      case TargetVariable.Polarity => (doc.polarity.toInt - 1).toDouble
      case TargetVariable.DocumentType => LabelEncoder.RestMexTypeEncoder.encode(doc.documentType)
    }

    val trainLabelsMap = trainDocs.map(d => d.id -> resolveLabelFunc(d)).collect().toMap
    val valLabelsMap = valDocs.map(d => d.id -> resolveLabelFunc(d)).collect().toMap
    val testLabelsMap = testDocs.map(d => d.id -> resolveLabelFunc(d)).collect().toMap
    val classWeightsMap = computeClassWeights(trainLabelsMap.values.toSeq)

    println("\nExtrayendo y Seleccionando Características para las 4 Familias")

    //Familia A (Léxica: TF-IDF Unigramas, Chi2 K=2000)
    println("1. Extrayendo Familia A (Léxica: Unigramas TF-IDF + Chi2)")
    val trainUniTokens = FeaturePipelines.tokenizeUnigrams(trainDocs).cache()
    val valUniTokens = FeaturePipelines.tokenizeUnigrams(valDocs).cache()
    val testUniTokens = FeaturePipelines.tokenizeUnigrams(testDocs).cache()

    val uniModel = FeaturePipelines.SublinearTfIdfModel.fit(trainUniTokens, minFrequency = 5L)
    val trainUniTfidf = uniModel.computeTfidfRDD(trainUniTokens).cache()
    val valUniTfidf = uniModel.computeTfidfRDD(valUniTokens).cache()
    val testUniTfidf = uniModel.computeTfidfRDD(testUniTokens).cache()
    val trainUniBinary = uniModel.computeBinaryRDD(trainUniTokens).cache()

    val chiUni = FeaturePipelines.fitChiSquareSelector(trainUniBinary, trainDocs, target, uniModel.vocabData, 2000)
    val trainVecA = FeaturePipelines.applySelection(trainUniTfidf, chiUni).cache()
    val valVecA = FeaturePipelines.applySelection(valUniTfidf, chiUni).cache()
    val testVecA = FeaturePipelines.applySelection(testUniTfidf, chiUni).cache()
    println(f"   -> Familia A lista: Dimensión ${chiUni.outputDimension} (Vocabulario base: ${uniModel.vocabSize}%,d)")

    //Familia B (Contexto Local: Unigramas + Bigramas + Trigramas, Chi2 K=2000 por orden)
    println("2. Extrayendo Familia B (Contexto Local: Unigramas + Bigramas + Trigramas)")
    val trainBiTokens = FeaturePipelines.tokenizeBigrams(trainDocs).cache()
    val valBiTokens = FeaturePipelines.tokenizeBigrams(valDocs).cache()
    val testBiTokens = FeaturePipelines.tokenizeBigrams(testDocs).cache()
    val biModel = FeaturePipelines.SublinearTfIdfModel.fit(trainBiTokens, minFrequency = 5L)
    val trainBiTfidf = biModel.computeTfidfRDD(trainBiTokens).cache()
    val valBiTfidf = biModel.computeTfidfRDD(valBiTokens).cache()
    val testBiTfidf = biModel.computeTfidfRDD(testBiTokens).cache()
    val trainBiBinary = biModel.computeBinaryRDD(trainBiTokens).cache()
    val chiBi = FeaturePipelines.fitChiSquareSelector(trainBiBinary, trainDocs, target, biModel.vocabData, 2000)
    val trainBiSel = FeaturePipelines.applySelection(trainBiTfidf, chiBi).cache()
    val valBiSel = FeaturePipelines.applySelection(valBiTfidf, chiBi).cache()
    val testBiSel = FeaturePipelines.applySelection(testBiTfidf, chiBi).cache()

    val trainTriTokens = tokenizeTrigrams(trainDocs).cache()
    val valTriTokens = tokenizeTrigrams(valDocs).cache()
    val testTriTokens = tokenizeTrigrams(testDocs).cache()
    val triModel = FeaturePipelines.SublinearTfIdfModel.fit(trainTriTokens, minFrequency = 5L)
    val trainTriTfidf = triModel.computeTfidfRDD(trainTriTokens).cache()
    val valTriTfidf = triModel.computeTfidfRDD(valTriTokens).cache()
    val testTriTfidf = triModel.computeTfidfRDD(testTriTokens).cache()
    val trainTriBinary = triModel.computeBinaryRDD(trainTriTokens).cache()
    val chiTri = FeaturePipelines.fitChiSquareSelector(trainTriBinary, trainDocs, target, triModel.vocabData, 2000)
    val trainTriSel = FeaturePipelines.applySelection(trainTriTfidf, chiTri).cache()
    val valTriSel = FeaturePipelines.applySelection(valTriTfidf, chiTri).cache()
    val testTriSel = FeaturePipelines.applySelection(testTriTfidf, chiTri).cache()

    //A (Unigramas) + Bigramas + Trigramas para B
    val trainVecB = trainVecA.join(trainBiSel).join(trainTriSel).map { case (id, ((vU, vB), vT)) =>
      (id, concatenateThreeVectors(vU, vB, vT))
    }.cache()
    val valVecB = valVecA.join(valBiSel).join(valTriSel).map { case (id, ((vU, vB), vT)) =>
      (id, concatenateThreeVectors(vU, vB, vT))
    }.cache()
    val testVecB = testVecA.join(testBiSel).join(testTriSel).map { case (id, ((vU, vB), vT)) =>
      (id, concatenateThreeVectors(vU, vB, vT))
    }.cache()
    val dimB = chiUni.outputDimension + chiBi.outputDimension + chiTri.outputDimension
    println(f"-> Familia B lista: Dimensión $dimB (Uni=${chiUni.outputDimension}, Bi=${chiBi.outputDimension}, Tri=${chiTri.outputDimension})")

    //Familia C (Dominio: Sentimiento + Detección Heurística de Entidades/Geografía, 23 dimensiones)
    println("3. Extrayendo Familia C (Dominio: 15 Sentimiento + 8 Detección Heurística de Entidades/Geografía)")
    val trainCRaw = extractDomainFeatures(trainDocs).cache()
    val valCRaw = extractDomainFeatures(valDocs).cache()
    val testCRaw = extractDomainFeatures(testDocs).cache()
    val scalerC = FeaturePipelines.ScaleModel.fit(trainCRaw)
    val trainVecC = scalerC.transformRDD(trainCRaw).cache()
    val valVecC = scalerC.transformRDD(valCRaw).cache()
    val testVecC = scalerC.transformRDD(testCRaw).cache()
    println(s"-> Familia C lista: Dimensión 23 escalada con parámetros exclusivos de Train")

    //Familia D (Estructural: Longitud, Puntuación, Mayúsculas y Repetición, 12 dimensiones)
    println("4. Extrayendo Familia D (Estructural: 12 características calculadas desde Review)")
    val trainDRaw = extractStructuralFeatures(trainDocs).cache()
    val valDRaw = extractStructuralFeatures(valDocs).cache()
    val testDRaw = extractStructuralFeatures(testDocs).cache()
    val scalerD = FeaturePipelines.ScaleModel.fit(trainDRaw)
    val trainVecD = scalerD.transformRDD(trainDRaw).cache()
    val valVecD = scalerD.transformRDD(valDRaw).cache()
    val testVecD = scalerD.transformRDD(testDRaw).cache()
    println(s"-> Familia D lista: Dimensión 12 escalada con parámetros exclusivos de Train")
    println("\nEntrenando los 4 Modelos Base (Logistic Regression)")

    def trainAndPredictBaseModel(
        name: String,
        dim: Int,
        trainRDD: RDD[(Long, MllibVector)],
        valRDD: RDD[(Long, MllibVector)],
        testRDD: RDD[(Long, MllibVector)]
    ): BaseFamilyResult = {
      import spark.implicits._

      val bWeights = spark.sparkContext.broadcast(classWeightsMap)
      val trainDf = spark.createDataFrame(
        trainRDD.map { case (id, vec) =>
          val lbl = trainLabelsMap(id)
          val w = bWeights.value.getOrElse(lbl, 1.0)
          (id, lbl, w, mllibToMlVector(vec))
        }
      ).toDF("id", "label", "weight", "features")

      val valDf = spark.createDataFrame(
        valRDD.map { case (id, vec) =>
          val lbl = valLabelsMap(id)
          (id, lbl, 1.0, mllibToMlVector(vec))
        }
      ).toDF("id", "label", "weight", "features")

      val testDf = spark.createDataFrame(
        testRDD.map { case (id, vec) =>
          val lbl = testLabelsMap(id)
          (id, lbl, 1.0, mllibToMlVector(vec))
        }
      ).toDF("id", "label", "weight", "features")

      val lr = new LogisticRegression()
        .setLabelCol("label")
        .setFeaturesCol("features")
        .setWeightCol("weight")
        .setMaxIter(100)
        .setRegParam(0.1)
        .setElasticNetParam(0.0)

      val model = lr.fit(trainDf)

      val valPredDf = model.transform(valDf)
      val testPredDf = model.transform(testDf)

      val (vF1, vAcc) = evaluatePredictions(valPredDf)
      val (tF1, tAcc) = evaluatePredictions(testPredDf)

      val valProbs = valPredDf.select("id", "probability").rdd.map { r =>
        val id = r.getLong(0)
        val p = r.getAs[MlVector](1).toArray
        require(isValidProbability(p), s"Probabilidad inválida en $name para id $id")
        id -> p
      }.collect().toMap

      val testProbs = testPredDf.select("id", "probability").rdd.map { r =>
        val id = r.getLong(0)
        val p = r.getAs[MlVector](1).toArray
        require(isValidProbability(p), s"Probabilidad inválida en $name para id $id")
        id -> p
      }.collect().toMap

      println(f"   [$name%-10s | Dim=$dim%5d] Val OOF Macro F1: $vF1%.4f (Acc: $vAcc%.4f) | Test Macro F1: $tF1%.4f (Acc: $tAcc%.4f)")
      BaseFamilyResult(name, dim, valProbs, testProbs, vF1, vAcc, tF1, tAcc)
    }
    val resA = trainAndPredictBaseModel("Model_A", chiUni.outputDimension, trainVecA, valVecA, testVecA)
    val resB = trainAndPredictBaseModel("Model_B", dimB, trainVecB, valVecB, testVecB)
    val resC = trainAndPredictBaseModel("Model_C", 23, trainVecC, valVecC, testVecC)
    val resD = trainAndPredictBaseModel("Model_D", 12, trainVecD, valVecD, testVecD)

    println("\nX = [P(A), P(B), P(C), P(D)]")
    val valIds = valDocs.map(_.id).collect().sorted
    val testIds = testDocs.map(_.id).collect().sorted

    // Asignación determinista de 5 folds sobre Val
    val valMetaRows = valIds.map { id =>
      val pA = resA.valProbs(id)
      val pB = resB.valProbs(id)
      val pC = resC.valProbs(id)
      val pD = resD.valProbs(id)
      val metaVec = assembleMetaVector(pA, pB, pC, pD)
      val fold = (math.abs(id.hashCode) % 5).toInt
      MetaRow(id, valLabelsMap(id), fold, metaVec)
    }

    val testMetaRows = testIds.map { id =>
      val pA = resA.testProbs(id)
      val pB = resB.testProbs(id)
      val pC = resC.testProbs(id)
      val pD = resD.testProbs(id)
      val metaVec = assembleMetaVector(pA, pB, pC, pD)
      MetaRow(id, testLabelsMap(id), -1, metaVec)
    }

    val metaDim = 4 * numClasses
    require(valMetaRows.head.features.size == metaDim, s"Dimensión meta errónea: ${valMetaRows.head.features.size} != $metaDim")
    println(s"Matriz meta creada: Val=${valMetaRows.length}%,d ejemplos, Test=${testMetaRows.length}%,d ejemplos. Dimensión: $metaDim.")

    println("\nEvaluación Out-Of-Fold (5 Folds) en Validación")
    import spark.implicits._

    val valMetaDf = spark.createDataFrame(valMetaRows).toDF("id", "label", "fold", "features").cache()
    val testMetaDf = spark.createDataFrame(testMetaRows).toDF("id", "label", "fold", "features").cache()

    //Promedio simple de probabilidades P = 1/4 * sum(P_i)
    val avgOofPreds = valMetaRows.map { r =>
      val arr = r.features.toArray
      val avgProbs = new Array[Double](numClasses)
      var c = 0
      while (c < numClasses) {
        avgProbs(c) = (arr(c) + arr(numClasses + c) + arr(2 * numClasses + c) + arr(3 * numClasses + c)) / 4.0
        c += 1
      }
      val pred = avgProbs.zipWithIndex.maxBy(_._1)._2
      r.id -> pred
    }.toMap

    val avgPairs = valMetaRows.map(r => (r.label.toInt, avgOofPreds(r.id)))
    val avgMatrix = Array.ofDim[Long](numClasses, numClasses)
    avgPairs.foreach { case (l, p) => avgMatrix(l)(p) += 1L }
    val avgMacroF1 = ensemble.PairedBootstrapRunner.computeMacroF1(avgMatrix, numClasses)
    val avgAcc = avgPairs.count(p => p._1 == p._2).toDouble / valMetaRows.length.toDouble
    println(f"   [SimpleAverage    ] Val OOF Macro F1: $avgMacroF1%.4f (Acc: $avgAcc%.4f)")

    // Función evaluadora para meta-modelos de Spark ML con escalado por fold
    def runFoldCvSparkMl(
        name: String,
        createModel: () => org.apache.spark.ml.Estimator[_]
    ): OofCandidateResult = {
      val oofPredBuffer = new ArrayBuffer[(Long, Int, Int)]()

      for (f <- 0 until 5) {
        val trainFoldDf = valMetaDf.filter(col("fold") =!= f)
        val holdoutFoldDf = valMetaDf.filter(col("fold") === f)

        val scaler = new StandardScaler()
          .setInputCol("features")
          .setOutputCol("scaledFeatures")
          .setWithMean(false)
          .setWithStd(true)
          .fit(trainFoldDf)

        val scaledTrain = scaler.transform(trainFoldDf)
        val scaledHoldout = scaler.transform(holdoutFoldDf)

        val estimator = createModel()
        // Configura featuresCol si corresponde
        val fitModel = estimator match {
          case lr: LogisticRegression =>
            lr.setFeaturesCol("scaledFeatures").setLabelCol("label").fit(scaledTrain)
          case mlp: MultilayerPerceptronClassifier =>
            mlp.setFeaturesCol("scaledFeatures").setLabelCol("label").fit(scaledTrain)
        }

        val predDf = fitModel match {
          case m: org.apache.spark.ml.classification.LogisticRegressionModel => m.transform(scaledHoldout)
          case m: org.apache.spark.ml.classification.MultilayerPerceptronClassificationModel => m.transform(scaledHoldout)
        }

        val foldPreds = predDf.select("id", "label", "prediction").rdd.map { row =>
          (row.getLong(0), row.getDouble(1).toInt, row.getDouble(2).toInt)
        }.collect()

        oofPredBuffer ++= foldPreds
      }

      val counts = Array.ofDim[Long](numClasses, numClasses)
      oofPredBuffer.foreach { case (_, lbl, prd) => counts(lbl)(prd) += 1L }
      val mF1 = ensemble.PairedBootstrapRunner.computeMacroF1(counts, numClasses)
      val acc = oofPredBuffer.count(p => p._2 == p._3).toDouble / oofPredBuffer.length.toDouble
      val predMap = oofPredBuffer.map(p => p._1 -> p._3).toMap
      println(f"   [$name%-18s] Val OOF Macro F1: $mF1%.4f (Acc: $acc%.4f)")
      OofCandidateResult(name, mF1, acc, predMap)
    }

    val resAvg = OofCandidateResult("SimpleAverage", avgMacroF1, avgAcc, avgOofPreds)
    val resLr001 = runFoldCvSparkMl("Meta_LR_reg0.01", () => new LogisticRegression().setRegParam(0.01).setMaxIter(100))
    val resLr01 = runFoldCvSparkMl("Meta_LR_reg0.1", () => new LogisticRegression().setRegParam(0.1).setMaxIter(100))
    val resLr10 = runFoldCvSparkMl("Meta_LR_reg1.0", () => new LogisticRegression().setRegParam(1.0).setMaxIter(100))

    val mlpLayers = if (numClasses == 5) Array(metaDim, 16, 5) else Array(metaDim, 16, 3)
    val resMlp = runFoldCvSparkMl("Meta_MLP", () => new MultilayerPerceptronClassifier().setLayers(mlpLayers).setBlockSize(128).setSeed(42L).setMaxIter(100))

    val allCandidates = Seq(resAvg, resLr001, resLr01, resLr10, resMlp)
    // Selección bloqueada estrictamente por Val OOF Macro F1 (desempate determinista por nombre)
    val selectedCandidate = allCandidates.maxBy(c => (c.valOofMacroF1, c.name))
    println(s"\nPIPELINE SELECCIONADO EN VAL OOF: ${selectedCandidate.name} (Val OOF F1: ${selectedCandidate.valOofMacroF1}%.4f)")
    println(s"\nEntrenando Modelo Final (${selectedCandidate.name}) en Val Completo y Evaluando en Test")

    val (finalTestF1, finalTestAcc, testPredsMap) = if (selectedCandidate.name == "SimpleAverage") {
      val testPreds = testMetaRows.map { r =>
        val arr = r.features.toArray
        val avgProbs = new Array[Double](numClasses)
        var c = 0
        while (c < numClasses) {
          avgProbs(c) = (arr(c) + arr(numClasses + c) + arr(2 * numClasses + c) + arr(3 * numClasses + c)) / 4.0
          c += 1
        }
        val pred = avgProbs.zipWithIndex.maxBy(_._1)._2
        r.id -> pred
      }.toMap
      val pairs = testMetaRows.map(r => (r.label.toInt, testPreds(r.id)))
      val mat = Array.ofDim[Long](numClasses, numClasses)
      pairs.foreach { case (l, p) => mat(l)(p) += 1L }
      val tF1 = ensemble.PairedBootstrapRunner.computeMacroF1(mat, numClasses)
      val tAcc = pairs.count(p => p._1 == p._2).toDouble / testMetaRows.length.toDouble
      (tF1, tAcc, testPreds)
    } else {
      val finalScaler = new StandardScaler()
        .setInputCol("features")
        .setOutputCol("scaledFeatures")
        .setWithMean(false)
        .setWithStd(true)
        .fit(valMetaDf)

      val valScaled = finalScaler.transform(valMetaDf)
      val testScaled = finalScaler.transform(testMetaDf)

      val fittedModel = selectedCandidate.name match {
        case "Meta_LR_reg0.01" => new LogisticRegression().setFeaturesCol("scaledFeatures").setLabelCol("label").setRegParam(0.01).setMaxIter(100).fit(valScaled)
        case "Meta_LR_reg0.1"  => new LogisticRegression().setFeaturesCol("scaledFeatures").setLabelCol("label").setRegParam(0.1).setMaxIter(100).fit(valScaled)
        case "Meta_LR_reg1.0"  => new LogisticRegression().setFeaturesCol("scaledFeatures").setLabelCol("label").setRegParam(1.0).setMaxIter(100).fit(valScaled)
        case "Meta_MLP"        => new MultilayerPerceptronClassifier().setFeaturesCol("scaledFeatures").setLabelCol("label").setLayers(mlpLayers).setBlockSize(128).setSeed(42L).setMaxIter(100).fit(valScaled)
      }

      val testPredDf = fittedModel match {
        case m: org.apache.spark.ml.classification.LogisticRegressionModel => m.transform(testScaled)
        case m: org.apache.spark.ml.classification.MultilayerPerceptronClassificationModel => m.transform(testScaled)
      }

      val (tF1, tAcc) = evaluatePredictions(testPredDf)
      val tPreds = testPredDf.select("id", "prediction").rdd.map(r => r.getLong(0) -> r.getDouble(1).toInt).collect().toMap
      (tF1, tAcc, tPreds)
    }

    println(f"Métricas Finales de Test para Propuesta 2 ($targetName):")
    println(f" - Pipeline Seleccionado: ${selectedCandidate.name}")
    println(f" - Test Macro F1: $finalTestF1%.4f")
    println(f" - Test Accuracy: $finalTestAcc%.4f")

    new File(OutputDir).mkdirs()

    //Métricas de Modelos Base A, B, C, D
    val basePw = new PrintWriter(new File(s"$OutputDir/${targetName}_family_base_metrics.csv"), "UTF-8")
    basePw.println("family,model_type,dimension,val_macro_f1,val_accuracy,test_macro_f1,test_accuracy")
    Seq(resA, resB, resC, resD).foreach { b =>
      basePw.println(f"${b.familyName},LogisticRegression,${b.dimension},${b.valMacroF1}%.4f,${b.valAcc}%.4f,${b.testMacroF1}%.4f,${b.testAcc}%.4f")
    }
    basePw.close()

    //Tabla de Selección OOF
    val oofPw = new PrintWriter(new File(s"$OutputDir/${targetName}_family_oof_selection.csv"), "UTF-8")
    oofPw.println("candidate,val_oof_macro_f1,val_oof_accuracy,selected")
    allCandidates.foreach { c =>
      val isSel = c.name == selectedCandidate.name
      oofPw.println(f"${c.name},${c.valOofMacroF1}%.4f,${c.valOofAcc}%.4f,$isSel")
    }
    oofPw.close()

    //Predicciones OOF de Val
    val valPredPw = new PrintWriter(new File(s"$OutputDir/${targetName}_family_oof_predictions.csv"), "UTF-8")
    valPredPw.println("id,label,prediction")
    valIds.foreach { id =>
      val l = valLabelsMap(id).toInt
      val p = selectedCandidate.oofPredictions(id)
      valPredPw.println(s"$id,$l,$p")
    }
    valPredPw.close()

    //Predicciones Finales de Test
    val testPredPw = new PrintWriter(new File(s"$OutputDir/${targetName}_family_test_predictions.csv"), "UTF-8")
    testPredPw.println("id,label,prediction")
    testIds.foreach { id =>
      val l = testLabelsMap(id).toInt
      val p = testPredsMap(id)
      testPredPw.println(s"$id,$l,$p")
    }
    testPredPw.close()

    //Comparación de Arquitecturas: Propuesta 1 vs Propuesta 2
    val p1SummaryFile = new File(s"info_data/ensemble_results/${targetName}_selected_pipeline.csv")
    val (p1Method, p1ValF1, p1ValAcc, p1TestF1, p1TestAcc) = if (p1SummaryFile.exists()) {
      val lines = Source.fromFile(p1SummaryFile, "UTF-8").getLines().drop(1).toArray
      if (lines.nonEmpty) {
        val parts = lines.head.split(",")
        (parts(1), parts(3).toDouble, parts(4).toDouble, parts(5).toDouble, parts(6).toDouble)
      } else ("P1_Unknown", 0.0, 0.0, 0.0, 0.0)
    } else ("P1_Not_Found", 0.0, 0.0, 0.0, 0.0)

    val archCompPw = new PrintWriter(new File(s"$OutputDir/${targetName}_architecture_comparison.csv"), "UTF-8")
    archCompPw.println("proposal,architecture_description,selected_method,meta_dimension,val_oof_macro_f1,val_oof_accuracy,test_macro_f1,test_accuracy")
    archCompPw.println(f"Propuesta_1,Stacking_Algoritmico_5Modelos,$p1Method,17,$p1ValF1%.4f,$p1ValAcc%.4f,$p1TestF1%.4f,$p1TestAcc%.4f")
    archCompPw.println(f"Propuesta_2,Stacking_Familias_4Vistas,${selectedCandidate.name},$metaDim,${selectedCandidate.valOofMacroF1}%.4f,${selectedCandidate.valOofAcc}%.4f,$finalTestF1%.4f,$finalTestAcc%.4f")
    archCompPw.close()

    println(s"Artefactos generados exitosamente para $targetName bajo $OutputDir/")
  }

  def main(args: Array[String]): Unit = {
    val t0Total = System.currentTimeMillis()

    val spark = SparkSession.builder()
      .appName("FamilyEnsembleRunner")
      .master("local[*]")
      .config("spark.driver.memory", "10G")
      .config("spark.sql.shuffle.partitions", "32")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    println("STACKING POR VISTAS / FAMILIAS DE CARACTERÍSTICAS")

    try {
      val datasetPath = FeatureEngineeringRunner.resolveDatasetPath()
      val dfRaw = spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("multiLine", "true")
        .option("escape", "\"")
        .csv(datasetPath)

      val (rddWithId, schemaWithId) = FeatureEngineeringRunner.ensureDeterministicIdRDD(dfRaw.rdd, dfRaw.schema, spark)
      val (validDocsRDD, totalUniverse, validCount, _) = DataPartitioning.parseAndFilterUniverse(rddWithId, schemaWithId)
      val (trainDocs, valDocs, testDocs) = DataPartitioning.stratifiedSplit702010(validDocsRDD, seed = 42L)

      val nTrain = trainDocs.count()
      val nVal = valDocs.count()
      val nTest = testDocs.count()
      println(f"Particiones oficiales verificadas: Train=$nTrain%,d, Val=$nVal%,d, Test=$nTest%,d (Total: ${nTrain + nVal + nTest}%,d)")
      require(nTrain == 145520 && nVal == 41756 && nTest == 20775, "Conteo de particiones no coincide con el oficial")

      // Ejecución para Polarity
      runExperimentForTarget(spark, TargetVariable.Polarity, trainDocs, valDocs, testDocs)

      // Ejecución para Type
      runExperimentForTarget(spark, TargetVariable.DocumentType, trainDocs, valDocs, testDocs)

      // Guardar resumen de dimensiones de familias
      val dimPw = new PrintWriter(new File(s"$OutputDir/family_dimensions_summary.csv"), "UTF-8")
      dimPw.println("family,description,dimension,learned_vocabulary,chi2_k,source_column")
      dimPw.println("Family_A,Lexical_Unigrams_TFIDF,2000,Train_minFreq5,2000,Review")
      dimPw.println("Family_B,Local_Context_Uni_Bi_Tri_TFIDF,6000,Train_minFreq5,2000_each,Review")
      dimPw.println("Family_C,Domain_Sentiment_Plus_Heuristic_Entities_Geo,23,Sentiment15_Plus_HeuristicNER8,NA,Review")
      dimPw.println("Family_D,Structural_Length_Punct_Caps_Repetition,12,Pure_Structural,NA,Review")
      dimPw.close()

      val elapsedMin = (System.currentTimeMillis() - t0Total) / 60000.0
    } finally {
      spark.stop()
    }
  }
}
