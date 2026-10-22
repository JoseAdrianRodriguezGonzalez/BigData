package training
import org.apache.spark.rdd.RDD
import org.apache.spark.mllib.linalg.{Vector, Vectors, DenseVector, SparseVector}
import org.apache.spark.mllib.regression.LabeledPoint
import DataDocuments.{Document, TokenizedDocument, VocabularyData}
import features.{LexicalFeatureExtractor, SyntacticFeatureExtractor, StructuralFeatureExtractor}
import features.{WordNGramExtractor, NGramConfig}
import features.selection.{
  StatisticalFeatureSelector,
  FeatureSelectorConfig,
  FeatureSelectionModel,
  SelectionMethod,
  TargetVariable,
  LabelEncoder,
  NumericalFeatureAdapter
}
import analysis.{SentimentAnalyzer, SentimentFeatures}
import preprocessing.{BasicTokenizer, BasicTextNormalizer, SpanishStopwordFilter}
import vocabulary.Vocabulary

object FeaturePipelines {

  //Nombres de características numéricas
  val NumericalFeatureNames: Array[String] = NumericalFeatureAdapter.CombinedNumericalFeatureNames

  //Caracterusticas de sentimiento y negación
  val SentimentFeatureNames: Array[String] = Array(
    "positive_density",
    "negative_density",
    "positive_count",
    "negative_count",
    "lexical_sentiment_score",
    "sentiment_intensity",
    "intensifier_count",
    "intensifier_density",
    "negation_count",
    "negated_positive_count",
    "negated_negative_count",
    "negated_sentiment_score",
    "average_negation_scope",
    "transition_rate",
    "adversarial_connector_count"
  )

  //Modelo de escalado por desviación estándar sin centrado
  case class ScaleModel(stdDevs: Array[Double]) extends Serializable {
    def transform(v: Vector): Vector = {
      val arr = v.toArray
      val scaled = new Array[Double](arr.length)
      var i = 0
      while (i < arr.length) {
        val s = stdDevs(i)
        scaled(i) = if (s > 1e-12) arr(i) / s else arr(i)
        i += 1
      }
      Vectors.dense(scaled)
    }

    def transformRDD(rdd: RDD[(Long, Vector)]): RDD[(Long, Vector)] = {
      val modelBroadcast = rdd.sparkContext.broadcast(this)
      rdd.mapValues(v => modelBroadcast.value.transform(v))
    }
  }

  object ScaleModel {
    case class AccMoments(count: Long, sum: Array[Double], sumSq: Array[Double]) extends Serializable {
      def merge(other: AccMoments): AccMoments = {
        val nSum = new Array[Double](sum.length)
        val nSumSq = new Array[Double](sumSq.length)
        var i = 0
        while (i < sum.length) {
          nSum(i) = sum(i) + other.sum(i)
          nSumSq(i) = sumSq(i) + other.sumSq(i)
          i += 1
        }
        AccMoments(count + other.count, nSum, nSumSq)
      }
    }

    def fit(trainRDD: RDD[(Long, Vector)]): ScaleModel = {
      val moments = trainRDD.mapPartitions { iter =>
        if (!iter.hasNext) Iterator.empty
        else {
          var cnt = 0L
          var s: Array[Double] = null
          var sq: Array[Double] = null
          while (iter.hasNext) {
            val (_, v) = iter.next()
            val arr = v.toArray
            if (s == null) {
              s = new Array[Double](arr.length)
              sq = new Array[Double](arr.length)
            }
            var i = 0
            while (i < arr.length) {
              val x = arr(i)
              s(i) += x
              sq(i) += x * x
              i += 1
            }
            cnt += 1L
          }
          Iterator.single(AccMoments(cnt, s, sq))
        }
      }.reduce(_.merge(_))

      val n = moments.count.toDouble
      val stdDevs = (0 until moments.sum.length).map { i =>
        val mean = moments.sum(i) / n
        val variance = (moments.sumSq(i) / n) - (mean * mean)
        val nonNegativeVar = math.max(0.0, variance)
        val sd = math.sqrt(nonNegativeVar)
        if (sd > 1e-12) sd else 1.0
      }.toArray

      ScaleModel(stdDevs)
    }
  }

  //Familia A: Numéricas (19)
  def extractNumericalFeatures(docsRDD: RDD[Document]): RDD[(Long, Vector)] = {
    docsRDD.map { doc =>
      val lex = LexicalFeatureExtractor.getOrCreateWorkerInstance(7, "/stopwords/spanish.txt").extractFromText(doc.text)
      val syn = SyntacticFeatureExtractor.getOrCreateWorkerExtractor(SyntacticFeatureExtractor.DefaultModelResourcePath).extractFromText(doc.text)
      val str = StructuralFeatureExtractor.getOrCreateWorkerInstance(
        StructuralFeatureExtractor.DefaultAlpha,
        StructuralFeatureExtractor.DefaultBeta,
        StructuralFeatureExtractor.DefaultGamma
      ).extractFromText(doc.text)

      val values = Array(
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
      (doc.id, Vectors.dense(values))
    }
  }

  //Familia B: Sentimiento y Negación (15)
  def extractSentimentFeatures(docsRDD: RDD[Document]): RDD[(Long, Vector)] = {
    val analyzer = new SentimentAnalyzer(maxNegationWindow = 3)
    val rawSent = analyzer.extractFromDocumentsRDD(docsRDD, text => text.split("\\s+").toSeq)

    rawSent.map { case (id, f) =>
      val values = Array(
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
      (id, Vectors.dense(values))
    }
  }

  //Tokenizadores
  def tokenizeUnigrams(docsRDD: RDD[Document]): RDD[TokenizedDocument] = {
    docsRDD.mapPartitions { iter =>
      val normalizer = new BasicTextNormalizer()
      val tokenizer = new BasicTokenizer()
      val stopwordFilter = new SpanishStopwordFilter()

      iter.map { doc =>
        val norm = normalizer.normalize(doc.text)
        val tokens = tokenizer.tokenize(norm)
        val filtered = stopwordFilter.remove(tokens)
        TokenizedDocument(doc.id, filtered)
      }
    }
  }

  def tokenizeBigrams(docsRDD: RDD[Document]): RDD[TokenizedDocument] = {
    val bigramExtractor = new WordNGramExtractor(NGramConfig.Bigram)
    bigramExtractor.extractRDD(docsRDD).map { case (id, bigrams) =>
      TokenizedDocument(id, bigrams)
    }
  }

  //Modelo TF-IDF Sublineal
  case class SublinearTfIdfModel(
      vocabData: VocabularyData,
      idfMap: Map[Int, Double],
      nTrain: Long
  ) extends Serializable {
    val vocabSize: Int = vocabData.tokenToId.size

    def computeTfidfRDD(tokenizedRDD: RDD[TokenizedDocument]): RDD[(Long, Vector)] = {
      val bVocab = tokenizedRDD.sparkContext.broadcast(vocabData.tokenToId)
      val bIdf = tokenizedRDD.sparkContext.broadcast(idfMap)
      val vSize = vocabSize

      tokenizedRDD.map { doc =>
        val vMap = bVocab.value
        val idf = bIdf.value

        val counts = new scala.collection.mutable.HashMap[Int, Double]()
        doc.tokens.foreach { t =>
          vMap.get(t) match {
            case Some(tid) =>
              counts.put(tid, counts.getOrElse(tid, 0.0) + 1.0)
            case None => // Fuera del vocabulario se ignora
          }
        }

        val sorted = counts.toSeq.sortBy(_._1)
        val indices = sorted.map(_._1).toArray
        val values = sorted.map { case (tid, cnt) =>
          val tf = 1.0 + math.log(cnt)
          val termIdf = idf.getOrElse(tid, 0.0)
          tf * termIdf
        }.toArray

        (doc.id, Vectors.sparse(vSize, indices, values))
      }
    }

    def computeBinaryRDD(tokenizedRDD: RDD[TokenizedDocument]): RDD[(Long, Vector)] = {
      val bVocab = tokenizedRDD.sparkContext.broadcast(vocabData.tokenToId)
      val vSize = vocabSize

      tokenizedRDD.map { doc =>
        val vMap = bVocab.value
        val presentIds = doc.tokens.flatMap(vMap.get).distinct.sorted.toArray
        val values = Array.fill(presentIds.length)(1.0)
        (doc.id, Vectors.sparse(vSize, presentIds, values))
      }
    }
  }

  object SublinearTfIdfModel {
    def fit(trainTokens: RDD[TokenizedDocument], minFrequency: Long): SublinearTfIdfModel = {
      val vocabData = Vocabulary.build(trainTokens, minFrequency = minFrequency)
      val nTrain = trainTokens.count()
      val vocabSize = vocabData.tokenToId.size

      val bVocab = trainTokens.sparkContext.broadcast(vocabData.tokenToId)

      val dfCounts = trainTokens.flatMap { doc =>
        val vMap = bVocab.value
        doc.tokens.flatMap(vMap.get).distinct.map(tid => (tid, 1L))
      }.reduceByKey(_ + _).collect().toMap

      val idfMap = (0 until vocabSize).map { tid =>
        val df = dfCounts.getOrElse(tid, 1L).toDouble
        val idfVal = math.log(nTrain.toDouble / df)
        tid -> idfVal
      }.toMap

      SublinearTfIdfModel(vocabData, idfMap, nTrain)
    }
  }

  def fitChiSquareSelector(
      trainBinaryRDD: RDD[(Long, Vector)],
      trainDocsRDD: RDD[Document],
      target: TargetVariable,
      vocabData: VocabularyData,
      topK: Int = 2000
  ): FeatureSelectionModel = {
    val labelsRDD = trainDocsRDD.map { doc =>
      val label = target match {
        case TargetVariable.Polarity => (doc.polarity.toInt - 1).toDouble
        case TargetVariable.DocumentType => LabelEncoder.RestMexTypeEncoder.encode(doc.documentType)
      }
      (doc.id, label)
    }

    val trainLpRDD = trainBinaryRDD.join(labelsRDD).map { case (_, (vector, label)) =>
      LabeledPoint(label, vector)
    }

    val config = FeatureSelectorConfig(
      method = SelectionMethod.ChiSquare(selectorType = "numTopFeatures", numTopFeatures = topK),
      target = target,
      vocabulary = Some(vocabData.idToToken)
    )

    val selector = new StatisticalFeatureSelector(config)
    selector.fit(trainLpRDD)
  }

  def applySelection(
      tfidfRDD: RDD[(Long, Vector)],
      model: FeatureSelectionModel
  ): RDD[(Long, Vector)] = {
    val modelBroadcast = tfidfRDD.sparkContext.broadcast(model)
    tfidfRDD.mapValues(v => modelBroadcast.value.transform(v))
  }
}
