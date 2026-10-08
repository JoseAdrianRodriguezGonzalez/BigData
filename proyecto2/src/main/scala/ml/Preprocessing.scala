package ml

import org.apache.spark.ml.{Pipeline, PipelineModel}
import org.apache.spark.ml.feature._
import org.apache.spark.ml.linalg.Vector
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._

object Preprocessing {

  sealed trait FeatureExtractorType
  case object TFIDF extends FeatureExtractorType
  case object WORD2VEC extends FeatureExtractorType
  case object NGRAM_TFIDF extends FeatureExtractorType

  case class FeatureConfig(
    extractorType: FeatureExtractorType = TFIDF,
    numFeatures: Int = 1 << 18,
    minDocFreq: Int = 5,
    nGramN: Int = 2,
    word2VecDim: Int = 100,
    word2VecMinCount: Int = 5,
    word2VecWindowSize: Int = 5,
    word2VecMaxIter: Int = 10,
    removeStopWords: Boolean = true,
    stopWordsLang: String = "spanish"
  )

  def createTextColumn(df: DataFrame, titleCol: String = "Title", reviewCol: String = "Review", outputCol: String = "text"): DataFrame = {
    df.withColumn(outputCol, concat_ws(" ", col(titleCol), col(reviewCol)))
  }

  def buildTokenizerStage(inputCol: String = "text", outputCol: String = "tokens"): RegexTokenizer = {
    new RegexTokenizer()
      .setInputCol(inputCol)
      .setOutputCol(outputCol)
      .setPattern("\\s+")
      .setToLowercase(true)
  }

  def buildStopWordsRemoverStage(inputCol: String = "tokens", outputCol: String = "filteredTokens", lang: String = "spanish"): StopWordsRemover = {
    new StopWordsRemover()
      .setInputCol(inputCol)
      .setOutputCol(outputCol)
      .setStopWords(StopWordsRemover.loadDefaultStopWords(lang))
      .setCaseSensitive(false)
  }

  def buildNGramStage(inputCol: String = "filteredTokens", outputCol: String = "ngrams", n: Int = 2): NGram = {
    new NGram()
      .setInputCol(inputCol)
      .setOutputCol(outputCol)
      .setN(n)
  }

  def buildHashingTFStage(inputCol: String, outputCol: String = "rawFeatures", numFeatures: Int = 1 << 18): HashingTF = {
    new HashingTF()
      .setInputCol(inputCol)
      .setOutputCol(outputCol)
      .setNumFeatures(numFeatures)
  }

  def buildIDFStage(inputCol: String = "rawFeatures", outputCol: String = "features", minDocFreq: Int = 5): IDF = {
    new IDF()
      .setInputCol(inputCol)
      .setOutputCol(outputCol)
      .setMinDocFreq(minDocFreq)
  }

  def buildWord2VecStage(inputCol: String = "filteredTokens", outputCol: String = "features", config: FeatureConfig = FeatureConfig()): Word2Vec = {
    new Word2Vec()
      .setInputCol(inputCol)
      .setOutputCol(outputCol)
      .setVectorSize(config.word2VecDim)
      .setMinCount(config.word2VecMinCount)
      .setWindowSize(config.word2VecWindowSize)
      .setMaxIter(config.word2VecMaxIter)
      .setSeed(42L)
  }

  def buildLabelIndexerStage(labelCol: String = "Polarity", outputCol: String = "label"): StringIndexer = {
    new StringIndexer()
      .setInputCol(labelCol)
      .setOutputCol(outputCol)
      .setHandleInvalid("skip")
  }

  def buildTextPreprocessingPipeline(labelCol: String = "Polarity"): Pipeline = {
    val tokenizer = buildTokenizerStage()
    val stopWordsRemover = buildStopWordsRemoverStage()
    val labelIndexer = buildLabelIndexerStage(labelCol)
    new Pipeline().setStages(Array(tokenizer, stopWordsRemover, labelIndexer))
  }

  def buildFeaturePipeline(config: FeatureConfig = FeatureConfig()): Pipeline = {
    val tokenizer = buildTokenizerStage()
    val stopWordsRemover = buildStopWordsRemoverStage()

    val featureStages = config.extractorType match {
      case TFIDF =>
        val hashingTF = buildHashingTFStage("filteredTokens", "rawFeatures", config.numFeatures)
        val idf = buildIDFStage("rawFeatures", "features", config.minDocFreq)
        Array(tokenizer, stopWordsRemover, hashingTF, idf)

      case NGRAM_TFIDF =>
        val ngram = buildNGramStage("filteredTokens", "ngrams", config.nGramN)
        val hashingTF = buildHashingTFStage("ngrams", "rawFeatures", config.numFeatures)
        val idf = buildIDFStage("rawFeatures", "features", config.minDocFreq)
        Array(tokenizer, stopWordsRemover, ngram, hashingTF, idf)

      case WORD2VEC =>
        val word2Vec = buildWord2VecStage("filteredTokens", "features", config)
        Array(tokenizer, stopWordsRemover, word2Vec)
    }

    new Pipeline().setStages(featureStages)
  }

  def buildFullPipeline(config: FeatureConfig = FeatureConfig(), labelCol: String = "Polarity"): Pipeline = {
    val textPipeline = buildTextPreprocessingPipeline(labelCol)
    val featurePipeline = buildFeaturePipeline(config)
    new Pipeline().setStages(textPipeline.getStages ++ featurePipeline.getStages)
  }

  def fitAndTransform(pipeline: Pipeline, df: DataFrame): (PipelineModel, DataFrame) = {
    val model = pipeline.fit(df)
    val transformed = model.transform(df)
    (model, transformed)
  }

  def extractFeatures(
      df: DataFrame,
      config: FeatureConfig = FeatureConfig(),
      titleCol: String = "Title",
      reviewCol: String = "Review",
      labelCol: String = "Polarity"
  ): (PipelineModel, DataFrame) = {
    val withText = createTextColumn(df, titleCol, reviewCol, "text")
    val pipeline = buildFullPipeline(config, labelCol)
    fitAndTransform(pipeline, withText)
  }

  def indexLabelsOnly(df: DataFrame, labelCol: String = "Polarity", outputCol: String = "label"): DataFrame = {
    val withText = createTextColumn(df, titleCol = "Title", reviewCol = "Review", outputCol = "text")
    val indexer = buildLabelIndexerStage(labelCol, outputCol)
    val model = indexer.fit(withText)
    model.transform(withText)
  }

  def getFeatureDim(model: PipelineModel, featuresCol: String = "features"): Int = {
    // Try to extract from the stages
    model.stages.reverse.collectFirst {
      case htf: HashingTF => htf.getNumFeatures
      case w2v: Word2VecModel => w2v.getVectorSize
    }.getOrElse(1 << 18)
  }

  def inferFeatureDim(model: PipelineModel, sampleData: DataFrame, featuresCol: String = "features"): Int = {
    try {
      val transformed = model.transform(sampleData.limit(1))
      val vector = transformed.select(featuresCol).first().getAs[org.apache.spark.ml.linalg.Vector](0)
      vector.size
    } catch {
      case _: Exception => getFeatureDim(model, featuresCol)
    }
  }

  def getFeatureDimFromConfig(config: FeatureConfig): Int = {
    config.extractorType match {
      case TFIDF | NGRAM_TFIDF => config.numFeatures
      case WORD2VEC => config.word2VecDim
    }
  }

  def buildFeaturePipelineStages(config: FeatureConfig = FeatureConfig()): Array[org.apache.spark.ml.PipelineStage] = {
    val tokenizer = buildTokenizerStage()
    val stopWordsRemover = buildStopWordsRemoverStage()

    config.extractorType match {
      case TFIDF =>
        val hashingTF = buildHashingTFStage("filteredTokens", "rawFeatures", config.numFeatures)
        val idf = buildIDFStage("rawFeatures", "features", config.minDocFreq)
        Array(tokenizer, stopWordsRemover, hashingTF, idf)

      case NGRAM_TFIDF =>
        val ngram = buildNGramStage("filteredTokens", "ngrams", config.nGramN)
        val hashingTF = buildHashingTFStage("ngrams", "rawFeatures", config.numFeatures)
        val idf = buildIDFStage("rawFeatures", "features", config.minDocFreq)
        Array(tokenizer, stopWordsRemover, ngram, hashingTF, idf)

      case WORD2VEC =>
        val word2Vec = buildWord2VecStage("filteredTokens", "features", config)
        Array(tokenizer, stopWordsRemover, word2Vec)
    }
  }

  def buildTextPreprocessingStages(labelCol: String = "Polarity"): Array[org.apache.spark.ml.PipelineStage] = {
    Array(buildTokenizerStage(), buildStopWordsRemoverStage(), buildLabelIndexerStage(labelCol))
  }
}

object FeatureExtractorFactory {
  import Preprocessing._

  def create(config: FeatureConfig): Pipeline = {
    buildFeaturePipeline(config)
  }

  def createTFIDF(numFeatures: Int = 1 << 18, minDocFreq: Int = 5): Pipeline = {
    create(FeatureConfig(extractorType = TFIDF, numFeatures = numFeatures, minDocFreq = minDocFreq))
  }

  def createNGramTFIDF(n: Int = 2, numFeatures: Int = 1 << 18, minDocFreq: Int = 5): Pipeline = {
    create(FeatureConfig(extractorType = NGRAM_TFIDF, nGramN = n, numFeatures = numFeatures, minDocFreq = minDocFreq))
  }

  def createWord2Vec(dim: Int = 100, minCount: Int = 5, windowSize: Int = 5, maxIter: Int = 10): Pipeline = {
    create(FeatureConfig(
      extractorType = WORD2VEC,
      word2VecDim = dim,
      word2VecMinCount = minCount,
      word2VecWindowSize = windowSize,
      word2VecMaxIter = maxIter
    ))
  }
}