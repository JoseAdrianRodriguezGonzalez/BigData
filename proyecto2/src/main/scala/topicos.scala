import org.apache.spark.rdd.RDD
import DataDocuments.Document
import topics.LDAModel
import preprocessing.{
  BasicTextNormalizer,
  TextPipeline,
  BasicTokenizer,
  SpanishStopwordFilter,
  BasicTokenizerFilter
}
import vocabulary.{Vocabulary, BagOfWords, Tfidf}
import topics.BertfreeEmbedding

object TopicosPipeline{

    def fitLdaByPolarity(
    documents: RDD[Document],
    targetPolarity: Int,
    customStopWords: Option[Set[String]] = None,
    numTopics: Int = 10,
    maxIterations: Int = 100,
    minDocFreq: Int = 2
    ): Unit = {
        val normalizer = new BasicTextNormalizer()
        val tokenizer = new BasicTokenizer()
        val stopwordFilter = new SpanishStopwordFilter()
        val tokenizerFilter = new BasicTokenizerFilter()

        val pipeline = new TextPipeline(normalizer, tokenizer, stopwordFilter, tokenizerFilter)

        val tokenizedDocs = documents.filter(_.polarity == targetPolarity).map(pipeline.process)

        var cleanedDocs = tokenizedDocs

        if (customStopWords.isDefined && customStopWords.get.nonEmpty) {
            val lowerStopWords = customStopWords.get.map(_.toLowerCase)
            cleanedDocs = tokenizedDocs.map { doc =>
            val cleanTokens = doc.tokens.filterNot(word => lowerStopWords.contains(word.toLowerCase))
            doc.copy(tokens = cleanTokens)
            }
        }

        val vocabulary = Vocabulary.build(cleanedDocs, minDocFreq)
        val bagOfWordsDocs = BagOfWords.build(cleanedDocs, vocabulary)
        val ldaModel = LDAModel.build(
            bagOfWordsDocs,
            vocabularySize = vocabulary.tokenToId.size,
            numTopics = numTopics,
            maxIterations = maxIterations
        )

        val topics = ldaModel.describeTopics(10)
        topics.zipWithIndex.foreach { case ((wordIds, weights), topicId) =>
            println(s"\nTopic $topicId")
            wordIds.zip(weights).foreach { case (wordId, weight) =>
            val word = vocabulary.idToToken(wordId)
            println(f"  $word%-20s $weight%.4f")
            }
        }


        ()
    }

    def fitBertfreeByPolarity(
      documents: RDD[Document],
      targetPolarity: Int,
      dimensions: Int = 100,
      numClusters: Int = 10,
      minDocFreq: Int = 2,
      wordsPerTopic: Int = 10
    ): Unit = {

        val normalizer = new BasicTextNormalizer()
        val tokenizer = new BasicTokenizer()
        val stopwordFilter = new SpanishStopwordFilter()
        val tokenizerFilter = new BasicTokenizerFilter()

        val pipeline = new TextPipeline(
            normalizer,
            tokenizer,
            stopwordFilter,
            tokenizerFilter
        )

        val cleanedDocs = documents
        .filter(_.polarity == targetPolarity)
        .map(pipeline.process)

        val vocabulary = Vocabulary.build(cleanedDocs, minDocFreq)
        val bagOfWordsDocs = BagOfWords.build(cleanedDocs, vocabulary)
        val tfidfDocs = Tfidf.build(bagOfWordsDocs)

        val clusters = BertfreeEmbedding.build(
tfidfDocument = tfidfDocs,
      vocabularySize = vocabulary.tokenToId.size,
      dimensions = dimensions,
      numClusters = numClusters
        )

        val topics = BertfreeEmbedding.extractTopics(
        clusters = clusters,
        bowDocuments = bagOfWordsDocs,
        vocabulary = vocabulary,
        wordsPerTopic = wordsPerTopic
        )

        topics.foreach { topic =>
        println(s"\nTopic ${topic.id}")
        topic.words.foreach { case (word, score) =>
            println(f"  $word%-20s $score%.4f")
        }
        }
        ()
  }


}

