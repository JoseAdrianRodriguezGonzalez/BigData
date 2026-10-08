/*

     val documents_tokenized_polarity_1 = documents.filter(_.polarity == 1.0).map(pipeline.process)
     val Vocabulary_polarity_1 = Vocabulary.build(documents_tokenized_polarity_1, 2)
     val bow_polarity_1 = BagOfWords.build(documents_tokenized_polarity_1, Vocabulary_polarity_1)
     val Tfidf_polarity_1 = Tfidf.build(bow_polarity_1)

     val Coordenadas_centroide_polarity_1 = Tfidf_polarity_1.flatMap(_.weights).reduceByKey(_+_).mapValues(/Tfidf_polarity_1.count())

*/
import org.apache.spark.rdd.RDD
import vocabulary.{Vocabulary, BagOfWords, Tfidf}
import preprocessing.{
  BasicTextNormalizer,
  TextPipeline,
  BasicTokenizer,
  SpanishStopwordFilter,
  BasicTokenizerFilter
}
import DataDocuments.Document

object Replica_tfidf{
    def obtener_centroide_por_polaridad(
            documents: RDD[Document],
            targetPolarity: Int,
    ):RDD[(Int, Double)] = {
    val normalizer = new BasicTextNormalizer()
    val tokenizer = new BasicTokenizer()
    val stopwords = new SpanishStopwordFilter()
    val filterTokens = new BasicTokenizerFilter()
    val pipeline = new TextPipeline(normalizer, tokenizer, stopwords, filterTokens)

    val document_tokenized = documents.filter(_.polarity == targetPolarity).map(pipeline.process)
    val vocabulary = Vocabulary.build(document_tokenized, 2)
    val bowdoc = BagOfWords.build(document_tokenized, vocabulary)
    val tfidf = Tfidf.build(bowdoc)
    val num_docs = tfidf.count()

    val centroide = tfidf.flatMap(_.weights).reduceByKey(_+_).mapValues(_/num_docs)
    println("fin")
    return centroide
    }

    def obtener_centroide_por_tipo(
            documents: RDD[Document],
            targetType: String,
    ):RDD[(Int, Double)] = {
    val normalizer = new BasicTextNormalizer()
    val tokenizer = new BasicTokenizer()
    val stopwords = new SpanishStopwordFilter()
    val filterTokens = new BasicTokenizerFilter()
    val pipeline = new TextPipeline(normalizer, tokenizer, stopwords, filterTokens)

    val document_tokenized = documents.filter(_.documentType == targetType).map(pipeline.process)
    val vocabulary = Vocabulary.build(document_tokenized, 2)
    val bowdoc = BagOfWords.build(document_tokenized, vocabulary)
    val tfidf = Tfidf.build(bowdoc)
    val num_docs = tfidf.count()

    val centroide = tfidf.flatMap(_.weights).reduceByKey(_+_).mapValues(_/num_docs)
    println("fin")
    //no convertir a lista o map por ninguna situacion, esta almacennado demasiados comentarios, ocuparia mucho espacio en memoria, el otro como quiera son unos pocos menos, pero igual no hacerlo
    return centroide
    }
}