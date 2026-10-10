import org.apache.spark.rdd.RDD
import vocabulary.{Vocabulary, BagOfWords, Tfidf}
import preprocessing.{
  BasicTextNormalizer,
  TextPipeline,
  BasicTokenizer,
  SpanishStopwordFilter,
  BasicTokenizerFilter
}
import DataDocuments.{Document, TfidfDocument}
import org.apache.spark.ml.linalg.{Vector, Vectors}


object Replica_tfidf{

    def magnitud_de_vector(
        doc: RDD[(Int, Double)]
    ): Double = {
        val magnitud = math.sqrt(
                doc.map{
                        case(id, valor) => 
                                valor * valor
                }.sum()
        )
        return magnitud
    }

    def producto_punto(
        doc1: RDD[(Int, Double)],
        doc2: RDD[(Int, Double)]
    ): Double = {
        val punto = doc1.join(doc2).map{
                case(id, (valor1, valor2)) =>
                        valor1 * valor2
                }.sum()
        return punto
    }

    def obtener_centroides(
        documents: RDD[Document]
    ): Map[String, Vector]= {
    //se prepara el preprocesamiento
        val normalizer = new BasicTextNormalizer()
        val tokenizer = new BasicTokenizer()
        val stopwords = new SpanishStopwordFilter()
        val filterTokens = new BasicTokenizerFilter()
        val pipeline = new TextPipeline(normalizer, tokenizer, stopwords, filterTokens)

        //se extraen los documentos(para el id) de cada clase de inetres, en este caso 8 clases   
        val documents_polarity_1 = documents.filter(_.polarity == 1)
        val documents_polarity_2 = documents.filter(_.polarity == 2)
        val documents_polarity_3 = documents.filter(_.polarity == 3)
        val documents_polarity_4 = documents.filter(_.polarity == 4)
        val documents_polarity_5 = documents.filter(_.polarity == 5)

        val documents_attractive = documents.filter(_.documentType == "Attractive")
        val documents_hotel = documents.filter(_.documentType == "Hotel")
        val documents_restaurant = documents.filter(_.documentType == "Restaurant")

        //preprocesamiento y tfidf
        val tokenized_docs = documents.map(pipeline.process)
        val vocabulary_docs = Vocabulary.build(tokenized_docs, 2)
        val bag_of_words_docs = BagOfWords.build(tokenized_docs, vocabulary_docs)
        val tfidf_docs = Tfidf.build(bag_of_words_docs)

        val tam_vocabulary = vocabulary_docs.tokenToId.size


        //calculo de los centroides 
        val centroide_polarity_1 = obtener_centroide(documents_polarity_1, tfidf_docs, tam_vocabulary)
        val centroide_polarity_2 = obtener_centroide(documents_polarity_2, tfidf_docs, tam_vocabulary)
        val centroide_polarity_3 = obtener_centroide(documents_polarity_3, tfidf_docs, tam_vocabulary)
        val centroide_polarity_4 = obtener_centroide(documents_polarity_4, tfidf_docs, tam_vocabulary)
        val centroide_polarity_5 = obtener_centroide(documents_polarity_5, tfidf_docs, tam_vocabulary)

        val centroide_attractive = obtener_centroide(documents_attractive, tfidf_docs, tam_vocabulary)
        val centroide_hotel = obtener_centroide(documents_hotel, tfidf_docs, tam_vocabulary)
        val centroide_restaurant = obtener_centroide(documents_restaurant, tfidf_docs, tam_vocabulary)
        
        val centroides = Map(
                "1" -> centroide_polarity_1,
                "2" -> centroide_polarity_2,
                "3" -> centroide_polarity_3,
                "4" -> centroide_polarity_4,
                "5" -> centroide_polarity_5,
                "attractive" -> centroide_attractive,
                "hotel" -> centroide_hotel,
                "restaurant" -> centroide_restaurant 
        )

        return centroides
    }


    def obtener_centroide(
        documents: RDD[Document],
        tf_idf: RDD[TfidfDocument],
        tam_vocabulary: Int
    ):Vector = {
        //esto se hace para poder hacer el join
        val idkey_documents = documents.keyBy(_.id)
        val idkey_tfidf = tf_idf.keyBy(_.id)
        //se fuiltra en base al Id, para asi tener solo los que nos interesan
        val tf_idf_docs = idkey_tfidf.join(idkey_documents).map{
                case(id, (tfidf, document)) =>
                        tfidf.weights
        }
        //se cuentan la cantidad de dopcumentos de la clase
        val tf_idf_docs_count = tf_idf_docs.count()
        //se calcula el centroide, se "itera" sobre si mismo(pasa de un RDD[TfidfDocument] a uno de RDD[Int, Doubel]), se suman las que tengan la misma llave(primer valopr de la tupla
        // y se divide entre el numero de documentos de la clase a la que pertenecen
        val centroide = tf_idf_docs.flatMap(x => x).reduceByKey(_+_).mapValues(_/tf_idf_docs_count)
        //se hizo par acorregir el error en una corrida, se mandaban en keys(espacios del vector ocupados) numeros no ordenados
        val centroide_ordenado = centroide.sortBy(
                punto =>
                        punto._1,    
        )
        //se obtienen ambos valores para mandarlos asi al vectpr
        val values = centroide_ordenado.values.collect()
        val keys = centroide_ordenado.keys.collect()

        val centroide_vector:Vector = Vectors.sparse(
                tam_vocabulary,
                keys,
                values
        )
        return centroide_vector
    }

    println("aparentemente salio bien todo")

}