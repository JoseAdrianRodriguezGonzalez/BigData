import org.apache.spark.sql.SparkSession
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
import replica.{Replica_tfidf, ClassKey}
import org.apache.spark.broadcast.Broadcast

import analysis.{PopularDestinations, SentimentAnalyzer, NERCoOccurrence, NERPipeline}
import DataDocuments.NamedEntity
import org.apache.spark.sql.functions.{col, regexp_replace}


object Main {
  def main(args: Array[String]): Unit = {
    // Configuración inicial de spark con memoria optimizada para Deep Learning

    val spark = SparkSession
      .builder()
      .appName("TopicModelling")
      .master("local[*]")
      .config("spark.driver.memory", "8G")
      .getOrCreate()

    val reviews = spark.read
    spark.sparkContext.setLogLevel("WARN")
    // Lee el CSV aplicando la codificación correcta para evitar problemas con acentos (como Cancún)
    val datasetPath = features.FeatureEngineeringRunner.resolveDatasetPath()
    val reviewsRaw = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .option("multiLine", "true")
      .option("escape", "\"")
      .csv("data/Rest-Mex_2025_train.csv")
    reviews.printSchema()

    val sc = spark.sparkContext

    val documents = reviews.rdd.zipWithIndex().map { case (row, index) =>
      .option("encoding", "UTF-8")
      .csv(datasetPath)

    reviewsRaw.printSchema()

    // Asignación de ID determinista vía RDD y conversión a DataFrame
    val (rddRawWithId, schemaWithId) = features.FeatureEngineeringRunner.ensureDeterministicIdRDD(reviewsRaw.rdd, reviewsRaw.schema, spark)
    val reviewsWithIdDf = spark.createDataFrame(rddRawWithId, schemaWithId).cache()

    /*
    // Léxicas y Estadísticas
    println("\nExtracción de Características Léxicas y Estadísticas")
    val lexicalExtractor = new features.LexicalFeatureExtractor()
    val dfLexical = lexicalExtractor.extractDataFrame(reviewsWithIdDf, textCol = "Review")

    println("\nMuestra de características léxicas extraídas (5 registros):")
    dfLexical
      .select("id", "Polarity", "Type", "total_tokens", "unique_tokens", "avg_word_length", "max_word_length", "long_word_count", "stopword_count", "stopword_ratio", "ttr", "lexical_features")
      .show(5, truncate = false)

    // Sintácticas Ligeras
    println("\nExtracción de Características Sintácticas Ligeras")
    val syntacticExtractor = new features.SyntacticFeatureExtractor()
    val dfSyntactic = syntacticExtractor.extractDataFrame(dfLexical, textCol = "Review")

    println("\nMuestra de características sintácticas extraídas (5 registros):")
    dfSyntactic
      .select("id", "Polarity", "Type", "pronoun_ratio", "verb_ratio", "adjective_ratio", "adverb_ratio", "noun_ratio", "syntactic_features")
      .show(5, truncate = false)

    // Destinos populares
    println("\n==== Análisis de Destinos Populares ====")
    PopularDestinations.ejecutar(reviewsWithIdDf)
    */
    val documents = rddRawWithId.map { row =>

      Document(
        id = row.getLong(0), // Columna 0: id
        title = if (!row.isNullAt(1)) row.getString(1) else "", // Columna 1: Title
        text = row.getString(2),                            // Columna 2: Review
        polarity = row.getDouble(3),                        // Columna 3: Polarity
        town = row.getString(4),                            // Columna 4: Town
        region = row.getString(5),                          // Columna 5: Region
        documentType = row.getString(6)                     // Columna 6: Type
      )
    }.cache()

    // Características de sentimiento y negación (Dataset Original) vía RDD
    /*
    println("\n==== Extrayendo Características de Sentimiento y Negación (dataset original) ====")

    val sentimentAnalyzer = new SentimentAnalyzer(maxNegationWindow = 3)
    val sentimentFeaturesRDD = sentimentAnalyzer.extractFromDocumentsRDD(documents, text => text.split("\\s+").toSeq)

    sentimentFeaturesRDD.take(5).foreach { case (id, feats) =>
      println(s"Doc $id -> LSS: ${feats.lexicalSentimentScore} | Negaciones: ${feats.negationCount} | Intensificadores: ${feats.intensifierCount}")
    }


    println("Guardando las características...")
    val localFeatures = sentimentFeaturesRDD.collect() 
    new java.io.File("info_data/sentiment").mkdirs()
    val writer = new java.io.PrintWriter(new java.io.File("info_data/sentiment/sentiment_features_original.csv"), "UTF-8")
    
    writer.println("id,positiveDensity,negativeDensity,positiveCount,negativeCount,lexicalSentimentScore,sentimentIntensity,intensifierCount,intensifierDensity,negationCount,negatedPositiveCount,negatedNegativeCount,negatedSentimentScore,averageNegationScope,transitionRate,adversarialConnectorCount")
    
    for ((id, f) <- localFeatures) {
      writer.println(s"$id,${f.positiveDensity},${f.negativeDensity},${f.positiveCount},${f.negativeCount},${f.lexicalSentimentScore},${f.sentimentIntensity},${f.intensifierCount},${f.intensifierDensity},${f.negationCount},${f.negatedPositiveCount},${f.negatedNegativeCount},${f.negatedSentimentScore},${f.averageNegationScope},${f.transitionRate},${f.adversarialConnectorCount}")
    }
    writer.close()
    println("Archivo guardado con éxito en info_data/sentiment/sentiment_features_original.csv")
    */

    //Preprocesamiento de Documentos
    println("\n==== Preprocesamiento de Documentos (Normalización, Tokenización, Stopwords) ====")

    val normalizer = new BasicTextNormalizer()
    val tokenizer = new BasicTokenizer()
    val stopwords = new SpanishStopwordFilter()
    val filterTokens = new BasicTokenizerFilter()

    val pipeline = new TextPipeline(normalizer, tokenizer, stopwords, filterTokens)
    val tokenizedDocuments = documents.map(pipeline.process)

    val vocabulary = Vocabulary.build(tokenizedDocuments, 2)
    println(s"Vocabulary size ${vocabulary.tokenToId.size}")
    vocabulary.tokenToId.toSeq.sortBy(_._2).take(20).foreach {
      case (token, id) => println(s"$id ->$token")

    
    // Características de sentimiento y negación (Dataset Limpio) vía RDD
    /*
    println("\n==== Extrayendo Características de Sentimiento y Negación (Dataset Limpio) ====")

    val sentimentFeaturesCleanedRDD = tokenizedDocuments.map { doc =>
      val analyzer = new SentimentAnalyzer(maxNegationWindow = 3)
      val features = analyzer.extractFeatures(doc.tokens) 
      (doc.id, features)
    }

    sentimentFeaturesCleanedRDD.take(5).foreach { case (id, feats) =>
      println(s"Doc $id -> LSS: ${feats.lexicalSentimentScore} | Negaciones: ${feats.negationCount} | Intensificadores: ${feats.intensifierCount}")
    }

    println("Guardando las características del dataset limpio...")
    val localCleanedFeatures = sentimentFeaturesCleanedRDD.collect() 
    val writerCleaned = new java.io.PrintWriter(new java.io.File("info_data/sentiment/sentiment_features_cleaned.csv"), "UTF-8")
    
    writerCleaned.println("id,positiveDensity,negativeDensity,positiveCount,negativeCount,lexicalSentimentScore,sentimentIntensity,intensifierCount,intensifierDensity,negationCount,negatedPositiveCount,negatedNegativeCount,negatedSentimentScore,averageNegationScope,transitionRate,adversarialConnectorCount")
    
    for ((id, f) <- localCleanedFeatures) {
      writerCleaned.println(s"$id,${f.positiveDensity},${f.negativeDensity},${f.positiveCount},${f.negativeCount},${f.lexicalSentimentScore},${f.sentimentIntensity},${f.intensifierCount},${f.intensifierDensity},${f.negationCount},${f.negatedPositiveCount},${f.negatedNegativeCount},${f.negatedSentimentScore},${f.averageNegationScope},${f.transitionRate},${f.adversarialConnectorCount}")
    }
    writerCleaned.close()
    println("¡Archivo guardado con éxito en info_data/sentiment/sentiment_features_cleaned.csv!")
    */

    // Vocabulario, BoW y TF-IDF
    /*
    val vocabulary = Vocabulary.build(tokenizedDocuments, 2)
    
    println(s"\nVocabulary size ${vocabulary.tokenToId.size}")
    vocabulary.tokenToId.toSeq.sortBy(_._2).take(20).foreach {
      case (token, id) => println(s"$id -> $token")
    }
    
    val bowDocuments = BagOfWords.build(tokenizedDocuments, vocabulary)
    val tfidf = Tfidf.build(bowDocuments)
    tfidf.take(5).foreach(println)

    println("\n=== Computing 48-class centroids ===")
    val centroids = Replica_tfidf.obtenerCentroidesTodasClases(documents)
    println(s"Computed ${centroids.size} centroids")
    centroids.foreach { case (key, vec) =>
      println(f"  $key%-30s dim=${vec.size} nnz=${vec.numNonzeros} norm=${math.sqrt(vec.toArray.map(v => v*v).sum)}%.4f")
    }

    val centroidsBC = sc.broadcast(centroids)

    println("\n=== Bertfree Embedding ===")
    */

    
    /*

     * con LDA
     */
    val ldaModel =
      LDAModel.build(
        bowDocuments,
        vocabularySize = vocabulary.tokenToId.size,
        numTopics = 10,
        maxIterations = 20
      )
    val topics =
      LDAModel.extractTopics(ldaModel, vocabulary, wordsPerTopic = 10)
    topics.foreach { topic =>
      println(s"\nTopic ${topic.id}")
      topic.words.foreach { case (word, weight) =>
        println(f" $word%-20s $weight%.4f")
      }

    } /**/
    /*
     *Con BERTfree
     * */


     println("mi parte")
    val domainStopWords = Set(
  "hotel", "servicio", "comida", "habitación", "habitaciones", 
  "restaurante", "personal", "mala", "experiencia", "personas", "clientes",
  "agua", "noche", "minutos",
  "playa", "recepción", "recepcion", "atención", "atencion", 
  "precio", "gente", "calidad",
  "llegamos", "llegar", "pedimos", "cenar", 
  "decidimos", "podía", "podia",
)


// Invocación limpia
TopicosPipeline.fitLdaByPolarity(
  documents = documents,
  targetPolarity = 1,
  customStopWords = Some(domainStopWords),
  numTopics = 10,
  maxIterations = 100,
  minDocFreq = 2
)

TopicosPipeline.fitBertfreeByPolarity(
  documents = documents,
  targetPolarity = 1,
  dimensions = 100,
  numClusters = 10,
  minDocFreq = 2,
  wordsPerTopic = 10
)

    println("Adrian agregado hoy")

    println("\n==== Cálculo de TF-IDF Sublineal (TF = 1 + log(TF)) ====")

    // 1. Preparar el RDD (id, tokens)
    val tokenizedPairRDD = tokenizedDocuments.map(doc => (doc.id, doc.tokens))

    // 2. Calcular las frecuencias e IDF sublineales
    val sublinearTfIdfRDD = _root_.vocabulary.SublinearTfIdf.computeTfIdfRDD(tokenizedPairRDD)

    // 3. Inspeccionar en consola los primeros 3 documentos para verificar visualmente
    println("\nMuestra de vectores TF-IDF Sublineales (primeros 3 documentos):")
    sublinearTfIdfRDD.take(3).foreach { case (docId, weights) =>
      val topTerms = weights.toSeq.sortBy(-_._2).take(5).map { case (term, score) => f"$term: $score%.4f" }.mkString(", ")
      println(s"Doc $docId -> [$topTerms]")
    }

    // 4. Guardar en disco el CSV resultante
    val outputPath = "info_data/tfidf/sublinear_tfidf_features.csv"
    _root_.vocabulary.SublinearTfIdf.saveToCsv(sublinearTfIdfRDD, outputPath)
    
    println(s"\n¡Características TF-IDF Sublineales guardadas con éxito en: $outputPath!")
    */
    

    
    //NER + Coocurrencias
    new java.io.File("info_data/ner").mkdirs()

    val entitiesRDD =
      NERPipeline.runRDD(
        spark,
        documents,
        "info_data/ner"
      )

    println("\nPrimeras entidades encontradas:")
    entitiesRDD.take(20).foreach(println)

    println("\nNER Cooccurrence Analysis")

    val edgesRDD = NERCoOccurrence.buildCoOccurrences( entitiesRDD )

    NERCoOccurrence.printTopEdges(edgesRDD, topN = 20)

    NERCoOccurrence.saveEdges(edgesRDD, "info_data/ner/cooccurrences.csv")

    NERCoOccurrence.saveNodes(entitiesRDD, "info_data/ner/nodes.csv")

    println("\nArchivos generados:")
    println("info_data/ner/entities/")
    println("info_data/ner/entity_summary/")
    println("info_data/ner/nodes.csv")
    println("info_data/ner/cooccurrences.csv")
    

    /*tfidf.take(5).foreach(println)*/

    /*
    // Con BertfreeEmbedding
    val clusters = BertfreeEmbedding.build(


      tfidf,
      vocabulary.tokenToId.size,
      dimensions = 100,
      numClusters = 10
    )
    val topics = BertfreeEmbedding.extractTopics(
      clusters,
      bowDocuments,
      vocabulary,
      wordsPerTopic = 10
    )
    topics.foreach { topic =>
      println(s"\nTopic ${topic.id}")
      topic.words.foreach { case (word, score) =>
        println(f" $word%-20s $score%.4f")
      }
    }

    spark.stop()
  }
}
    */
    
    reviewsWithIdDf.unpersist()
    documents.unpersist()
    tokenizedDocuments.unpersist()

    spark.stop()
  }
}
