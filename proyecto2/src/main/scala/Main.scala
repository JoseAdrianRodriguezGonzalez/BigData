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
import analysis.{PopularDestinations, SentimentAnalyzer}

object Main {
  def main(args: Array[String]): Unit = {
    // configruaicon inicial de spark
    val spark = SparkSession
      .builder()
      .appName("TopicModelling")
      .master("local[*]")
      .getOrCreate()
    // lee el csv

    val datasetPath = features.FeatureEngineeringRunner.resolveDatasetPath()

    val reviews = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .option("multiLine", "true")
      .option("escape", "\"")
      .csv(datasetPath)
    reviews.printSchema()

    //Lexical & Statistical Features
    println("\nExtracción de Características Léxicas y Estadísticas")
    val lexicalExtractor = new features.LexicalFeatureExtractor()
    val dfLexical = lexicalExtractor.extractDataFrame(reviews, textCol = "Review")

    println("\nMuestra de características léxicas extraídas (5 registros):")
    dfLexical
      .select("Polarity", "Type", "total_tokens", "unique_tokens", "avg_word_length", "max_word_length", "long_word_count", "stopword_count", "stopword_ratio", "ttr", "lexical_features")
      .show(5, truncate = false)

    //Lightweight Syntactic Features
    println("\nExtracción de Características Sintácticas Ligeras")
    val syntacticExtractor = new features.SyntacticFeatureExtractor()
    val dfSyntactic = syntacticExtractor.extractDataFrame(dfLexical, textCol = "Review")

    println("\nMuestra de características sintácticas extraídas (5 registros):")
    dfSyntactic
      .select("Polarity", "Type", "pronoun_ratio", "verb_ratio", "adjective_ratio", "adverb_ratio", "noun_ratio", "syntactic_features")
      .show(5, truncate = false)

  // Destinos populares
    println("\n==== Analisis de Destinos Populares ====")
    PopularDestinations.ejecutar(reviews)

  //lo convertimos a un RDD valido
    val documents = reviews.rdd.zipWithIndex().map { case (row, index) =>
      Document(
        id = index,
        title = row.getAs[String]("Title"),
        text = row.getAs[String]("Review"),
        polarity = row.getAs[Double]("Polarity"),
        town = row.getAs[String]("Town"),
        region = row.getAs[String]("Region"),
        documentType = row.getAs[String]("Type")
      )
    }

// Características de sentimiento y negación
    println("\n==== Extrayendo Características de Sentimiento y Negación (dataset original) ====")

    val sentimentFeaturesRDD = documents.map { doc =>
      // Instanciamos el analizador DENTRO del map para que sea local a cada tarea
      val sentimentAnalyzer = new SentimentAnalyzer(maxNegationWindow = 3)
      
      val tokens = doc.text.split("\\s+").toSeq
      val features = sentimentAnalyzer.extractFeatures(tokens)
      (doc.id, features)
    }
  
    // Vista previa en consola de los primeros 5 resultados
    sentimentFeaturesRDD.take(5).foreach { case (id, feats) =>
      println(s"Doc $id -> LSS: ${feats.lexicalSentimentScore} | Negaciones: ${feats.negationCount} | Intensificadores: ${feats.intensifierCount}")
    }

    println("Guardando las características...")
    val localFeatures = sentimentFeaturesRDD.collect() 
    val writer = new java.io.PrintWriter(new java.io.File("info_data/sentiment/sentiment_features_original.csv"), "UTF-8")
    
    // 1. Cabecera con todas las columnas exactas
    writer.println("id,positiveDensity,negativeDensity,positiveCount,negativeCount,lexicalSentimentScore,sentimentIntensity,intensifierCount,intensifierDensity,negationCount,negatedPositiveCount,negatedNegativeCount,negatedSentimentScore,averageNegationScope,transitionRate,adversarialConnectorCount")
    
    // 2. Escritura de cada fila mapeando todas las propiedades del objeto de características (f)
    for ((id, f) <- localFeatures) {
      writer.println(s"$id,${f.positiveDensity},${f.negativeDensity},${f.positiveCount},${f.negativeCount},${f.lexicalSentimentScore},${f.sentimentIntensity},${f.intensifierCount},${f.intensifierDensity},${f.negationCount},${f.negatedPositiveCount},${f.negatedNegativeCount},${f.negatedSentimentScore},${f.averageNegationScope},${f.transitionRate},${f.adversarialConnectorCount}")
    }
    writer.close()
    println("¡Archivo guardado con éxito en info_data/sentiment/sentiment_features_original.csv!")

//    documents.take(10).foreach(println)
    // Aplica una peque;a normalizacion
    // Tokenizacion
    // eliminacion de stopwords
    // y filtrado de tokens posterior
    // y sejecutan dentro del pipeline el conjunto T transformaciones
    println("\n==== Preprocesamiento de Documentos (Normalización, Tokenización, Stopwords) ====")
    val normalizer = new BasicTextNormalizer()
    val tokenizer = new BasicTokenizer()
    val stopwords = new SpanishStopwordFilter()
    val filterTokens = new BasicTokenizerFilter()
    // se define el objeto y se mapea en cada documento el functor
    val pipeline =
      new TextPipeline(normalizer, tokenizer, stopwords, filterTokens)
    val tokenizedDocuments = documents.map(pipeline.process)
    //    tokenizedDocuments.take(10).foreach(println)

// Características de sentimiento y negación (Dataset Limpio)
    println("\n==== Extrayendo Características de Sentimiento y Negación (Dataset Limpio) ====")

    val sentimentFeaturesCleanedRDD = tokenizedDocuments.map { doc =>
      val sentimentAnalyzer = new SentimentAnalyzer(maxNegationWindow = 3)
      // Si tu TokenizedDocument guarda los tokens en un campo como .tokens o .words, úsalo directo:
      val features = sentimentAnalyzer.extractFeatures(doc.tokens) 
      (doc.id, features)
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



    // Construimos el vocabulario
    val vocabulary = Vocabulary.build(tokenizedDocuments, 2)
    println(s"\nVocabulary size ${vocabulary.tokenToId.size}")
    vocabulary.tokenToId.toSeq.sortBy(_._2).take(20).foreach {
      case (token, id) => println(s"$id ->$token")
    }
    val bowDocuments = BagOfWords.build(tokenizedDocuments, vocabulary)
    val tfidf = Tfidf.build(bowDocuments)
    tfidf.take(5).foreach(println)
    /*
     * con LDA
     *
    val ldaModel =
      LDAModel.build(bowDocuments,vocabularySize = vocabulary.tokenToId.size,numTopics = 10, maxIterations = 20)
    val topics = LDAModel.extractTopics(ldaModel,vocabulary,wordsPerTopic=10)
    topics.foreach { topic =>
      println(s"\nTopic ${topic.id}")
      topic.words.foreach{
        case (word,weight)=>
          println(f" $word%-20s $weight%.4f")
      }
      
    } */
    /*
     *Con BERTfree
     * */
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
