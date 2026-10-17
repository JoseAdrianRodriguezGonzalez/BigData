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

    spark.sparkContext.setLogLevel("WARN")

    // Lee el CSV aplicando la codificación correcta para evitar problemas con acentos (como Cancún)
    val datasetPath = features.FeatureEngineeringRunner.resolveDatasetPath()

    val reviewsRaw = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .option("multiLine", "true")
      .option("escape", "\"")
      .option("encoding", "UTF-8")
      .csv(datasetPath)
      .limit(500)

    reviewsRaw.printSchema()

    // Asignación de ID determinista vía RDD y conversión a DataFrame
    val (rddRawWithId, schemaWithId) = features.FeatureEngineeringRunner.ensureDeterministicIdRDD(reviewsRaw.rdd, reviewsRaw.schema, spark)
    val reviewsWithIdDf = spark.createDataFrame(rddRawWithId, schemaWithId).cache()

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

    // Conversión a RDD de Documentos válido utilizando índices de columna seguros por RDD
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
    println("¡Archivo guardado con éxito en info_data/sentiment/sentiment_features_original.csv!")

    // Preprocesamiento de Documentos vía RDD
    println("\n==== Preprocesamiento de Documentos (Normalización, Tokenización, Stopwords) ====")
    val normalizer = new BasicTextNormalizer()
    val tokenizer = new BasicTokenizer()
    val stopwords = new SpanishStopwordFilter()
    val filterTokens = new BasicTokenizerFilter()
    
    val pipeline = new TextPipeline(normalizer, tokenizer, stopwords, filterTokens)
    val tokenizedDocuments = documents.map(pipeline.process).cache()

    // Características de sentimiento y negación (Dataset Limpio) vía RDD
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

    // Vocabulario, BoW y TF-IDF
    val vocabulary = Vocabulary.build(tokenizedDocuments, 2)
    println(s"\nVocabulary size ${vocabulary.tokenToId.size}")
    vocabulary.tokenToId.toSeq.sortBy(_._2).take(20).foreach {
      case (token, id) => println(s"$id -> $token")
    }
    val bowDocuments = BagOfWords.build(tokenizedDocuments, vocabulary)
    val tfidf = Tfidf.build(bowDocuments)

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

    // NER + Coocurrencias usando Spark NLP mediante la interfaz RDD
    new java.io.File("info_data/ner").mkdirs()

    val entities: Seq[NamedEntity] =
      NERPipeline.runRDD(
        spark,
        documents,
        "info_data/ner"
      )

    println(s"\nEntidades detectadas: ${entities.size}")

    println("\nPrimeras entidades encontradas:")
    entities.take(20).foreach(println)

    println("\n==== NER Cooccurrence Analysis ====")

    val edges = NERCoOccurrence.buildCoOccurrences(entities)

    NERCoOccurrence.printTopEdges(edges, topN = 20)

    NERCoOccurrence.saveEdges(edges, "info_data/ner/cooccurrences.csv")

    NERCoOccurrence.saveNodes(entities, "info_data/ner/nodes.csv")

    println("\nArchivos generados:")
    println("info_data/ner/entities/")
    println("info_data/ner/entity_summary/")
    println("info_data/ner/nodes.csv")
    println("info_data/ner/cooccurrences.csv")

    tfidf.take(5).foreach(println)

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
    
    reviewsWithIdDf.unpersist()
    documents.unpersist()
    tokenizedDocuments.unpersist()

    spark.stop()
  }
}
