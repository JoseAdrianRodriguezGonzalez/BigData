// EN esta seccion, se colocan los tipos de datos
// ESte primero, es el documento como tal, es decir, un comentario
package DataDocuments
case class Document(
    id: Long,
    title: String,
    text: String,
    polarity: Double,
    town: String,
    region: String,
    documentType: String
)
//Este es el documento tokenizado
case class TokenizedDocument(
    id: Long,
    tokens: Seq[String]
)
//aqui son los topicois
case class VocabularyData(
    tokenToId: Map[String, Int],
    idToToken: Map[Int, String]
)
case class BowDocument(
    id: Long,
    counts: Map[Int, Int]
)

case class TfidfDocument(
    id: Long,
    weights: Map[Int, Double]
)

case class Topic(
    id: Int,
    words: Seq[(String, Double)]
)
case class DocumentTopic(
    DocumentId: String,
    topicId: Int,
    ProbabilityId: Double
)
case class CoOccurrence(
    word1: Int,
    word2: Int,
    count: Long
)
case class ReducedDocument(
    id: Long,
    features: org.apache.spark.mllib.linalg.Vector
)
case class DocumentCluster(
    documentId: Long,
    clusterId: Int
)

//Lexical & Statistical Features
case class LexicalFeatures(
    totalTokens: Long,
    uniqueTokens: Long,
    avgWordLength: Double,
    maxWordLength: Int,
    longWordCount: Long,
    stopwordCount: Long,
    stopwordRatio: Double,
    ttr: Double
)

case class LexicalDocumentFeatures(
    id: Long,
    totalTokens: Long,
    uniqueTokens: Long,
    avgWordLength: Double,
    maxWordLength: Int,
    longWordCount: Long,
    stopwordCount: Long,
    stopwordRatio: Double,
    ttr: Double,
    polarity: Double,
    documentType: String
)

//Lightweight Syntactic Features
case class SyntacticFeatures(
    pronounRatio: Double,
    verbRatio: Double,
    adjectiveRatio: Double,
    adverbRatio: Double,
    nounRatio: Double
)

case class SyntacticDocumentFeatures(
    id: Long,
    pronounRatio: Double,
    verbRatio: Double,
    adjectiveRatio: Double,
    adverbRatio: Double,
    nounRatio: Double,
    polarity: Double,
    documentType: String
)

//Review Structure Features
case class StructuralFeatures(
    charLength: Long,
    uppercaseRatio: Double,
    punctuationRatio: Double,
    exclamationRatio: Double,
    questionRatio: Double,
    emphasisScore: Double
)

case class StructuralDocumentFeatures(
    id: Long,
    charLength: Long,
    uppercaseRatio: Double,
    punctuationRatio: Double,
    exclamationRatio: Double,
    questionRatio: Double,
    emphasisScore: Double,
    polarity: Double,
    documentType: String
)

case class NamedEntity(
    documentId: Long,
    entityText: String,
    entityType: String
)

case class NGramExperimentSummary(
    configurationName: String,
    orders: String,
    reviewsProcessed: Long,
    totalOccurrences: Long,
    distinctTerms: Long,
    elapsedTimeMs: Long,
    elapsedTimeSec: Double
)

// Representación tipada de n-gramas por orden extraídos de un documento
case class DocumentNGrams(
    id: Long,
    polarity: Double,
    documentType: String,
    unigrams: Seq[String],
    bigrams: Seq[String],
    trigrams: Seq[String]
)

// Representación tipada de características de n-gramas por documento para exportación y análisis
case class NGramDocumentFeatures(
    id: Long,
    polarity: Double,
    documentType: String,
    unigramCount: Int,
    bigramCount: Int,
    trigramCount: Int,
    unigramsPreview: String,
    bigramsPreview: String,
    trigramsPreview: String
)
