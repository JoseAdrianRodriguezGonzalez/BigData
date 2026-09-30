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
