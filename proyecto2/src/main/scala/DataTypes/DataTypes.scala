// EN esta seccion, se colocan los tipos de datos 
// ESte primero, es el documento como tal, es decir, un comentario
case class Document(
  id:String,
  text: String
  )
//Este es el documento tokenizado
case class TokenizedDocument(
  id:String,
  tokens:Seq[String]
  )
//aqui son los topicois
case class Topic(
  id:Int,
  words: Seq[(String,Double)]
)
case class DocumentTopic(
  DocumentId: String,
  topicId: Int,
  ProbabilityId: Double
  )
