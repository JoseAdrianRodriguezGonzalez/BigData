package preprocessing
trait Tokenizer extends Serializable {
  def tokenize(text: String): Seq[String]
}
class BasicTokenizer extends Tokenizer {
  override def tokenize(text: String): Seq[String] = {
    text
      .split("\\s+")
      .map(_.replaceAll("[^\\p{L}\\p{N}]", ""))
      .filter(_.nonEmpty)
      .toSeq
  }
}
