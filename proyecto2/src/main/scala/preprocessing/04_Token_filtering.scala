package preprocessing
trait TokenizerFilter extends Serializable {
  def filter(tokens: Seq[String]): Seq[String]
}
class BasicTokenizerFilter(minLenght: Int = 2) extends TokenizerFilter {
  override def filter(tokens: Seq[String]): Seq[String] = {
    tokens.filter(_.length >= minLenght)
  }
}
