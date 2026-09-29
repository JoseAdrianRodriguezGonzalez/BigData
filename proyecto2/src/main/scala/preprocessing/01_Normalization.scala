package preprocessing
trait TextNormalizer extends Serializable {
  def normalize(text: String): String
}
class BasicTextNormalizer extends TextNormalizer{
  override def normalize(text:String): String = {
    text.toLowerCase.trim.replaceAll("\\s+"," ")
  }
}
