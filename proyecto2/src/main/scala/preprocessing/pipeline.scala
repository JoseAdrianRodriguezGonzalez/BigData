package preprocessing
import DataDocuments.Document


class TextPipeline(normalizer:TextNormalizer)extends Serializable{
  def process(document:Document): Document = {
    document.copy(normalizer.normalize(document.text))
  }
}
