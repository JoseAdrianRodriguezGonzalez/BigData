package preprocessing
import DataDocuments.Document
import DataDocuments.TokenizedDocument

class TextPipeline(
    normalizer: TextNormalizer,
    tokenizer: Tokenizer,
    stopwordFilter: StopwordFilter,
    tokenizerFilter: TokenizerFilter
) extends Serializable {
  def process(document: Document): TokenizedDocument = {
    val normalized = normalizer.normalize(document.text)
    val tokens = tokenizer.tokenize(normalized)
    val withoutStopwords = stopwordFilter.remove(tokens)
    val filteredTokens = tokenizerFilter.filter(withoutStopwords)
    TokenizedDocument(
      id = document.id,
      tokens = filteredTokens
    )
  }
}
