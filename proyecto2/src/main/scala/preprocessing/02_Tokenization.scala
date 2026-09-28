package preprocessing 
trait Tokenizer extends Serializable{
  def tokenize(text:String): Seq[String]
}
