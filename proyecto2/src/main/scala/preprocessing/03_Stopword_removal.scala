package preprocessing

trait StopwordFilter extends Serializable {def remove(tokens: Seq[String]): Seq[String]}
import scala.io.Source

class SpanishStopwordFilter(resourcePath: String = "/stopwords/spanish.txt")
    extends StopwordFilter {
  private val stopwords: Set[String] = {
    // lee el archivo aqui, quita los / para acceder y en el try, obtenemos las lineas y cada string, le quitamos
    // \n y los minimazmos, junto a eliminar espacios blancos y convertirlo a conjunto, finalmente cerramos el archivo
    val source = Source.fromResource(resourcePath.stripPrefix("/"))
    try {
      source.getLines().map(_.trim.toLowerCase).filter(_.nonEmpty).toSet
    } finally {
      source.close()
    }
  }

// Añadimos este método público para poder consultarlo
  def contains(token: String): Boolean = stopwords.contains(token.toLowerCase)

  override def remove(tokens: Seq[String]): Seq[String] = {
    tokens.filterNot(stopwords.contains)
  }
}
