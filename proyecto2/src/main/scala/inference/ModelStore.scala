package inference
import java.io._

case class MetaConfig(
    target: String,
    method: String,
    useWeights: Boolean,
    weights: Array[Double],
    numClasses: Int
) extends Serializable

case class MajorityConfig(
    majorityPolarity: Int,
    majorityType: String
) extends Serializable

object ModelStore {

  var baseDir: String = "models"

  def save(obj: AnyRef, relativePath: String): Unit = {
    val f = new File(baseDir, relativePath)
    val parent = f.getParentFile
    if (parent != null && !parent.exists()) {
      parent.mkdirs()
    }
    val fos = new FileOutputStream(f)
    val oos = new ObjectOutputStream(new BufferedOutputStream(fos, 65536))
    try {
      oos.writeObject(obj)
      println(s"  [Persistencia] Guardado: ${f.getPath} (${f.length()} bytes)")
    } finally {
      oos.close()
      fos.close()
    }
  }

  def load[T](relativePath: String): T = {
    val f = new File(baseDir, relativePath)
    require(f.exists(), s"No se encontró el artefacto requerido en: ${f.getPath}")
    val fis = new FileInputStream(f)
    val ois = new ObjectInputStream(new BufferedInputStream(fis, 65536))
    try {
      ois.readObject().asInstanceOf[T]
    } finally {
      ois.close()
      fis.close()
    }
  }

  def exists(relativePath: String): Boolean = {
    new File(baseDir, relativePath).exists()
  }
}
