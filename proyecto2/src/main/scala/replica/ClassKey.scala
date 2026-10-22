package replica

sealed trait ClassKey extends Serializable {
  def namespace: String
  def value: String
  override def toString: String = s"$namespace:$value"
}

case class PolarityKey(polarityValue: Int) extends ClassKey {
  val namespace = "polarity"
  override def value: String = polarityValue.toString
}

case class TypeKey(typeValue: String) extends ClassKey {
  val namespace = "type"
  override def value: String = typeValue
}

case class TownKey(townValue: String) extends ClassKey {
  val namespace = "town"
  override def value: String = townValue
}

object ClassKey {
  def PolarityKey(value: Int): PolarityKey = new PolarityKey(value)
  def TypeKey(value: String): TypeKey = new TypeKey(value)
  def TownKey(value: String): TownKey = new TownKey(value)

  def fromString(s: String): ClassKey = {
    val parts = s.split(":", 2)
    if (parts.length != 2) throw new IllegalArgumentException(s"Invalid ClassKey format: $s")
    parts(0) match {
      case "polarity" => new PolarityKey(parts(1).toInt)
      case "type"     => new TypeKey(parts(1))
      case "town"     => new TownKey(parts(1))
      case _          => throw new IllegalArgumentException(s"Unknown namespace: ${parts(0)}")
    }
  }
  
  def allKeys(
    polarities: Seq[Int],
    types: Seq[String],
    towns: Seq[String]
  ): Seq[ClassKey] = {
    polarities.sorted.map(new PolarityKey(_)) ++ types.sorted.map(new TypeKey(_)) ++ towns.sorted.map(new TownKey(_))
  }

  def polarityAndTypeKeys(
    polarities: Seq[Int],
    types: Seq[String]
  ): Seq[ClassKey] = {
    polarities.sorted.map(new PolarityKey(_)) ++ types.sorted.map(new TypeKey(_))
  }

  def extractKeys(documents: org.apache.spark.rdd.RDD[DataDocuments.Document]): (Seq[Int], Seq[String], Seq[String]) = {
    val polarities = documents.map(_.polarity.toInt).distinct().collect().sorted
    val types = documents.map(_.documentType).distinct().collect().sorted
    val towns = documents.map(_.town).distinct().collect().sorted
    (polarities, types, towns)
  }
  
  def matches(doc: DataDocuments.Document, key: ClassKey): Boolean = key match {
    case PolarityKey(v) => doc.polarity.toInt == v
    case TypeKey(v)     => doc.documentType == v
    case TownKey(v)     => doc.town == v
  }
}