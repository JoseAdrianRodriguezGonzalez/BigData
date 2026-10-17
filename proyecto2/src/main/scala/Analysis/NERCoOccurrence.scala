package analysis

import DataDocuments.NamedEntity

case class Edge(
    source: String,
    target: String,
    weight: Int
)

object NERCoOccurrence {

  /**
   * Construye coocurrencias entre entidades
   * detectadas por NER.
   */
  def buildCoOccurrences(
      entities: Seq[NamedEntity]
  ): Seq[Edge] = {

    val counts =
      scala.collection.mutable.Map[
        (String, String),
        Int
      ]()

    val groupedByDoc =
      entities.groupBy(_.documentId)

    groupedByDoc.foreach {
      case (_, docEntities) =>

        val uniqueEntities =
          docEntities
            .map(_.entityText.toLowerCase.trim)
            .distinct

        for {
          i <- uniqueEntities.indices
          j <- i + 1 until uniqueEntities.size
        } {

          val a = uniqueEntities(i)
          val b = uniqueEntities(j)

          val pair =
            if (a < b)
              (a, b)
            else
              (b, a)

          counts.update(
            pair,
            counts.getOrElse(pair, 0) + 1
          )
        }
    }

    counts.toSeq
      .map {
        case ((source, target), weight) =>
          Edge(
            source,
            target,
            weight
          )
      }
      .sortBy(-_.weight)
  }

  /**
   * Guarda aristas.
   */
  def saveEdges(
      edges: Seq[Edge],
      path: String
  ): Unit = {

    val writer =
      new java.io.PrintWriter(
        new java.io.File(path),
        "UTF-8"
      )

    writer.println("source,target,weight")

    edges.foreach { edge =>
      writer.println(
        s"${edge.source},${edge.target},${edge.weight}"
      )
    }

    writer.close()
  }

  /**
   * Guarda nodos.
   */
  def saveNodes(
      entities: Seq[NamedEntity],
      path: String
  ): Unit = {

    val nodes =
      entities
        .groupBy(_.entityText.toLowerCase)
        .map {
          case (entity, occurrences) =>
            (
              entity,
              occurrences.size,
              occurrences.head.entityType
            )
        }
        .toSeq
        .sortBy(-_._2)

    val writer =
      new java.io.PrintWriter(
        new java.io.File(path),
        "UTF-8"
      )

    writer.println(
      "node,count,type"
    )

    nodes.foreach {
      case (node, count, entityType) =>
        writer.println(
          s"$node,$count,$entityType"
        )
    }

    writer.close()
  }

  def printTopEdges(
      edges: Seq[Edge],
      topN: Int = 20
  ): Unit = {

    println(
      s"\nTop $topN coocurrencias:"
    )

    edges
      .take(topN)
      .foreach { edge =>

        println(
          f"${edge.source}%-25s -> ${edge.target}%-25s (${edge.weight})"
        )
      }
  }
}