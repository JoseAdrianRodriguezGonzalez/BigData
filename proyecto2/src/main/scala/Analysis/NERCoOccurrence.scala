package analysis

import DataDocuments.NamedEntity
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.SparkSession

case class Edge(
    source: String,
    target: String,
    weight: Int
)

object NERCoOccurrence {

  /**
   * Construye coocurrencias entre entidades detectadas
   * por el NER utilizando RDDs distribuidos.
   */
  def buildCoOccurrences(
      entities: RDD[NamedEntity]
  ): RDD[Edge] = {

    val groupedByDoc =
      entities.groupBy(_.documentId)

    val pairs: RDD[((String, String), Int)] =
      groupedByDoc.flatMap {
        case (_, docEntities) =>

          val uniqueEntities =
            docEntities
              .map(_.entityText.trim.toLowerCase)
              .toSet
              .toSeq

          val buffer =
            scala.collection.mutable.ArrayBuffer[((String, String), Int)]()

          for {
            i <- uniqueEntities.indices
            j <- (i + 1) until uniqueEntities.size
          } {

            val a = uniqueEntities(i)
            val b = uniqueEntities(j)

            val pair =
              if (a < b)
                ((a, b), 1)
              else
                ((b, a), 1)

            buffer += pair
          }

          buffer
      }

    pairs
      .reduceByKey(_ + _)
      .map {
        case ((source, target), count) =>
          Edge(
            source,
            target,
            count
          )
      }
  }

  /**
   * Guarda las aristas del grafo.
   */
  def saveEdges(
      edges: RDD[Edge],
      outputPath: String
  ): Unit = {

    val spark =
      SparkSession.builder().getOrCreate()

    import spark.implicits._

    edges
      .toDF()
      .write
      .mode("overwrite")
      .option("header", "true")
      .csv(outputPath)
  }

  /**
   * Guarda los nodos del grafo.
   */
  def saveNodes(
      entities: RDD[NamedEntity],
      outputPath: String
  ): Unit = {

    val spark =
      SparkSession.builder().getOrCreate()

    import spark.implicits._

    val nodesRDD =
      entities
        .map { entity =>
          (
            entity.entityText.trim.toLowerCase,
            entity.entityType
          )
        }
        .map(x => (x, 1))
        .reduceByKey(_ + _)
        .map {
          case ((node, entityType), count) =>
            (node, entityType, count)
        }

    nodesRDD
      .toDF(
        "node",
        "type",
        "count"
      )
      .write
      .mode("overwrite")
      .option("header", "true")
      .csv(outputPath)
  }

  /**
   * Imprime las coocurrencias más frecuentes.
   */
  def printTopEdges(
      edges: RDD[Edge],
      topN: Int = 20
  ): Unit = {

    println(
      s"\nTop $topN coocurrencias:"
    )

    implicit val edgeOrdering: Ordering[Edge] =
      Ordering.by((e: Edge) => -e.weight)

    edges
      .takeOrdered(topN)
      .foreach { edge =>

        println(
          f"${edge.source}%-30s -> ${edge.target}%-30s (${edge.weight})"
        )
      }
  }
}
