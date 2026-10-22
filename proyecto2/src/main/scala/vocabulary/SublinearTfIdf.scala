package vocabulary

import org.apache.spark.rdd.RDD
import org.apache.spark.sql.SparkSession
import scala.math._

object SublinearTfIdf {

  /**
   * Calcula el Term Frequency (TF) sublineal (TF = 1 + log(TF_bruto))
   * a partir de un RDD de documentos tokenizados.
   */
  def computeSublinearTf(tokenizedRdd: RDD[(Long, Seq[String])]): RDD[(Long, Map[String, Double])] = {
    tokenizedRdd.map { case (docId, tokens) =>
      // Conteo de frecuencias brutas compatible con Scala 2.12
      val rawCounts = tokens.groupBy(identity).map { case (term, group) =>
        (term, group.size.toDouble)
      }
      
      // Aplicar transformación sublineal: TF = 1 + log(TF_bruto)
      val sublinearTfMap = rawCounts.map { case (term, count) =>
        val tfVal = if (count > 0.0) 1.0 + log(count) else 0.0
        (term, tfVal)
      }
      (docId, sublinearTfMap)
    }
  }

  /**
   * Calcula el Inverse Document Frequency (IDF) global para cada término del corpus.
   */
  def computeIdf(sublinearTfRdd: RDD[(Long, Map[String, Double])]): Map[String, Double] = {
    val totalDocs = sublinearTfRdd.count().toDouble
    
    val docCounts = sublinearTfRdd
      .flatMap(_._2.keys)
      .map(term => (term, 1L))
      .reduceByKey(_ + _)
      .collect()
      .toMap

    docCounts.map { case (term, df) =>
      val idf = log(totalDocs / df.toDouble)
      (term, idf)
    }
  }

  /**
   * Ejecuta el pipeline completo de TF-IDF Sublineal con RDDs.
   */
  def computeTfIdfRDD(tokenizedRdd: RDD[(Long, Seq[String])]): RDD[(Long, Map[String, Double])] = {
    val tfRdd = computeSublinearTf(tokenizedRdd).cache()
    val idfMap = computeIdf(tfRdd)
    val broadcastIdf = tfRdd.sparkContext.broadcast(idfMap)

    val tfidfRdd = tfRdd.map { case (docId, subTfMap) =>
      val idf = broadcastIdf.value
      val tfidfMap = subTfMap.map { case (term, tfVal) =>
        val termIdf = idf.getOrElse(term, 0.0)
        (term, tfVal * termIdf)
      }
      (docId, tfidfMap)
    }

    tfRdd.unpersist()
    tfidfRdd
  }

  /**
   * Guarda los resultados de TF-IDF Sublineal en un archivo CSV limpio.
   */
  def saveToCsv(
      tfidfRdd: RDD[(Long, Map[String, Double])],
      outputPath: String
  ): Unit = {
    val file = new java.io.File(outputPath)
    val parent = file.getParentFile
    if (parent != null && !parent.exists()) parent.mkdirs()

    val localData = tfidfRdd.collect()
    val writer = new java.io.PrintWriter(file, "UTF-8")

    try {
      writer.println("doc_id,term,tfidf_weight")
      for {
        (docId, termMap) <- localData
        (term, weight) <- termMap
      } {
        val escapedTerm = if (term.contains(",") || term.contains("\"")) s""""${term.replace("\"", "\"\"")}"""" else term
        writer.println(s"$docId,$escapedTerm,$weight")
      }
    } finally {
      writer.close()
    }
  }
}