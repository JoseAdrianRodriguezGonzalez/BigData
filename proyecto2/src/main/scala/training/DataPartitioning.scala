package training
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.{Row, SparkSession}
import org.apache.spark.sql.types.StructType
import DataDocuments.Document
import features.FeatureEngineeringRunner

object DataPartitioning {
  val ValidDocumentTypes: Set[String] = Set("Hotel", "Restaurant", "Attractive")
  def parseAndFilterUniverse(
      rddWithId: RDD[Row],
      schemaWithId: StructType
  ): (RDD[Document], Long, Long, Long) = {
    val idIdx = schemaWithId.fieldIndex("id")
    val titleIdx = schemaWithId.fieldIndex("Title")
    val reviewIdx = schemaWithId.fieldIndex("Review")
    val polIdx = schemaWithId.fieldIndex("Polarity")
    val townIdx = schemaWithId.fieldIndex("Town")
    val regIdx = schemaWithId.fieldIndex("Region")
    val typeIdx = schemaWithId.fieldIndex("Type")

    val parsedRDD: RDD[Document] = rddWithId.map { row =>
      val id = row.getLong(idIdx)
      val title = if (row.isNullAt(titleIdx)) "" else row.getString(titleIdx)
      val review = if (row.isNullAt(reviewIdx)) "" else row.getString(reviewIdx)
      val polarity = if (row.isNullAt(polIdx)) Double.NaN else {
        row.get(polIdx) match {
          case d: java.lang.Double => d.doubleValue()
          case f: java.lang.Float => f.doubleValue()
          case i: java.lang.Integer => i.toDouble
          case l: java.lang.Long => l.toDouble
          case s: java.lang.Short => s.toDouble
          case b: java.lang.Byte => b.toDouble
          case str: String => scala.util.Try(str.toDouble).getOrElse(Double.NaN)
          case _ => Double.NaN
        }
      }
      val town = if (row.isNullAt(townIdx)) "" else row.getString(townIdx)
      val region = if (row.isNullAt(regIdx)) "" else row.getString(regIdx)
      val docType = if (row.isNullAt(typeIdx)) "" else row.getString(typeIdx)

      Document(id, title, review, polarity, town, region, docType)
    }

    val totalRecords = parsedRDD.count()

    val validDocsRDD = parsedRDD.filter { doc =>
      !doc.polarity.isNaN &&
      !doc.polarity.isInfinity &&
      doc.polarity >= 1.0 &&
      doc.polarity <= 5.0 &&
      ValidDocumentTypes.contains(doc.documentType) &&
      doc.text != null &&
      doc.text.trim.nonEmpty
    }.cache()

    val validCount = validDocsRDD.count()
    val discardedCount = totalRecords - validCount

    (validDocsRDD, totalRecords, validCount, discardedCount)
  }

  def stratifiedSplit702010(
      validDocsRDD: RDD[Document],
      seed: Long = 42L
  ): (RDD[Document], RDD[Document], RDD[Document]) = {
    // Clave de estrato: (Type, Polarity entero)
    val byStratum = validDocsRDD.keyBy(d => (d.documentType, d.polarity.toInt))
    val strataKeys = byStratum.keys.distinct().collect()

    //Train: 70% de cada estrato
    val trainFractions = strataKeys.map(_ -> 0.70).toMap
    val trainRDD = byStratum.sampleByKey(withReplacement = false, fractions = trainFractions, seed = seed)
      .values
      .cache()

    //Complemento de train por ID único (nonTrain = 30%)
    val allById = validDocsRDD.keyBy(_.id)
    val trainById = trainRDD.keyBy(_.id)
    val nonTrainById = allById.subtractByKey(trainById).cache()

    //Val: 20% del total (2/3 de nonTrain)
    val nonTrainByStratum = nonTrainById.values.keyBy(d => (d.documentType, d.polarity.toInt))
    val nonTrainKeys = nonTrainByStratum.keys.distinct().collect()
    val valFractions = nonTrainKeys.map(_ -> (2.0 / 3.0)).toMap
    val valRDD = nonTrainByStratum.sampleByKey(withReplacement = false, fractions = valFractions, seed = seed)
      .values
      .cache()

    //Test: 10% del total (complemento de val en nonTrain por ID único)
    val valById = valRDD.keyBy(_.id)
    val testRDD = nonTrainById.subtractByKey(valById).values.cache()

    nonTrainById.unpersist()

    (trainRDD, valRDD, testRDD)
  }

  def computeStratumStats(
      rdd: RDD[Document]
  ): Map[(String, Int), Long] = {
    rdd.map(d => (d.documentType, d.polarity.toInt) -> 1L)
      .reduceByKey(_ + _)
      .collect()
      .toMap
  }

  def printStratumDistribution(
      trainStats: Map[(String, Int), Long],
      valStats: Map[(String, Int), Long],
      testStats: Map[(String, Int), Long],
      validTotal: Long
  ): Unit = {
    val allStrata = (trainStats.keys ++ valStats.keys ++ testStats.keys).toSeq.distinct.sorted

    println(f"${"Estrato (Tipo, Pol)"}%-25s | ${"Train"}%12s | ${"Val"}%12s | ${"Test"}%12s | ${"Total"}%12s")
    println("-" * 85)

    allStrata.foreach { case stratum @ (docType, pol) =>
      val cTrain = trainStats.getOrElse(stratum, 0L)
      val cVal = valStats.getOrElse(stratum, 0L)
      val cTest = testStats.getOrElse(stratum, 0L)
      val cTot = cTrain + cVal + cTest

      val pTrain = if (cTot > 0) cTrain * 100.0 / cTot else 0.0
      val pVal = if (cTot > 0) cVal * 100.0 / cTot else 0.0
      val pTest = if (cTot > 0) cTest * 100.0 / cTot else 0.0
      val pTotGlobal = if (validTotal > 0) cTot * 100.0 / validTotal else 0.0

      val name = s"($docType, $pol)"
      val sTrain = f"$cTrain%,d ($pTrain%5.1f%%)"
      val sVal = f"$cVal%,d ($pVal%5.1f%%)"
      val sTest = f"$cTest%,d ($pTest%5.1f%%)"
      val sTot = f"$cTot%,d ($pTotGlobal%5.1f%%)"

      println(f"$name%-25s | $sTrain%12s | $sVal%12s | $sTest%12s | $sTot%12s")
    }

    val totTrain = trainStats.values.sum
    val totVal = valStats.values.sum
    val totTest = testStats.values.sum
    val totSum = totTrain + totVal + totTest

    val stTrain = f"$totTrain%,d (${totTrain * 100.0 / totSum}%5.1f%%)"
    val stVal = f"$totVal%,d (${totVal * 100.0 / totSum}%5.1f%%)"
    val stTest = f"$totTest%,d (${totTest * 100.0 / totSum}%5.1f%%)"
    val stTot = f"$totSum%,d (100.0%%)"
    println(f"${"TOTAL"}%-25s | $stTrain%12s | $stVal%12s | $stTest%12s | $stTot%12s")
  }
}
