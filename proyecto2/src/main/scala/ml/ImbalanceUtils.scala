package ml

import org.apache.spark.sql.{DataFrame, Dataset, Row}
import org.apache.spark.sql.functions._
import org.apache.spark.sql.expressions.Window
import org.apache.spark.rdd.RDD
import org.apache.spark.rdd.RDD.rddToPairRDDFunctions
import scala.reflect.ClassTag
import scala.math.Ordering

object ImbalanceUtils {

  sealed trait BalancingStrategy
  case object NoBalancing extends BalancingStrategy
  case object ClassWeights extends BalancingStrategy
  case object RandomUndersampling extends BalancingStrategy
  case object StratifiedCompositeUndersampling extends BalancingStrategy

  case class BalanceConfig(
    strategy: BalancingStrategy = NoBalancing,
    targetColumn: String = "label",
    stratumColumn: Option[String] = None,
    seed: Long = 42L,
    targetCount: Option[Long] = None
  )

  def createStratumColumn(df: DataFrame, typeCol: String = "Type", polarityCol: String = "Polarity", outputCol: String = "Type_Polarity"): DataFrame = {
    df.withColumn(outputCol, concat_ws("_", col(typeCol), col(polarityCol).cast("int")))
  }

  def stratifiedSplit(
      df: DataFrame,
      stratumColumn: String,
      trainRatio: Double = 0.7,
      valRatio: Double = 0.2,
      testRatio: Double = 0.1,
      seed: Long = 42L
  ): (DataFrame, DataFrame, DataFrame) = {
    require(math.abs(trainRatio + valRatio + testRatio - 1.0) < 1e-10, "Ratios must sum to 1.0")

    val fractions = df
      .select(stratumColumn)
      .distinct()
      .collect()
      .map(_.getString(0))
      .map(_ -> trainRatio)
      .toMap

    val train = df.stat.sampleBy(stratumColumn, fractions, seed)
    val remaining = df.join(train, df.columns.toSeq, "left_anti")

    val valFrac = valRatio / (valRatio + testRatio)
    val valFractions = remaining
      .select(stratumColumn)
      .distinct()
      .collect()
      .map(_.getString(0))
      .map(_ -> valFrac)
      .toMap

    val validation = remaining.stat.sampleBy(stratumColumn, valFractions, seed)
    val test = remaining.join(validation, remaining.columns.toSeq, "left_anti")

    (train, validation, test)
  }

  def trainValTestSplit(
      df: DataFrame,
      config: BalanceConfig = BalanceConfig(),
      typeCol: String = "Type",
      polarityCol: String = "Polarity"
  ): (DataFrame, DataFrame, DataFrame) = {
    val stratumCol = config.stratumColumn.getOrElse("Type_Polarity")
    val dfWithStratum = if (df.columns.contains(stratumCol)) df else createStratumColumn(df, typeCol, polarityCol, stratumCol)
    stratifiedSplit(dfWithStratum, stratumCol, 0.7, 0.2, 0.1, config.seed)
  }

  def computeClassWeights(df: DataFrame, targetColumn: String): Map[Double, Double] = {
    val total = df.count().toDouble
    val counts = df
      .groupBy(targetColumn)
      .count()
      .collect()
      .map(row => row.getDouble(0) -> row.getLong(1).toDouble)
      .toMap

    counts.map { case (cls, cnt) =>
      cls -> (total / (counts.size * cnt))
    }
  }

  def addClassWeights(
      df: DataFrame,
      targetColumn: String,
      weightColumn: String = "class_weight"
  ): DataFrame = {
    val weights = computeClassWeights(df, targetColumn)
    val weightExpr = weights.foldLeft(lit(0.0)) { case (acc, (cls, w)) =>
      when(col(targetColumn) === cls, w).otherwise(acc)
    }
    df.withColumn(weightColumn, weightExpr)
  }

  def undersample(
      df: DataFrame,
      targetColumn: String,
      seed: Long = 42L
  ): DataFrame = {
    val classCounts = df
      .groupBy(targetColumn)
      .count()
      .collect()
      .map(row => row.getDouble(0) -> row.getLong(1))
      .toMap

    val minCount = classCounts.values.min

    val fractions = classCounts.map { case (cls, cnt) =>
      cls -> (minCount.toDouble / cnt)
    }

    df.stat.sampleBy(targetColumn, fractions, seed)
  }

  def undersampleToTarget(
      df: DataFrame,
      targetColumn: String,
      targetCount: Long,
      seed: Long = 42L
  ): DataFrame = {
    val classCounts = df
      .groupBy(targetColumn)
      .count()
      .collect()
      .map(row => row.getDouble(0) -> row.getLong(1))
      .toMap

    val fractions = classCounts.map { case (cls, cnt) =>
      val frac = targetCount.toDouble / cnt
      cls -> math.min(1.0, frac)
    }

    df.stat.sampleBy(targetColumn, fractions, seed)
  }

  def stratifiedCompositeUndersample(
      df: DataFrame,
      stratumColumn: String,
      seed: Long = 42L
  ): DataFrame = {
    val stratumCounts = df
      .groupBy(stratumColumn)
      .count()
      .collect()
      .map(row => row.getString(0) -> row.getLong(1))
      .toMap

    val minCount = stratumCounts.values.min

    val fractions = stratumCounts.map { case (stratum, cnt) =>
      stratum -> (minCount.toDouble / cnt)
    }

    df.stat.sampleBy(stratumColumn, fractions, seed)
  }

  def applyBalancing(
      df: DataFrame,
      config: BalanceConfig,
      typeCol: String = "Type",
      polarityCol: String = "Polarity"
  ): DataFrame = {
    config.strategy match {
      case NoBalancing =>
        df

      case ClassWeights =>
        addClassWeights(df, config.targetColumn, "class_weight")

      case RandomUndersampling =>
        undersample(df, config.targetColumn, config.seed)

      case StratifiedCompositeUndersampling =>
        val stratumCol = config.stratumColumn.getOrElse("Type_Polarity")
        val dfWithStratum = if (df.columns.contains(stratumCol)) df else createStratumColumn(df, typeCol, polarityCol, stratumCol)
        stratifiedCompositeUndersample(dfWithStratum, stratumCol, config.seed)
    }
  }

  def analyzeBalance(
      df: DataFrame,
      targetColumn: String,
      outputPath: Option[String] = None,
      prefix: String = ""
  ): DataFrame = {
    val total = df.count()
    val distribution = df
      .groupBy(targetColumn)
      .count()
      .withColumn("Percentage", round(col("count") * 100.0 / lit(total), 2))
      .orderBy(desc("count"))

    println(s"\n=== Balance Analysis: $targetColumn ${if (prefix.nonEmpty) s"($prefix)" else ""} ===")
    println(s"Total rows: $total")
    distribution.show(false)

    outputPath.foreach { path =>
      distribution.write.mode("overwrite").option("header", "true").csv(s"$path/${prefix}_balance_${targetColumn.toLowerCase}.csv")
    }

    distribution
  }

  def getBalanceStats(df: DataFrame, targetColumn: String): Map[String, Any] = {
    val total = df.count()
    val counts = df.groupBy(targetColumn).count().collect()
    val classCounts = counts.map(row => row.getDouble(0).toString -> row.getLong(1)).toMap
    val percentages = classCounts.map { case (cls, cnt) => cls -> (cnt.toDouble / total * 100) }
    val imbalanceRatio = if (classCounts.nonEmpty) classCounts.values.max.toDouble / classCounts.values.min.toDouble else 1.0

    Map(
      "total" -> total,
      "classCounts" -> classCounts,
      "percentages" -> percentages,
      "imbalanceRatio" -> imbalanceRatio,
      "numClasses" -> classCounts.size
    )
  }
}

/**
 * RDD-first balancing pipeline.
 *
 * The train/validation/test split and the re-sampling strategies run on
 * Spark RDDs (Pair RDD `sampleByKey` / `subtractByKey` for stratified sampling,
 * native `rdd.filter()` + `rdd.sample()` + `rdd.union()` for random
 * undersampling). The balanced RDD is converted back to a DataFrame only when
 * it is handed to Spark ML feature transformers/estimators.
 */
object BalancePipeline {
  import ImbalanceUtils._

  /**
   * Builds a pair RDD keyed by (Type, Polarity): RDD[((Type, Polarity), Row)].
   * Used for stratified sampling across the 15 Type * Polarity combinations.
   */
  private def toStratumPairRDD(
      df: DataFrame,
      typeCol: String = "Type",
      polarityCol: String = "Polarity"
  ): RDD[((String, Double), Row)] = {
    val typeIdx = df.schema.fieldIndex(typeCol)
    val polarityIdx = df.schema.fieldIndex(polarityCol)
    df.rdd.map { row => ((row.getString(typeIdx), row.getDouble(polarityIdx)), row) }
  }

  /**
   * Stratified train/validation/test split on a pair RDD using Pair RDD
   * transformations (sampleByKey + subtractByKey) across the K strata.
   */
  private def stratifiedSplitRDD3[K, V](
      pairRDD: RDD[(K, V)],
      trainRatio: Double,
      valRatio: Double,
      testRatio: Double,
      seed: Long
  )(implicit kt: ClassTag[K], ord: Ordering[K], vt: ClassTag[V]): (RDD[V], RDD[V], RDD[V]) = {
    require(math.abs(trainRatio + valRatio + testRatio - 1.0) < 1e-10, "Ratios must sum to 1.0")
    val counts = pairRDD.countByKey()
    val trainFractions = counts.map { case (k, _) => k -> trainRatio }.toMap
    val trainPairs = pairRDD.sampleByKey(withReplacement = false, trainFractions, seed)
    val train = trainPairs.values
    // Exact-pair complement: values not sampled into train (subtract, not subtractByKey)
    val remaining = pairRDD.subtract(trainPairs)
    val remainingCounts = remaining.countByKey()
    val valFrac = valRatio / (valRatio + testRatio)
    val valFractions = remainingCounts.map { case (k, _) => k -> valFrac }.toMap
    val valPairs = remaining.sampleByKey(withReplacement = false, valFractions, seed)
    val validation = valPairs.values
    val test = remaining.subtract(valPairs).values
    (train, validation, test)
  }

  /**
   * Stratified composite undersampling on a pair RDD: reduces every stratum to
   * the minimum stratum count using Pair RDD sampleByKey.
   */
  private def stratifiedCompositeUndersampleRDD[K, V](
      pairRDD: RDD[(K, V)],
      seed: Long = 42
  )(implicit kt: ClassTag[K], ord: Ordering[K], vt: ClassTag[V]): RDD[V] = {
    val counts = pairRDD.countByKey()
    if (counts.isEmpty) return pairRDD.values
    val minCount = counts.values.min
    val fractions = counts.map { case (k, cnt) => k -> (minCount.toDouble / cnt) }.toMap
    pairRDD.sampleByKey(withReplacement = false, fractions, seed).values
  }

  /**
   * Random undersampling on an RDD using native RDD functions:
   * rdd.filter() per class + rdd.sample(fraction) then rdd.union().
   */
  private def undersampleRDDByLabel[V](
      rdd: RDD[V],
      getLabel: V => String,
      seed: Long
  )(implicit vt: ClassTag[V]): RDD[V] = {
    val counts = rdd.map(v => (getLabel(v), 1L)).reduceByKey(_ + _).collectAsMap()
    if (counts.isEmpty) return rdd
    val minCount = counts.values.min
    val fractions = counts.map { case (label, cnt) => label -> (minCount.toDouble / cnt) }
    val sampled = fractions.toSeq.map { case (label, frac) =>
      rdd.filter(v => getLabel(v) == label).sample(withReplacement = false, frac, seed)
    }
    sampled.reduce((a, b) => a.union(b))
  }

  def run(
      df: DataFrame,
      config: BalanceConfig = BalanceConfig(),
      typeCol: String = "Type",
      polarityCol: String = "Polarity"
  ): (DataFrame, DataFrame, DataFrame) = {
    val spark = df.sparkSession
    import spark.implicits._

    val dfWithStratum = createStratumColumn(df, typeCol, polarityCol)
    val schema = dfWithStratum.schema

    // Pair RDD: RDD[((Type, Polarity), Row)] -> stratified split across the 15 strata
    val pairRDD = toStratumPairRDD(dfWithStratum, typeCol, polarityCol)
    val (trainRDD, valRDD, testRDD) = stratifiedSplitRDD3(pairRDD, 0.7, 0.2, 0.1, config.seed)

    val trainRaw = spark.createDataFrame(trainRDD, schema)
    val valRaw = spark.createDataFrame(valRDD, schema)
    val testRaw = spark.createDataFrame(testRDD, schema)

    val trainBalanced = applyBalancing(trainRaw, config, typeCol, polarityCol)
    (trainBalanced, valRaw, testRaw)
  }

  def runWithAnalysis(
      df: DataFrame,
      config: BalanceConfig = BalanceConfig(),
      outputPath: String = "info_data/balance",
      typeCol: String = "Type",
      polarityCol: String = "Polarity"
  ): (DataFrame, DataFrame, DataFrame) = {
    val spark = df.sparkSession
    import spark.implicits._

    val dfWithStratum = createStratumColumn(df, typeCol, polarityCol)
    val schema = dfWithStratum.schema

    // Pair RDD: RDD[((Type, Polarity), Row)] -> stratified split across the 15 strata
    val pairRDD = toStratumPairRDD(dfWithStratum, typeCol, polarityCol)
    val (trainRDD, valRDD, testRDD) = stratifiedSplitRDD3(pairRDD, 0.7, 0.2, 0.1, config.seed)

    val trainRaw = spark.createDataFrame(trainRDD, schema)
    val valRaw = spark.createDataFrame(valRDD, schema)
    val testRaw = spark.createDataFrame(testRDD, schema)

    analyzeBalance(trainRaw, "Type_Polarity", Some(outputPath), "train_original")
    analyzeBalance(valRaw, "Type_Polarity", Some(outputPath), "val_original")
    analyzeBalance(testRaw, "Type_Polarity", Some(outputPath), "test_original")

    val trainBalanced = applyBalancing(trainRaw, config, typeCol, polarityCol)

    analyzeBalance(trainBalanced, config.targetColumn, Some(outputPath), s"train_${config.strategy}")

    (trainBalanced, valRaw, testRaw)
  }

  def applyBalancing(
      df: DataFrame,
      config: BalanceConfig,
      typeCol: String = "Type",
      polarityCol: String = "Polarity"
  ): DataFrame = {
    config.strategy match {
      case NoBalancing =>
        df

      case ClassWeights =>
        addClassWeights(df, config.targetColumn, "class_weight")

      case RandomUndersampling =>
        val spark = df.sparkSession
        import spark.implicits._
        val labelIdx = df.schema.fieldIndex(config.targetColumn)
        // RDD random undersampling: filter per class + sample + union
        val balanced = undersampleRDDByLabel[Row](
          df.rdd,
          row => Option(row.getAs[Any](labelIdx)).map(_.toString).getOrElse(""),
          config.seed
        )
        spark.createDataFrame(balanced, df.schema)

      case StratifiedCompositeUndersampling =>
        val spark = df.sparkSession
        import spark.implicits._
        val stratumCol = config.stratumColumn.getOrElse("Type_Polarity")
        val dfWithStratum = if (df.columns.contains(stratumCol)) df else createStratumColumn(df, typeCol, polarityCol, stratumCol)
        // Pair RDD: RDD[((Type, Polarity), Row)] -> stratified composite undersampling
        val pairRDD = toStratumPairRDD(dfWithStratum, typeCol, polarityCol)
        val balanced = stratifiedCompositeUndersampleRDD(pairRDD, config.seed)
        spark.createDataFrame(balanced, dfWithStratum.schema)
    }
  }
}
