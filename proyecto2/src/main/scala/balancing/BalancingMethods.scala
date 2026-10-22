package balancing

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.Row
import org.apache.spark.sql.functions._
import org.apache.spark.sql.expressions.Window
import org.apache.spark.rdd.RDD
import org.apache.spark.rdd.RDD.rddToPairRDDFunctions
import scala.reflect.ClassTag
import scala.math.Ordering
import java.io.{File, PrintWriter}

object BalancingMethods {

  sealed trait BalancingStrategy
  case object Undersampling extends BalancingStrategy
  case object ClassWeights extends BalancingStrategy
  case object StratifiedComposite extends BalancingStrategy

  // ---------------------------------------------------------------------------
  // RDD-based sampling helpers (Pair RDD transformations)
  // ---------------------------------------------------------------------------

  /** Builds a pair RDD keyed by the stratum column: RDD[(stratumValue, Row)].
    */
  def toPairRDD(df: DataFrame, stratumColumn: String): RDD[(String, Row)] = {
    val idx = df.schema.fieldIndex(stratumColumn)
    df.rdd.map(row => (Option(row.get(idx)).map(_.toString).getOrElse(""), row))
  }

  /** Random undersampling using native RDD functions: rdd.filter() per class +
    * rdd.sample(fraction) then rdd.union().
    */
  def undersampleRDD[T: scala.reflect.ClassTag](
      rdd: RDD[T],
      getLabel: T => String,
      seed: Long = 42
  ): RDD[T] = {
    val counts =
      rdd.map(r => (getLabel(r), 1L)).reduceByKey(_ + _).collectAsMap()
    if (counts.isEmpty) return rdd
    val minCount = counts.values.min
    val fractions = counts.map { case (label, cnt) =>
      label -> (minCount.toDouble / cnt)
    }
    val sampled = fractions.toSeq.map { case (label, frac) =>
      rdd
        .filter(r => getLabel(r) == label)
        .sample(withReplacement = false, frac, seed)
    }
    sampled.reduce((a, b) => a.union(b))
  }

  /** Stratified composite undersampling on a pair RDD. Represents RDD[((Type,
    * Polarity), Row)] and samples across the 15 Type * Polarity combinations
    * using Pair RDD sampleByKey.
    */
  def stratifiedCompositeUndersampleRDD[K, V](
      pairRDD: RDD[(K, V)],
      seed: Long = 42
  )(implicit kt: ClassTag[K], ord: Ordering[K], vt: ClassTag[V]): RDD[V] = {
    val counts = pairRDD.countByKey()
    if (counts.isEmpty) return pairRDD.values
    val minCount = counts.values.min
    val fractions = counts.map { case (k, cnt) =>
      k -> (minCount.toDouble / cnt)
    }.toMap
    pairRDD.sampleByKey(withReplacement = false, fractions, seed).values
  }

  /** Stratified train/test split via Pair RDD sampleByKey + subtractByKey. */
  def stratifiedSplitRDD[K, V](
      pairRDD: RDD[(K, V)],
      trainRatio: Double = 0.8,
      seed: Long = 42
  )(implicit
      kt: ClassTag[K],
      ord: Ordering[K],
      vt: ClassTag[V]
  ): (RDD[V], RDD[V]) = {
    val counts = pairRDD.countByKey()
    val trainFractions = counts.map { case (k, _) => k -> trainRatio }.toMap
    val trainPairs =
      pairRDD.sampleByKey(withReplacement = false, trainFractions, seed)
    val train = trainPairs.values
    val test = pairRDD.subtract(trainPairs).values
    (train, test)
  }

  /** Stratified train/validation/test split across the 15 Type * Polarity
    * combinations.
    */
  def stratifiedSplitRDD3[K, V](
      pairRDD: RDD[(K, V)],
      trainRatio: Double,
      valRatio: Double,
      testRatio: Double,
      seed: Long
  )(implicit
      kt: ClassTag[K],
      ord: Ordering[K],
      vt: ClassTag[V]
  ): (RDD[V], RDD[V], RDD[V]) = {
    require(
      math.abs(trainRatio + valRatio + testRatio - 1.0) < 1e-10,
      "Ratios must sum to 1.0"
    )
    val counts = pairRDD.countByKey()
    val trainFractions = counts.map { case (k, _) => k -> trainRatio }.toMap
    val trainPairs =
      pairRDD.sampleByKey(withReplacement = false, trainFractions, seed)
    val train = trainPairs.values
    val remaining = pairRDD.subtractByKey(trainPairs)
    val remainingCounts = remaining.countByKey()
    val valFrac = valRatio / (valRatio + testRatio)
    val valFractions = remainingCounts.map { case (k, _) => k -> valFrac }.toMap
    val valPairs =
      remaining.sampleByKey(withReplacement = false, valFractions, seed)
    val validation = valPairs.values
    val test = remaining.subtractByKey(valPairs).values
    (train, validation, test)
  }

  // ---------------------------------------------------------------------------
  // DataFrame APIs (now backed by RDD transformations)
  // ---------------------------------------------------------------------------

  def createStratumColumn(df: DataFrame): DataFrame = {
    df.withColumn(
      "Type_Polarity",
      concat_ws("_", col("Type"), col("Polarity").cast("int"))
    )
  }

  def stratifiedSplit(
      df: DataFrame,
      stratumColumn: String,
      trainRatio: Double = 0.8,
      seed: Long = 42
  ): (DataFrame, DataFrame) = {
    val spark = df.sparkSession
    import spark.implicits._
    val pairRDD = toPairRDD(df, stratumColumn)
    val (trainRDD, testRDD) = stratifiedSplitRDD(pairRDD, trainRatio, seed)
    val schema = df.schema
    (
      spark.createDataFrame(trainRDD, schema),
      spark.createDataFrame(testRDD, schema)
    )
  }

  def computeClassWeights(
      df: DataFrame,
      targetColumn: String
  ): Map[String, Double] = {
    val total = df.count().toDouble
    val counts = df
      .groupBy(targetColumn)
      .count()
      .collect()
      .map(row => row.getString(0) -> row.getLong(1).toDouble)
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
      seed: Long = 42
  ): DataFrame = {
    val spark = df.sparkSession
    import spark.implicits._
    val labelIdx = df.schema.fieldIndex(targetColumn)
    val balanced =
      undersampleRDD[Row](df.rdd, _.getAs[Any](labelIdx).toString, seed)
    spark.createDataFrame(balanced, df.schema)
  }

  def undersampleToTarget(
      df: DataFrame,
      targetColumn: String,
      targetCount: Long,
      seed: Long = 42
  ): DataFrame = {
    val spark = df.sparkSession
    import spark.implicits._
    val pairRDD = toPairRDD(df, targetColumn)
    val counts = pairRDD.countByKey()
    val fractions = counts.map { case (k, cnt) =>
      val frac = targetCount.toDouble / cnt
      k -> math.min(1.0, frac)
    }.toMap
    val balanced =
      pairRDD.sampleByKey(withReplacement = false, fractions, seed).values
    spark.createDataFrame(balanced, df.schema)
  }

  def stratifiedCompositeUndersample(
      df: DataFrame,
      stratumColumn: String,
      seed: Long = 42
  ): DataFrame = {
    val spark = df.sparkSession
    import spark.implicits._
    val pairRDD = toPairRDD(df, stratumColumn)
    val balanced = stratifiedCompositeUndersampleRDD(pairRDD, seed)
    spark.createDataFrame(balanced, df.schema)
  }

  def analyzeBalance(
      df: DataFrame,
      targetColumn: String,
      outputFolder: String,
      prefix: String = ""
  ): Unit = {
    val carpetaSalida = new File(outputFolder)
    carpetaSalida.mkdirs()

    val total = df.count()
    val distribution = df
      .groupBy(targetColumn)
      .count()
      .withColumn("Percentage", round(col("count") * 100.0 / lit(total), 2))
      .orderBy(desc("count"))

    println(s"\n=== Balance Analysis: $targetColumn ${
        if (prefix.nonEmpty) s"($prefix)" else ""
      } ===")
    println(s"Total rows: $total")
    distribution.show(false)

    val writer = new PrintWriter(
      new File(
        s"$outputFolder/${prefix}_balance_${targetColumn.toLowerCase}.csv"
      )
    )
    try {
      writer.println(s"$targetColumn,Count,Percentage")
      distribution.collect().foreach { row =>
        writer.println(
          s"${row.getString(0)},${row.getLong(1)},${row.getDouble(2)}"
        )
      }
    } finally writer.close()
  }

  def balancePipeline(
      df: DataFrame,
      strategy: BalancingStrategy,
      outputFolder: String = "info_data/balance"
  ): (DataFrame, DataFrame, DataFrame) = {
    val dfWithStratum = createStratumColumn(df)

    val (trainRaw, test) =
      stratifiedSplit(dfWithStratum, "Type_Polarity", 0.8, 42)

    val trainBalanced = strategy match {
      case Undersampling =>
        println("\n>>> Applying RDD UNDERSAMPLING on training set...")
        val balanced = undersample(trainRaw, "Type_Polarity", 42)
        analyzeBalance(
          balanced,
          "Type_Polarity",
          outputFolder,
          "train_undersampled"
        )
        balanced

      case ClassWeights =>
        println("\n>>> Computing CLASS WEIGHTS on training set...")
        val weighted =
          addClassWeights(trainRaw, "Type_Polarity", "class_weight")
        analyzeBalance(
          weighted,
          "Type_Polarity",
          outputFolder,
          "train_weighted"
        )
        weighted

      case StratifiedComposite =>
        println(
          "\n>>> Applying RDD STRATIFIED COMPOSITE UNDERSAMPLING on training set..."
        )
        val balanced =
          stratifiedCompositeUndersample(trainRaw, "Type_Polarity", 42)
        analyzeBalance(
          balanced,
          "Type_Polarity",
          outputFolder,
          "train_stratified_composite"
        )
        balanced
    }

    analyzeBalance(trainRaw, "Type_Polarity", outputFolder, "train_original")
    analyzeBalance(test, "Type_Polarity", outputFolder, "test_original")

    (trainRaw, trainBalanced, test)
  }

  def balanceSingleColumn(
      df: DataFrame,
      targetColumn: String,
      strategy: BalancingStrategy,
      seed: Long = 42
  ): DataFrame = {
    strategy match {
      case Undersampling => undersample(df, targetColumn, seed)
      case ClassWeights  => addClassWeights(df, targetColumn, "class_weight")
      case StratifiedComposite =>
        stratifiedCompositeUndersample(df, targetColumn, seed)
    }
  }

  def stratifiedSplit3Way(
      df: DataFrame,
      stratumColumn: String,
      trainRatio: Double = 0.7,
      valRatio: Double = 0.2,
      testRatio: Double = 0.1,
      seed: Long = 42
  ): (DataFrame, DataFrame, DataFrame) = {
    require(
      math.abs(trainRatio + valRatio + testRatio - 1.0) < 1e-10,
      "Ratios must sum to 1.0"
    )

    val fractionsTrain = df
      .select(stratumColumn)
      .distinct()
      .collect()
      .map(_.getString(0))
      .map(_ -> trainRatio)
      .toMap

    val train = df.stat.sampleBy(stratumColumn, fractionsTrain, seed)
    val remaining = df.join(train, df.columns.toSeq, "left_anti")

    val valFraction = valRatio / (valRatio + testRatio)
    val fractionsVal = remaining
      .select(stratumColumn)
      .distinct()
      .collect()
      .map(_.getString(0))
      .map(_ -> valFraction)
      .toMap

    val validation =
      remaining.stat.sampleBy(stratumColumn, fractionsVal, seed + 1)
    val test = remaining.join(validation, remaining.columns.toSeq, "left_anti")

    (train, validation, test)
  }
}
