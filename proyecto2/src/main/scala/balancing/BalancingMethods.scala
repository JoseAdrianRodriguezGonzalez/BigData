package balancing

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions._
import org.apache.spark.sql.expressions.Window
import java.io.{File, PrintWriter}

object BalancingMethods {

  sealed trait BalancingStrategy
  case object Undersampling extends BalancingStrategy
  case object ClassWeights extends BalancingStrategy

  def createStratumColumn(df: DataFrame): DataFrame = {
    df.withColumn("Type_Polarity",
      concat_ws("_", col("Type"), col("Polarity").cast("int"))
    )
  }

  def stratifiedSplit(
      df: DataFrame,
      stratumColumn: String,
      trainRatio: Double = 0.8,
      seed: Long = 42
  ): (DataFrame, DataFrame) = {
    val fractions = df
      .select(stratumColumn)
      .distinct()
      .collect()
      .map(_.getString(0))
      .map(_ -> trainRatio)
      .toMap

    val train = df.stat.sampleBy(stratumColumn, fractions, seed)
    val test = df.join(train, df.columns.toSeq, "left_anti")
    (train, test)
  }

  def computeClassWeights(df: DataFrame, targetColumn: String): Map[String, Double] = {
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

  def addClassWeights(df: DataFrame, targetColumn: String, weightColumn: String = "class_weight"): DataFrame = {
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
    val classCounts = df
      .groupBy(targetColumn)
      .count()
      .collect()
      .map(row => row.getString(0) -> row.getLong(1))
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
      seed: Long = 42
  ): DataFrame = {
    val classCounts = df
      .groupBy(targetColumn)
      .count()
      .collect()
      .map(row => row.getString(0) -> row.getLong(1))
      .toMap

    val fractions = classCounts.map { case (cls, cnt) =>
      val frac = targetCount.toDouble / cnt
      cls -> math.min(1.0, frac)
    }

    df.stat.sampleBy(targetColumn, fractions, seed)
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

    println(s"\n=== Balance Analysis: $targetColumn ${if (prefix.nonEmpty) s"($prefix)" else ""} ===")
    println(s"Total rows: $total")
    distribution.show(false)

    val writer = new PrintWriter(new File(s"$outputFolder/${prefix}_balance_${targetColumn.toLowerCase}.csv"))
    try {
      writer.println(s"$targetColumn,Count,Percentage")
      distribution.collect().foreach { row =>
        writer.println(s"${row.getString(0)},${row.getLong(1)},${row.getDouble(2)}")
      }
    } finally writer.close()
  }

  def balancePipeline(
      df: DataFrame,
      strategy: BalancingStrategy,
      outputFolder: String = "info_data/balance"
  ): (DataFrame, DataFrame, DataFrame) = {
    val dfWithStratum = createStratumColumn(df)

    val (trainRaw, test) = stratifiedSplit(dfWithStratum, "Type_Polarity", 0.8, 42)

    val trainBalanced = strategy match {
      case Undersampling =>
        println("\n>>> Applying UNDERSAMPLING on training set...")
        val balanced = undersample(trainRaw, "Type_Polarity", 42)
        analyzeBalance(balanced, "Type_Polarity", outputFolder, "train_undersampled")
        balanced

      case ClassWeights =>
        println("\n>>> Computing CLASS WEIGHTS on training set...")
        val weighted = addClassWeights(trainRaw, "Type_Polarity", "class_weight")
        analyzeBalance(weighted, "Type_Polarity", outputFolder, "train_weighted")
        weighted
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
      case ClassWeights => addClassWeights(df, targetColumn, "class_weight")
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
    require(math.abs(trainRatio + valRatio + testRatio - 1.0) < 1e-10, "Ratios must sum to 1.0")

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

    val validation = remaining.stat.sampleBy(stratumColumn, fractionsVal, seed + 1)
    val test = remaining.join(validation, remaining.columns.toSeq, "left_anti")

    (train, validation, test)
  }
}