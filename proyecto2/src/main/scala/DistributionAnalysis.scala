import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions._
import org.knowm.xchart._
import java.io.{File, PrintWriter}
import scala.collection.JavaConverters._

object DistributionAnalysis {

  def analyze(df: DataFrame, outputFolder: String): Unit = {

    val carpetaSalida = new File(outputFolder)
    carpetaSalida.mkdirs()

    println("\n========================================")
    println("   ANALISIS DE DISTRIBUCION")
    println("========================================")

    analyzeType(df, outputFolder)

    analyzePolarity(df, outputFolder)

    analyzeTypePolarity(df, outputFolder)
  }


  // ------------------------------------------------------------
  // 1. DISTRIBUCION DE TYPE
  // ------------------------------------------------------------

  def analyzeType(df: DataFrame, outputFolder: String): Unit = {

    println("\n========================================")
    println("DISTRIBUCION DE TYPE")
    println("========================================")

    val total = df.filter(col("Type").isNotNull).count()

    val distribution = df
      .filter(col("Type").isNotNull)
      .groupBy("Type")
      .count()
      .withColumn(
        "Percentage",
        round(col("count") * 100.0 / lit(total), 2)
      )
      .orderBy(desc("count"))

    println("\nTabla de distribucion:")
    distribution.show(false)

    // Guardar tabla CSV
    val rows = distribution.collect()

    val writer = new PrintWriter(
      new File(s"$outputFolder/tabla_type.csv")
    )

    try {
      writer.println("Type,Count,Percentage")

      rows.foreach { row =>
        val tipo = row.getAs[String]("Type")
        val count = row.getAs[Long]("count")
        val percentage = row.getAs[Double]("Percentage")

        writer.println(s"$tipo,$count,$percentage")
      }

    } finally {
      writer.close()
    }

    // Grafica
    val labels = rows.map(_.getAs[String]("Type")).toSeq

    val values = rows
      .map(_.getAs[Long]("count"): Number)
      .toSeq

    guardarBarChart(
      "Distribucion de Type",
      "Numero de resenas",
      labels,
      values,
      outputFolder,
      "grafica_type"
    )
  }


  // ------------------------------------------------------------
  // 2. DISTRIBUCION DE POLARITY
  // ------------------------------------------------------------

  def analyzePolarity(df: DataFrame, outputFolder: String): Unit = {

    println("\n========================================")
    println("DISTRIBUCION DE POLARITY")
    println("========================================")

    val polarityDF = df
      .filter(col("Polarity").isNotNull)

    val total = polarityDF.count()

    val distribution = polarityDF
      .groupBy("Polarity")
      .count()
      .withColumn(
        "Percentage",
        round(col("count") * 100.0 / lit(total), 2)
      )
      .orderBy(col("Polarity").asc)

    println("\nTabla de distribucion:")
    distribution.show(false)


    // --------------------------------------------------------
    // Estadisticos
    // --------------------------------------------------------

    val statistics = polarityDF
      .agg(
        avg("Polarity").as("Mean"),
        expr("percentile_approx(Polarity, 0.5)").as("Median")
      )
      .collect()(0)

    val mean = statistics.getAs[Double]("Mean")
    val median = statistics.getAs[Double]("Median")


    // Moda
    val modeRows = polarityDF
      .groupBy("Polarity")
      .count()
      .orderBy(desc("count"))
      .collect()

    val maxFrequency = modeRows.head.getAs[Long]("count")

    val modes = modeRows
      .filter(_.getAs[Long]("count") == maxFrequency)
      .map(_.getAs[Double]("Polarity"))

    println("\nEstadisticos de Polarity:")
    println(f"Media:   $mean%.2f")
    println(f"Mediana: $median%.2f")
    println(s"Moda:    ${modes.mkString(", ")}")
    println(s"Frecuencia de la moda: $maxFrequency")


    // --------------------------------------------------------
    // Guardar tabla CSV
    // --------------------------------------------------------

    val rows = distribution.collect()

    val writer = new PrintWriter(
      new File(s"$outputFolder/tabla_polarity.csv")
    )

    try {

      writer.println("Polarity,Count,Percentage")

      rows.foreach { row =>
        val polarity = row.getAs[Double]("Polarity")
        val count = row.getAs[Long]("count")
        val percentage = row.getAs[Double]("Percentage")

        writer.println(s"$polarity,$count,$percentage")
      }

      writer.println()
      writer.println("Statistic,Value")
      writer.println(f"Mean,$mean%.2f")
      writer.println(f"Median,$median%.2f")
      writer.println(s"Mode,${modes.mkString(" | ")}")
      writer.println(s"ModeFrequency,$maxFrequency")

    } finally {
      writer.close()
    }


    // --------------------------------------------------------
    // Grafica
    // --------------------------------------------------------

    val labels = rows
      .map(row => row.getAs[Double]("Polarity").toInt.toString)
      .toSeq

    val values = rows
      .map(_.getAs[Long]("count"): Number)
      .toSeq

    guardarBarChart(
      "Distribucion de Polarity",
      "Numero de resenas",
      labels,
      values,
      outputFolder,
      "grafica_polarity"
    )
  }


  // ------------------------------------------------------------
  // 3. DISTRIBUCION CONJUNTA TYPE x POLARITY
  // ------------------------------------------------------------

  def analyzeTypePolarity(
      df: DataFrame,
      outputFolder: String
  ): Unit = {

    println("\n========================================")
    println("DISTRIBUCION CONJUNTA TYPE x POLARITY")
    println("========================================")


    // --------------------------------------------------------
    // Frecuencias absolutas
    // --------------------------------------------------------

    val counts = df
      .filter(
        col("Type").isNotNull &&
        col("Polarity").isNotNull
      )
      .groupBy("Type", "Polarity")
      .count()
      .orderBy("Type", "Polarity")

    println("\nFrecuencias:")
    counts.show(false)


    // --------------------------------------------------------
    // Porcentaje dentro de cada Type
    // --------------------------------------------------------

    val percentages = counts
      .withColumn(
        "TypeTotal",
        sum("count").over(
          org.apache.spark.sql.expressions.Window
            .partitionBy("Type")
        )
      )
      .withColumn(
        "Percentage",
        round(col("count") * 100.0 / col("TypeTotal"), 2)
      )
      .drop("TypeTotal")
      .orderBy("Type", "Polarity")


    println("\nPorcentajes dentro de cada Type:")
    percentages.show(false)


    // --------------------------------------------------------
    // Tabla CSV
    // --------------------------------------------------------

    val rows = percentages.collect()

    val writer = new PrintWriter(
      new File(s"$outputFolder/tabla_type_polarity.csv")
    )

    try {

      writer.println(
        "Type,Polarity,Count,Percentage"
      )

      rows.foreach { row =>

        val tipo = row.getAs[String]("Type")
        val polarity = row.getAs[Double]("Polarity")
        val count = row.getAs[Long]("count")
        val percentage = row.getAs[Double]("Percentage")

        writer.println(
          s"$tipo,$polarity,$count,$percentage"
        )
      }

    } finally {
      writer.close()
    }


    // --------------------------------------------------------
    // Grafica comparativa
    // --------------------------------------------------------

    val types = rows
      .map(_.getAs[String]("Type"))
      .distinct

    val polarities = Seq(1, 2, 3, 4, 5)

    val categories = polarities.map(_.toString)


    val chart = new CategoryChartBuilder()
      .width(1000)
      .height(600)
      .title("Distribucion de Polarity por Type")
      .xAxisTitle("Polarity")
      .yAxisTitle("Porcentaje dentro de Type (%)")
      .build()

    chart.getStyler.setLegendVisible(true)
    chart.getStyler.setXAxisLabelRotation(0)


    types.foreach { tipo =>

      val valores = polarities.map { polarity =>

        val resultado = rows.find { row =>
          row.getAs[String]("Type") == tipo &&
          row.getAs[Double]("Polarity").toInt == polarity
        }

        resultado match {
          case Some(row) =>
            row.getAs[Double]("Percentage"): Number

          case None =>
            0.0: Number
        }
      }

      chart.addSeries(
        tipo,
        categories.asJava,
        valores.asJava
      )
    }


    BitmapEncoder.saveBitmap(
      chart,
      s"$outputFolder/grafica_type_polarity",
      BitmapEncoder.BitmapFormat.PNG
    )
  }


  // ------------------------------------------------------------
  // FUNCION AUXILIAR PARA GRAFICAS
  // ------------------------------------------------------------

  def guardarBarChart(
      titulo: String,
      ejeY: String,
      etiquetas: Seq[String],
      valores: Seq[Number],
      outputFolder: String,
      nombreArchivo: String
  ): Unit = {

    val chart = new CategoryChartBuilder()
      .width(900)
      .height(600)
      .title(titulo)
      .xAxisTitle("")
      .yAxisTitle(ejeY)
      .build()

    chart.getStyler.setLegendVisible(false)
    chart.getStyler.setXAxisLabelRotation(0)

    chart.addSeries(
      titulo,
      etiquetas.asJava,
      valores.asJava
    )

    BitmapEncoder.saveBitmap(
      chart,
      s"$outputFolder/$nombreArchivo",
      BitmapEncoder.BitmapFormat.PNG
    )
  }
}