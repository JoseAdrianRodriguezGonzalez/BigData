import org.apache.spark.sql.SparkSession
import org.apache.spark.sql.functions._
import org.apache.spark.sql.types.StringType
import org.knowm.xchart._
import org.knowm.xchart.style.Styler._
import java.io.{File, PrintWriter}
import scala.collection.mutable
import scala.collection.JavaConverters._
import balancing.BalancingMethods

object Info extends Serializable {
  val mojibakeRegex = """\S*[ÃÂ]\S*|\S*;[a-z]\S*""".r

  def findMojibake(s: String): Array[String] =
    if (s == null) Array.empty[String] else mojibakeRegex.findAllIn(s).toArray

  def truncated(values: Array[String], numShow: Int = 3): String = {
    if (values.length <= 2 * numShow) values.mkString("[", ", ", "]")
    else (values.take(numShow) ++ Array("...") ++ values.takeRight(numShow)).mkString("[", ", ", "]")
  }

  def main(args: Array[String]): Unit = {
    System.setProperty("java.awt.headless", "true")

    val spark = SparkSession.builder()
      .appName("InformacionGeneralRestMex")
      .master("local[*]")
      .config("spark.driver.memory", "4g") // Asignar memoria
      .getOrCreate()

    spark.conf.set("spark.sql.shuffle.partitions", "8")
    spark.sparkContext.setLogLevel("WARN")

    val findMojibakeUDF = udf(findMojibake _)

    val dfRaw = spark.read
      .option("header", "true")
      .option("inferSchema", "true")
      .option("multiLine", "true")
      .option("escape", "\"")
      .csv("data/Rest-Mex_2025_train.csv") //df

    val columnas = dfRaw.columns

    val dfNormalizado = dfRaw.schema.fields.foldLeft(dfRaw) { (accDf, campo) =>
      if (campo.dataType == StringType) {
        accDf.withColumn(
          campo.name,
          when(trim(col(campo.name)) === "", lit(null)).otherwise(col(campo.name))
        )
      } else {
        accDf
      }
    }

    val df = dfNormalizado.withColumn("row_index", monotonically_increasing_id()).cache()
    val n = df.count()

    println("No. registros: " + n)
    println("\nNo. variables: " + columnas.length)
    println("Variables:\n" + columnas.mkString("[", ", ", "]"))
    println("\nTipo de datos: ")
    df.dtypes.filter(_._1 != "row_index").foreach { case (nombre, tipo) => println(s"$nombre  $tipo") }

    val nulosPorColumna = columnas.map(c => c -> df.filter(col(c).isNull).count()).toMap
    val totalNulos = nulosPorColumna.values.sum
    val hayNulos = totalNulos > 0
    println("\n¿Hay valores nulos?: " + hayNulos)
    if (hayNulos) {
      println("Cantidad: " + totalNulos)
      println("\nValores faltantes (cantidad y %):")
      columnas.foreach { c =>
        val cantidad = nulosPorColumna(c)
        val porcentaje = math.round((cantidad.toDouble / n * 100) * 1000) / 1000.0
        println(f"$c%-10s $cantidad%d  $porcentaje%%")
      }
      println("\nDetalle de los valores nulos por fila:")
      val filasConNulos = df.filter(columnas.map(c => col(c).isNull).reduce(_ || _))
      filasConNulos.collect().foreach { fila =>
        println("\nFila (row_index): " + fila.getAs[Long]("row_index"))
        columnas.foreach { c => println(f"$c%-10s ${fila.getAs[Any](c)}") }
      }
    } else {
      println("No hay valores nulos\n")
    }

    val nUnicosPorColumna = columnas.map(c => c -> df.select(c).filter(col(c).isNotNull).distinct().count()).toMap
    println("\nValores únicos:")
    columnas.foreach { c =>
      val muestraValores = df.select(c).filter(col(c).isNotNull).distinct().limit(6).collect().map(_.get(0).toString)
      println(s"\nColumna: $c\nNo.Valores únicos: ${nUnicosPorColumna(c)}\nValores únicos (muestra):\n${truncated(muestraValores)}")
    }

    println("\nValores que aparecen una sola vez:")
    columnas.foreach { c =>
      val conteos = df.filter(col(c).isNotNull).groupBy(c).count().filter(col("count") === 1).cache()
      val nSingletons = conteos.count()
      println(s"\nColumna: $c\nSingletons: $nSingletons")
      if (nSingletons > 0) {
        val muestra = conteos.select(c).limit(20).collect().map(_.get(0).toString)
        println(s"Valores (muestra):\n${muestra.mkString("[", ", ", "]")}")
      }
      conteos.unpersist()
    }

    println("\nDuplicados:") // Duplicados hash x md5 - Concatenación de todas las columnas y hash md5
    val dfHash = df.withColumn("row_hash", md5(concat_ws("||", columnas.map(c => coalesce(col(c).cast("string"), lit(""))): _*)))
    
    val grupos = dfHash.groupBy("row_hash")
      .agg(collect_list("row_index").as("indices"), count("*").as("cnt"))
      .filter(col("cnt") > 1)
      .collect()

    val filasTotalmenteDuplicadas = grupos.map(_.getAs[Seq[Long]]("indices").length - 1).sum
    println("Filas totalmente duplicadas: " + filasTotalmenteDuplicadas)

    if (grupos.nonEmpty) {
      println(s"Grupos de filas duplicadas (${grupos.length}):")
      val listaGrupos = grupos.map(g => g.getAs[Seq[Long]]("indices").mkString("[", ", ", "]"))
      println(listaGrupos.take(10).mkString("[", ", ", "]") + (if(listaGrupos.length > 10) " ...]" else ""))
    } else {
      println("No hay filas totalmente duplicadas")
    }

    println("\nValores repetidos por columna:")
    val umbralCardinalidad = 0.1
    val repetidosPorColumna = mutable.Map[String, Long]()
    columnas.foreach { c =>
      val nUnicos = nUnicosPorColumna(c)
      val proporcionUnicos = nUnicos.toDouble / n
      if (proporcionUnicos > umbralCardinalidad) {
        val nGruposDistintos = nUnicos + (if (nulosPorColumna(c) > 0) 1 else 0)
        val repetidos = n - nGruposDistintos
        repetidosPorColumna(c) = repetidos
        val pct = math.round((repetidos.toDouble / n * 100) * 100) / 100.0
        println(s"Columna: $c - $repetidos valores repetidos ($pct%)")
      } else {
        println(s"Columna: $c - omitida (columna categórica con pocas clases, $nUnicos valores distintos)")
      }
    }

    println("\nPosibles problemas de encoding:")
    val sospechosasPorColumna = mutable.Map[String, Long]()
    val pctSospechosoPorColumna = mutable.Map[String, Double]()
    columnas.foreach { c =>
      val conMatches = df.filter(col(c).isNotNull)
        .withColumn("matches", findMojibakeUDF(col(c).cast("string"))).cache()
      val ocurrencias = conMatches.select(explode(col("matches")).as("palabra")).collect().map(_.getString(0))
      val sospechosas = conMatches.filter(size(col("matches")) > 0).count()
      val pct = math.round((sospechosas.toDouble / n * 100) * 100) / 100.0
      sospechosasPorColumna(c) = sospechosas
      pctSospechosoPorColumna(c) = pct
      println(s"\nColumna: $c - $sospechosas filas con caracteres raros ($pct%)")
      if (ocurrencias.nonEmpty) {
        val palabrasUnicas = ocurrencias.distinct.sorted
        println(s"Ocurrencias totales: ${ocurrencias.length}, palabras distintas: ${palabrasUnicas.length}")
        println(s"Ejemplos (primeras 20): ${palabrasUnicas.take(20).mkString("[", ", ", "]")}")
      }
      conMatches.unpersist()
    }

    println("\nLongitud de texto (caracteres):")
    columnas.foreach { c =>
      val longitudes = df.filter(col(c).isNotNull).select(length(col(c).cast("string")).as("len")).cache()
      val stats = longitudes.agg(min("len").as("min"), max("len").as("max"), avg("len").as("media")).collect()(0)
      val mediana = longitudes.stat.approxQuantile("len", Array(0.5), 0.0)(0)
      val media = math.round(stats.getAs[Double]("media") * 10) / 10.0
      println(s"Columna: $c - min: ${stats.getAs[Int]("min")}, max: ${stats.getAs[Int]("max")}, media: $media, mediana: $mediana")
      longitudes.unpersist()
    }

    // Graficas y csv
    val carpetaSalida = "info_data"
    new File(carpetaSalida).mkdirs()

    def csvEscape(valorCrudo: Any): String = {
      val valor = if (valorCrudo == null) "" else valorCrudo.toString
      if (valor.contains(",") || valor.contains("\"") || valor.contains("\n")) {
        "\"" + valor.replace("\"", "\"\"") + "\""
      } else valor
    }

    val tipoDatoPorColumna = df.dtypes.filter(_._1 != "row_index").toMap
    val indicesFaltantesPorColumna = columnas.map { c =>
      if (nulosPorColumna(c) > 0) {
        c -> df.filter(col(c).isNull).select("row_index").collect().map(_.getLong(0)).mkString(" | ")
      } else c -> ""
    }.toMap

    val encabezadoResumen = Seq("Variable", "Tipo de dato", "Valores faltantes", "% faltantes", "Indices con valores faltantes", "Valores unicos", "Valores repetidos", "% filas con encoding sospechoso")
    val filasResumen = columnas.map { c =>
      Seq(c, tipoDatoPorColumna(c), nulosPorColumna(c).toString, (math.round((nulosPorColumna(c).toDouble / n * 100) * 1000) / 1000.0).toString, indicesFaltantesPorColumna(c), nUnicosPorColumna(c).toString, repetidosPorColumna.getOrElse(c, "").toString, pctSospechosoPorColumna(c).toString).map(csvEscape).mkString(",")
    }
    val writerResumen = new PrintWriter(new File(s"$carpetaSalida/tabla_resumen_general.csv"))
    try { writerResumen.println(encabezadoResumen.mkString(",")); filasResumen.foreach(writerResumen.println) } finally writerResumen.close()

    val encabezadoDup = Seq("Filas duplicadas") ++ columnas // df con los indices de hash
    val gruposIndicesStr = grupos.map(_.getAs[Seq[Long]]("indices").mkString(" | "))
    val filasDup = grupos.zip(gruposIndicesStr).map { case (filaGrp, strIndices) =>
      val primerIdx = filaGrp.getAs[Seq[Long]]("indices").head
      val filaReal = df.filter(col("row_index") === primerIdx).collect().head
      (Seq(strIndices) ++ columnas.map(c => filaReal.getAs[Any](c))).map(csvEscape).mkString(",")
    }
    val writerDup = new PrintWriter(new File(s"$carpetaSalida/tabla_duplicados.csv"))
    try { writerDup.println(encabezadoDup.mkString(",")); filasDup.foreach(writerDup.println) } finally writerDup.close()

    def guardarBarChart(titulo: String, ejeY: String, etiquetas: Seq[String], valores: Seq[Number], archivo: String, logY: Boolean = false): Unit = {
      val chart = new CategoryChartBuilder().width(900).height(600).title(titulo).xAxisTitle("Columna").yAxisTitle(ejeY).build()
      chart.getStyler.setLegendVisible(false)
      chart.getStyler.setXAxisLabelRotation(45)
      chart.getStyler.setYAxisLogarithmic(logY)
      if (logY) { chart.getStyler.setYAxisMin(1.0) } // Investigar
      
      chart.addSeries(titulo, etiquetas.asJava, valores.asJava)
      BitmapEncoder.saveBitmap(chart, s"$carpetaSalida/$archivo", BitmapEncoder.BitmapFormat.PNG)
    }

    guardarBarChart("Cardinalidad por columna", "Valores únicos (escala log)", columnas.toSeq, columnas.map(c => nUnicosPorColumna(c): Number).toSeq, "grafica_valores_unicos", logY = true)
    guardarBarChart("Valores faltantes por columna", "% de valores faltantes", columnas.toSeq, columnas.map(c => (nulosPorColumna(c).toDouble / n * 100): Number).toSeq, "grafica_valores_faltantes")
    guardarBarChart("Posibles problemas de encoding por columna", "% de filas sospechosas", columnas.toSeq, columnas.map(c => pctSospechosoPorColumna(c): Number).toSeq, "grafica_encoding_sospechoso")

    Seq("Title", "Review").foreach { c =>
      val longitudesRDD = df.filter(col(c).isNotNull).select(length(col(c).cast("string")).cast("double").as("len")).rdd.map(_.getDouble(0))
      val (bordes, conteos) = longitudesRDD.histogram(50)
      val etiquetas = bordes.sliding(2).map(par => f"${par(0)}%.0f").toSeq
      val chart = new CategoryChartBuilder().width(900).height(600).title(s"Distribución de longitud de texto — $c").xAxisTitle("Longitud (caracteres)").yAxisTitle("Número de filas").build()
      chart.getStyler.setLegendVisible(false)
      chart.getStyler.setXAxisLabelRotation(45)
      chart.getStyler.setAvailableSpaceFill(1.0)
      chart.getStyler.setOverlapped(true)
      chart.addSeries(c, etiquetas.asJava, conteos.map(l => l: Number).toSeq.asJava)
      BitmapEncoder.saveBitmap(chart, s"$carpetaSalida/grafica_longitud_${c.toLowerCase}", BitmapEncoder.BitmapFormat.PNG)
    }

    columnas.foreach { c =>
      val proporcionUnicos = nUnicosPorColumna(c).toDouble / n
      if (proporcionUnicos <= umbralCardinalidad) {
        val conteos = df.filter(col(c).isNotNull).groupBy(c).count().orderBy(desc("count")).collect()
        val etiquetas = conteos.map(_.get(0).toString).toSeq
        val valores = conteos.map(_.getAs[Long]("count"): Number).toSeq
        guardarBarChart(s"Distribución de valores — $c", "Número de filas", etiquetas, valores, s"grafica_distribucion_${c.toLowerCase}")}}

    // Analisis de Distribuciones de Type & Polarity
    val carpetaDistribucion = "info_data/distribucion"

    DistributionAnalysis.analyze(
      df,
      carpetaDistribucion
    )

    // ============================================================
    // BALANCING PIPELINE
    // ============================================================
    println("\n========================================")
    println("   BALANCING PIPELINE")
    println("========================================")

    // Filter nulls in Type and Polarity before balancing
    val dfClean = df.filter(col("Type").isNotNull && col("Polarity").isNotNull)

    // Run undersampling pipeline (default strategy)
    val (trainOriginal, trainBalanced, test) = BalancingMethods.balancePipeline(
      dfClean,
      BalancingMethods.Undersampling,
      "info_data/balance"
    )

    // Also run class weights pipeline for comparison
    val (_, trainWeighted, _) = BalancingMethods.balancePipeline(
      dfClean,
      BalancingMethods.ClassWeights,
      "info_data/balance"
    )

    // Save balanced datasets
    val outputDataPath = "data/balanced"
    new File(outputDataPath).mkdirs()

    println(s"\nSaving balanced datasets to $outputDataPath...")

    trainBalanced
      .drop("row_index", "row_hash")
      .write
      .mode("overwrite")
      .option("header", "true")
      .csv(s"$outputDataPath/train_undersampled")

    trainWeighted
      .drop("row_index", "row_hash")
      .write
      .mode("overwrite")
      .option("header", "true")
      .csv(s"$outputDataPath/train_weighted")

    trainOriginal
      .drop("row_index", "row_hash")
      .write
      .mode("overwrite")
      .option("header", "true")
      .csv(s"$outputDataPath/train_original")

    test
      .drop("row_index", "row_hash")
      .write
      .mode("overwrite")
      .option("header", "true")
      .csv(s"$outputDataPath/test_original")

    println("Balanced datasets saved successfully.")

    spark.stop()
  }
}
