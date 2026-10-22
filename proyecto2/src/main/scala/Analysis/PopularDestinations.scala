package analysis

import org.apache.spark.sql.DataFrame
import org.apache.spark.sql.functions._
import java.io.PrintWriter
import java.io.File

object PopularDestinations {
    
    def ejecutar(df: DataFrame): Unit = {

        try {
            // Contar la cantidad de reseñas totales
            val totalResenas = df.count()

            println("\n=== Cantidad del total de reseñas ===")
            println(s"Total: $totalResenas")

            // Destinos unicos y sus cantidades
            val destinosPopulares = df
                .filter(col("Town").isNotNull)
                .withColumn("Town", trim(col("Town")))
                .filter(col("Town") =!= "")
                .groupBy("Town")
                .agg(count("*").alias("Cantidad_Reseñas"))
                .orderBy(desc("Cantidad_Reseñas"))

            // Los 10 destinos mas populares
            println("\n=== Los 10 destinos mas populares ===")

            destinosPopulares
                .limit(10)
                .show(10, false)

            // Crear carpeta de resultados
            val dir = new File("info_data/popular_destinations")

            if (!dir.exists()) {
                dir.mkdirs()
            }

            // Se guarda el csv
            val archivo = new File(
                dir,
                "popular_destinations.csv"
            )

            val pw = new PrintWriter(
                archivo,
                "UTF-8"
            )

            try {
                // Encabezados
                pw.println("Town,Cantidad_Resenias")

                // Guardar resultados
                destinosPopulares.collect().foreach { row =>
                    val town = row.getString(0)
                    val cantidad = row.getLong(1)

                    pw.println(s"$town,$cantidad")
                }
            }
            
            finally {
                pw.close()
            }

            // Destino final
            println("\n=== Analizis terminado ===")
            println("Resultados guardados exitosamente en:")
            println("info_data/popular_destinations/popular_destinations.csv")
        }
        
        catch {
            case e: Exception =>
                println("\n[ERROR]: Ocurrió un fallo durante el análisis de destinos.")
                println(e.getMessage)
        }
    }
}
