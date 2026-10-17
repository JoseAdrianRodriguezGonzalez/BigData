package analysis

import org.apache.spark.sql.{DataFrame, SparkSession, Row}
import org.apache.spark.sql.functions._
import org.apache.spark.rdd.RDD
import org.apache.spark.sql.types.StructType

import DataDocuments.{Document, NamedEntity}

import com.johnsnowlabs.nlp.base.DocumentAssembler
import com.johnsnowlabs.nlp.annotator.Tokenizer
import com.johnsnowlabs.nlp.annotators.classifier.dl.BertForTokenClassification
import com.johnsnowlabs.nlp.annotator.NerConverter

import org.apache.spark.ml.Pipeline

object NERPipeline {

  // Método adaptado para recibir un RDD[Document] o RDD[Row] y convertirlo internamente para Spark NLP
  def runRDD(
      spark: SparkSession,
      documentRdd: RDD[Document],
      outputDir: String = "info_data/ner"
  ): Seq[NamedEntity] = {
    // Convertimos el RDD de documentos a DataFrame para que Spark NLP pueda procesarlo mediante anotadores
    val reviewsDf = spark.createDataFrame(documentRdd.map(doc => (doc.id, doc.text))).toDF("id", "Review")
    runDataFrame(spark, reviewsDf, outputDir)
  }

  // Sobrecarga operando directamente con DataFrame (para mantener compatibilidad absoluta)
  def runDataFrame(
      spark: SparkSession,
      reviews: DataFrame,
      outputDir: String = "info_data/ner"
  ): Seq[NamedEntity] = {

    println("\n==== NER Analysis (Spanish BERT) via Pipeline ====")

    import spark.implicits._

    new java.io.File(outputDir).mkdirs()

    // Verificamos si ya cuenta con una columna ID o la normalizamos a doc_id
    val inputDf = if (reviews.columns.contains("id")) {
      reviews
        .select(
          col("id").as("doc_id"),
          col("Review")
        )
        .na.drop()
    } else {
      reviews
        .select(
          monotonically_increasing_id().as("doc_id"),
          col("Review")
        )
        .na.drop()
    }

    // 1. Documento
    val documentAssembler =
      new DocumentAssembler()
        .setInputCol("Review")
        .setOutputCol("document")

    // 2. Tokenización
    val tokenizer =
      new Tokenizer()
        .setInputCols("document")
        .setOutputCol("token")

    // 3. Clasificador de tokens con BERT en Español (BETO NER)
    val tokenClassifier =
      BertForTokenClassification
        .pretrained("bert_token_classifier_spanish_ner", "es")
        .setInputCols(Array("document", "token"))
        .setOutputCol("ner")

    // 4. Conversión BIO -> Entidades estándar (LOC, PER, ORG, etc.)
    val nerConverter =
      new NerConverter()
        .setInputCols(
          Array(
            "document",
            "token",
            "ner"
          )
        )
        .setOutputCol("entities")

    // 5. Ensamblaje del Pipeline
    val pipeline =
      new Pipeline()
        .setStages(
          Array(
            documentAssembler,
            tokenizer,
            tokenClassifier,
            nerConverter
          )
        )

    val model =
      pipeline.fit(inputDf)

    val result =
      model.transform(inputDf)

    val entities =
      result
        .select(
          col("doc_id"),
          explode(col("entities")).as("entity")
        )
        .select(
          col("doc_id"),
          col("entity.result").as("entity_text"),
          col("entity.metadata")("entity").as("entity_type")
        )

    println("\nPrimeras entidades detectadas:")

    entities.show(
      50,
      truncate = false
    )

    entities
      .coalesce(1)
      .write
      .mode("overwrite")
      .option("header", "true")
      .csv(
        s"$outputDir/entities"
      )

    println(
      s"Entidades guardadas en: $outputDir/entities"
    )

    val summary =
      entities
        .groupBy("entity_type")
        .count()
        .orderBy(desc("count"))

    println("\nResumen por tipo:")

    summary.show(false)

    summary
      .coalesce(1)
      .write
      .mode("overwrite")
      .option("header", "true")
      .csv(
        s"$outputDir/entity_summary"
      )

    println(
      s"Resumen guardado en: $outputDir/entity_summary"
    )

    val entitiesCollected =
      entities
        .collect()
        .map { row =>
          NamedEntity(
            documentId = row.getAs("doc_id"),
            entityText = row.getAs("entity_text"),
            entityType = row.getAs("entity_type")
          )
        }
        .toSeq

    println(
      s"\nTotal de entidades encontradas: ${entitiesCollected.size}"
    )

    entitiesCollected
  }

  // Método auxiliar legacy para mantener compatibilidad si se llamaba directamente a `run`
  def run(
      spark: SparkSession,
      reviews: DataFrame,
      outputDir: String = "info_data/ner"
  ): Seq[NamedEntity] = {
    runDataFrame(spark, reviews, outputDir)
  }
}