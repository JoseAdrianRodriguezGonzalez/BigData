package analysis

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._
import org.apache.spark.rdd.RDD

import DataDocuments.{Document, NamedEntity}

import com.johnsnowlabs.nlp.base.DocumentAssembler
import com.johnsnowlabs.nlp.annotator.Tokenizer
import com.johnsnowlabs.nlp.annotators.classifier.dl.BertForTokenClassification
import com.johnsnowlabs.nlp.annotator.NerConverter

import org.apache.spark.ml.Pipeline

object NERPipeline {

  /**
   * Recibe un RDD[Document]
   * y devuelve un RDD[NamedEntity].
   */
  def runRDD(
      spark: SparkSession,
      documentRdd: RDD[Document],
      outputDir: String = "info_data/ner"
  ): RDD[NamedEntity] = {

    val reviewsDf =
      spark
        .createDataFrame(
          documentRdd.map(doc =>
            (doc.id, doc.text)
          )
        )
        .toDF(
          "id",
          "Review"
        )

    runDataFrame(
      spark,
      reviewsDf,
      outputDir
    )
  }

  /**
   * Recibe DataFrame y devuelve RDD[NamedEntity].
   */
  def runDataFrame(
      spark: SparkSession,
      reviews: DataFrame,
      outputDir: String = "info_data/ner"
  ): RDD[NamedEntity] = {

    println(
      "\n==== NER Analysis (Spanish BERT) via Pipeline ===="
    )

    new java.io.File(outputDir).mkdirs()

    val inputDf =
      if (reviews.columns.contains("id")) {

        reviews
          .select(
            col("id").as("doc_id"),
            col("Review")
          )
          .na
          .drop()

      } else {

        reviews
          .select(
            monotonically_increasing_id().as("doc_id"),
            col("Review")
          )
          .na
          .drop()
      }

    // Documento
    val documentAssembler =
      new DocumentAssembler()
        .setInputCol("Review")
        .setOutputCol("document")

    // Tokenización
    val tokenizer =
      new Tokenizer()
        .setInputCols("document")
        .setOutputCol("token")

    // Modelo BETO NER
    val tokenClassifier =
      BertForTokenClassification
        .pretrained(
          "bert_token_classifier_spanish_ner",
          "es"
        )
        .setInputCols(
          Array(
            "document",
            "token"
          )
        )
        .setOutputCol("ner")

    // Conversión BIO → entidades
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

    val entitiesDf =
      result
        .select(
          col("doc_id"),
          explode(
            col("entities")
          ).as("entity")
        )
        .select(
          col("doc_id"),
          col("entity.result")
            .as("entity_text"),
          col("entity.metadata")("entity")
            .as("entity_type")
        )

    println(
      "\nPrimeras entidades detectadas:"
    )

    entitiesDf.show(
      50,
      truncate = false
    )

    entitiesDf.write
      .mode("overwrite")
      .option("header", "true")
      .csv(
        s"$outputDir/entities"
      )

    println(
      s"Entidades guardadas en: $outputDir/entities"
    )

    val summary =
      entitiesDf
        .groupBy("entity_type")
        .count()
        .orderBy(
          desc("count")
        )

    println(
      "\nResumen por tipo:"
    )

    summary.show(false)

    summary.write
      .mode("overwrite")
      .option("header", "true")
      .csv(
        s"$outputDir/entity_summary"
      )

    println(
      s"Resumen guardado en: $outputDir/entity_summary"
    )

    // CONVERSIÓN A RDD
    val entitiesRDD =
      entitiesDf.rdd.map { row =>

        NamedEntity(
          documentId =
            row.getAs("doc_id")
            ,

          entityText =
            row.getAs("entity_text")
            ,

          entityType =
            row.getAs("entity_type")
            
        )
      }

    println(
      s"\nTotal de entidades encontradas: ${entitiesRDD.count()}"
    )

    entitiesRDD
  }

  /**
   * Alias para compatibilidad.
   */
  def run(
      spark: SparkSession,
      reviews: DataFrame,
      outputDir: String = "info_data/ner"
  ): RDD[NamedEntity] = {

    runDataFrame(
      spark,
      reviews,
      outputDir
    )
  }
}
