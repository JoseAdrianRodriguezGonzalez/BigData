package replica

import org.apache.spark.sql.SparkSession
import org.apache.spark.SparkContext
import org.apache.spark.SparkConf
import org.apache.spark.ml.classification.LogisticRegressionModel
import org.apache.spark.mllib.util.Loader
import org.apache.spark.ml.classification.MultilayerPerceptronClassificationModel
import DataDocuments.{Document, TfidfDocument, TokenizedDocument, BowDocument, VocabularyData}
import vocabulary.{Vocabulary, BagOfWords, Tfidf}
import preprocessing.{
  BasicTextNormalizer, TextPipeline, BasicTokenizer,
  SpanishStopwordFilter, BasicTokenizerFilter
}

object Terminal{
    case class AppConfig
    (
        dataPath: String = "data/Rest-Mex_2025_test.csv",
        outputPath: String = "info_data",
        labelsPath: String = null,
        binarios: String = "models_rdd/binary",
        fusionPolarity: String = "models_rdd/fusion_polarity",
        fusionType: String = "models_rdd/fusion_type"
    )

    def paseArgs(args: Array[String]): AppConfig = 
    {
        val default = AppConfig()

        args.foldLeft(default){
            (config, arg) => 
                arg.split("=") match {
                    case Array(k, v) => k.toLowerCase match {
                        case "datapath" => config.copy(dataPath = v)
                        case "outputpath" => config.copy(outputPath = v)
                        case "labelspath" => config.copy(labelsPath = v)
                    }
                    case _ => config
            }
        }
    }

    def createSparkSession(appName: String = "Replica-rest-mex"): SparkSession = 
    {
        val conf = new SparkConf()
        .setAppName(appName)
        .setMaster("local[*]")
        .set("spark.sql.shuffle.partitions", "8")
        .set("spark.default.parallelism", "8")
        .set("spark.driver.memory", "16g")
        .set("spark.executor.memory", "16g")

        val spark = SparkSession.builder().config(conf).getOrCreate()

        return spark
    }

    def loadRegLog(sc:SparkContext, path: String = "models_rdd/binary"):LogisticRegressionModel = 
    {
        val model = LogisticRegressionModel.load(path)
        return model
    }

    def loadMLP(sc:SparkContext, path: String = "models_rdd/fusion_polarity"):MultilayerPerceptronClassificationModel = 
        {
        val model = MultilayerPerceptronClassificationModel.load(path)
        return model
    }

    def main(args: Array[String]): Unit = {
        val mapatype = Map(
            0.0 -> "Restaurant",
            1.0 -> "Attractive",
            2.0 -> "Hotel"
        )
        val config = paseArgs(args)
        val spark = createSparkSession()
        val sc = spark.sparkContext
        val pipeline = new TextPipeline(
            new BasicTextNormalizer(), new BasicTokenizer(),
            new SpanishStopwordFilter(), new BasicTokenizerFilter()
        )

        println(s"Data path: ${config.dataPath}")
        println(s"Output path: ${config.outputPath}")
        if(config.labelsPath != null) println(s"Labels path: ${config.labelsPath}")
        else println("No labels path provided.")
        println(s"Binary models path: ${config.binarios}")
        println(s"Fusion polarity model path: ${config.fusionPolarity}")
        println(s"Fusion type model path: ${config.fusionType}")

        //cargar los modelosbinarios
        val binaryModelPolarity1 = loadRegLog(sc, "models_rdd/binary_polarity_1")
        val binaryModelPolarity2 = loadRegLog(sc, "models_rdd/binary_polarity_2")
        val binaryModelPolarity3 = loadRegLog(sc, "models_rdd/binary_polarity_3")
        val binaryModelPolarity4 = loadRegLog(sc, "models_rdd/binary_polarity_4")
        val binaryModelPolarity5 = loadRegLog(sc, "models_rdd/binary_polarity_5")
        val binaryModelTypeAttractive = loadRegLog(sc, "models_rdd/binary_type_Attractive")
        val binaryModelTypeHotel = loadRegLog(sc, "models_rdd/binary_type_Hotel")
        val binaryModelTypeRestaurant = loadRegLog(sc, "models_rdd/binary_type_Restaurant")

        //cargar mlps
        val fusionModelPolarity = loadMLP(sc, "models_rdd/fusion_polarity")
        val fusionModelType = loadMLP(sc, "models_rdd/fusion_type")

        println("=== RDD Pipeline Started ===")
        
        // ============ 1. LOAD DATA ============
        println("=== 1. Loading data ===")
        val reviews = spark.read
        .option("header", "true").option("inferSchema", "true")
        .option("multiLine", "true").option("escape", "\"")
        .csv(config.dataPath)

        val documents = reviews.rdd.zipWithIndex().map { 
            case (row, idx) =>
            Document(
                id = idx,
                title = row.getAs[String]("Title"),
                text = row.getAs[String]("Review"),
                polarity = 0.0,
                town = "",
                region = "",
                documentType = ""
            )
        }.cache()
        println("MODELOS CARGADOS CORRECTAMENTE")

        //se espera cargar el vocabulario preeviamente hecho para poder hacer la representacion vectorial de los documentos
        val auxrow = spark.read.option("multiline", true).json("models_rdd/vocab/vocab.json").first()
        val auxmapLong = auxrow.getValuesMap[Long](auxrow.schema.fieldNames)
        val auxmap: Map[String, Int] = auxmapLong.map { case (k, v) => (k, v.toInt) }
        val idtotoken = auxmap.map(_.swap)
        val vocab:DataDocuments.VocabularyData = VocabularyData(auxmap, idtotoken)
        val vocabSize = vocab.tokenToId.size

        import org.apache.spark.sql.functions._
        import spark.implicits._

        val rawText = spark.read.textFile("models_rdd/vocab/idf.json")
        val fixedText = rawText.map(line => line.replaceAll("(?m)(\\b\\d+\\b)\\s*:", "\"$1\":"))

        
        val df = spark.read.option("multiline", true).json(fixedText)

        
        val row = df.first()
        val stringMap = row.getValuesMap[Double](row.schema.fieldNames)
        val idf: Map[Int, Double] = stringMap.map {
            case (k, v) =>
                k.toInt -> v
        }


        val tokenizedDocuments = documents.map(pipeline.process).cache()
        val bagOfWordsDocuments = BagOfWords.build(tokenizedDocuments, vocab)
        val tfidfDocuments = Tfidf.applyIDF(bagOfWordsDocuments, idf)

        //se separa tfidfDocuments en dos rdds, en un rdd de [long, weights]
        val tfidfRDD = tfidfDocuments.map{
            tfidf => 
                val tfidfSorted = tfidf.weights.toSeq.sortBy(_._1)
                val keys = tfidfSorted.map(_._1).toArray
                val values = tfidfSorted.map(_._2).toArray
                val features = org.apache.spark.ml.linalg.Vectors.sparse(vocabSize, keys, values)

                (tfidf.id, features)
            }.cache()

        //se mandara a los modelos binarios y se obtendra la probabilidad de cada clase, para despues fusionarlas y obtener la prediccion
        val meta_features = tfidfRDD.map{
            case (id, features) =>
                val probPolarity1 = binaryModelPolarity1.predict(features)
                val probPolarity2 = binaryModelPolarity2.predict(features)
                val probPolarity3 = binaryModelPolarity3.predict(features)
                val probPolarity4 = binaryModelPolarity4.predict(features)
                val probPolarity5 = binaryModelPolarity5.predict(features)
                val probTypeAttractive = binaryModelTypeAttractive.predict(features)
                val probTypeHotel = binaryModelTypeHotel.predict(features)
                val probTypeRestaurant = binaryModelTypeRestaurant.predict(features)
                //especificamente en ese orden, ya que asi fueron las entradas de las redes neuronales, y asi se espera que esten en el mismo orden para la prediccion final
                (id, org.apache.spark.ml.linalg.Vectors.dense(probPolarity1, probPolarity2, probPolarity3, probPolarity4, probPolarity5, probTypeAttractive, probTypeHotel, probTypeRestaurant))
        }.cache()

        val finalPredictions = meta_features.map{
            case (id, features) =>
                val predPolarity = fusionModelPolarity.predict(features)
                val predType = fusionModelType.predict(features)
                (id, predPolarity + 1, mapatype(predType))
        }.sortBy(_._1).cache()

        val df_new = finalPredictions.toDF("id", "predPolarity", "predType")

        df_new.coalesce(1)
        .write
        .option("header", "true")
        .mode("overwrite")
        .csv(config.outputPath + "/ADRIAN")
        //si se nos provee de labels ya mas tarde:
        if(config.labelsPath != null) {
            val labels = spark.read
            .option("header", "true").option("inferSchema", "true")
            .option("multiLine", "true").option("escape", "\"")
            .csv(config.labelsPath)



            
        }

        spark.stop()
        println("=== RDD Pipeline Finished ===")

    }
}