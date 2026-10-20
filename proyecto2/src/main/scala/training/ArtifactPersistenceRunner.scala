package training
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.rdd.RDD
import org.apache.spark.mllib.linalg.Vector
import org.apache.spark.ml.linalg.Vectors
import org.apache.spark.ml.classification._
import org.apache.spark.ml.feature.{StandardScaler, StandardScalerModel}
import ml.{Models, Evaluator}
import features.selection.TargetVariable
import features.FeatureEngineeringRunner
import DataDocuments.Document
import inference.{ModelStore, MetaConfig}
import java.io.File

object ArtifactPersistenceRunner {
  case class ModelInputRow(
      id: Long,
      label: Double,
      features: org.apache.spark.ml.linalg.Vector,
      class_weight: Double
  )

  case class MetaRow(
      id: Long,
      label: Double,
      features: org.apache.spark.ml.linalg.Vector,
      class_weight: Double
  )

  //Modelos Base (LR, SVC, NB, RF)
  val BaseModels = Seq(
    "LogisticRegression",
    "LinearSVC",
    "NaiveBayes",
    "RandomForest_Weighted"
  )

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder()
      .appName("ArtifactPersistenceRunner_Fast")
      .master("local[*]")
      .config("spark.driver.memory", "16g")
      .config("spark.driver.maxResultSize", "4g")
      .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")
    println("PERSISTENCIA NATIVA DE ARTEFACTOS Y ENSAMBLE")

    val startTime = System.currentTimeMillis()

    try {
      val targets = Seq(
        (TargetVariable.Polarity, "Polarity", 5),
        (TargetVariable.DocumentType, "Type", 3)
      )

      // 0. Ajustar y persistir Meta-Modelos de Propuesta 1 (usando las 4 predicciones base OOF de Val)
      println("\nAjustando y Guardando Meta-Escaladores y Meta-Modelos (4 Modelos Base)")
      val predDir = new File("info_data/training_results/predictions")

      for ((target, targetName, numClasses) <- targets) {
        val metaScalerPath = s"meta_models/${targetName}_meta_scaler.bin"
        val metaModelPath = s"meta_models/${targetName}_meta_model.bin"
        val metaConfigPath = s"meta_models/${targetName}_meta_config.bin"

        println(s"Ajustando meta-modelo para $targetName sobre 4 modelos base")
        val modelRdds: Seq[RDD[(Long, (Int, Double, Array[Double]))]] = BaseModels.zipWithIndex.map { case (modelName, idx) =>
          val f = new File(predDir, s"${targetName}_${modelName}_val_predictions.csv")
          require(f.exists(), s"Predicción OOF requerida no existe: ${f.getPath}")
          spark.sparkContext.textFile(f.getPath).filter(!_.startsWith("id,")).map { line =>
            val parts = line.split(",", 4)
            val id = parts(0).toLong
            val label = parts(1).toDouble
            val values = parts(3).split(";").map(_.toDouble)
            (id, (idx, label, values))
          }
        }

        val unionRdd = spark.sparkContext.union(modelRdds)
        val valItems = unionRdd.groupByKey().map { case (id, iter) =>
          val seq = iter.toSeq.sortBy(_._1)
          val label = seq.head._2
          val concatenated = seq.flatMap(_._3).toArray
          val metaVec = Vectors.dense(concatenated)
          (id, label, metaVec)
        }.cache()

        val allValCounts = valItems.map(_._2).countByValue()
        val allValTotal = allValCounts.values.sum.toDouble
        val allValWeights = (0 until numClasses).map { c =>
          val cnt = allValCounts.getOrElse(c.toDouble, 1L).toDouble
          c.toDouble -> (allValTotal / (numClasses * cnt))
        }.toMap

        val bWeights = spark.sparkContext.broadcast(allValWeights)
        val fullValDf = spark.createDataFrame(
          valItems.map { case (id, label, metaVec) =>
            MetaRow(id, label, metaVec, bWeights.value(label))
          }
        ).cache()

        val fullScaler = new StandardScaler()
          .setInputCol("features")
          .setOutputCol("scaledFeatures")
          .setWithMean(true)
          .setWithStd(true)

        val fullScalerModel = fullScaler.fit(fullValDf)
        ModelStore.save(fullScalerModel, metaScalerPath)

        val fullValScaledDf = fullScalerModel.transform(fullValDf)
          .drop("features")
          .withColumnRenamed("scaledFeatures", "features")
          .cache()

        if (targetName == "Polarity") {
          println("Ajustando Meta_LR_reg0.1 para Polarity")
          val cfg = Models.ModelConfig(
            classifierType = Models.LogisticRegression,
            regParam = 0.1,
            elasticNetParam = 0.0,
            weightCol = Some("class_weight")
          )
          val metaEstimator = Models.buildLogisticRegression(cfg)
          val metaModel = metaEstimator.fit(fullValScaledDf)
          ModelStore.save(metaModel, metaModelPath)

          val metaConfig = MetaConfig(
            target = "Polarity",
            method = "Meta_LR_reg0.1",
            useWeights = true,
            weights = Array(0.35, 0.5, 0.7, 1.0, 1.4),
            numClasses = 5
          )
          ModelStore.save(metaConfig, metaConfigPath)
        } else {
          println("Ajustando Meta_LR_reg0.01 para Type")
          val cfg = Models.ModelConfig(
            classifierType = Models.LogisticRegression,
            regParam = 0.01,
            elasticNetParam = 0.0,
            weightCol = None
          )
          val metaEstimator = Models.buildLogisticRegression(cfg)
          val metaModel = metaEstimator.fit(fullValScaledDf)
          ModelStore.save(metaModel, metaModelPath)

          val metaConfig = MetaConfig(
            target = "Type",
            method = "Meta_LR_reg0.01",
            useWeights = false,
            weights = Array(1.0, 1.0, 1.0),
            numClasses = 3
          )
          ModelStore.save(metaConfig, metaConfigPath)
        }

        fullValDf.unpersist()
        fullValScaledDf.unpersist()
        valItems.unpersist()
      }

      //Cargar datos de entrenamiento
      val datasetPath = FeatureEngineeringRunner.resolveDatasetPath()
      val dfRaw = spark.read
        .option("header", "true")
        .option("inferSchema", "true")
        .option("multiLine", "true")
        .option("escape", "\"")
        .csv(datasetPath)

      val (rddWithId, schemaWithId) = FeatureEngineeringRunner.ensureDeterministicIdRDD(dfRaw.rdd, dfRaw.schema, spark)
      val (validDocsRDD, _, _, _) = DataPartitioning.parseAndFilterUniverse(rddWithId, schemaWithId)
      val (trainDocs, valDocs, testDocs) = DataPartitioning.stratifiedSplit702010(validDocsRDD, seed = 42L)
      println(s"Particiones -> Train: ${trainDocs.count()} | Val: ${valDocs.count()} | Test: ${testDocs.count()}")

      //Preprocesadores Numéricos
      val numScaler = if (ModelStore.exists("preprocessors/num_scaler.bin")) {
        println("[Cache] Cargando escalador numérico desde models/preprocessors/num_scaler.bin")
        ModelStore.load[FeaturePipelines.ScaleModel]("preprocessors/num_scaler.bin")
      } else {
        println("[1/5] Ajustando escalador numérico...")
        val tr = FeaturePipelines.extractNumericalFeatures(trainDocs).cache()
        val m = FeaturePipelines.ScaleModel.fit(tr)
        ModelStore.save(m, "preprocessors/num_scaler.bin")
        tr.unpersist()
        m
      }
      val trainNumRaw = FeaturePipelines.extractNumericalFeatures(trainDocs).cache()
      val trainNum = numScaler.transformRDD(trainNumRaw).cache()

      //Preprocesadores de Sentimiento
      val sentScaler = if (ModelStore.exists("preprocessors/sent_scaler.bin")) {
        println("[Cache] Cargando escalador de sentimiento desde models/preprocessors/sent_scaler.bin")
        ModelStore.load[FeaturePipelines.ScaleModel]("preprocessors/sent_scaler.bin")
      } else {
        println("[2/5] Ajustando escalador de sentimiento...")
        val tr = FeaturePipelines.extractSentimentFeatures(trainDocs).cache()
        val m = FeaturePipelines.ScaleModel.fit(tr)
        ModelStore.save(m, "preprocessors/sent_scaler.bin")
        tr.unpersist()
        m
      }
      val trainSentRaw = FeaturePipelines.extractSentimentFeatures(trainDocs).cache()
      val trainSent = sentScaler.transformRDD(trainSentRaw).cache()

      //TF-IDF Unigramas
      val uniModel = if (ModelStore.exists("preprocessors/uni_model.bin")) {
        println("[Cache] Cargando modelo TF-IDF Unigramas desde models/preprocessors/uni_model.bin")
        ModelStore.load[FeaturePipelines.SublinearTfIdfModel]("preprocessors/uni_model.bin")
      } else {
        println("[3/5] Ajustando modelo TF-IDF Unigramas...")
        val tokens = FeaturePipelines.tokenizeUnigrams(trainDocs).cache()
        val m = FeaturePipelines.SublinearTfIdfModel.fit(tokens, minFrequency = 5L)
        ModelStore.save(m, "preprocessors/uni_model.bin")
        tokens.unpersist()
        m
      }
      val trainUniTokens = FeaturePipelines.tokenizeUnigrams(trainDocs).cache()
      val trainUniTfidf = uniModel.computeTfidfRDD(trainUniTokens).cache()
      val trainUniBinary = uniModel.computeBinaryRDD(trainUniTokens).cache()

      //TF-IDF Bigramas
      val biModel = if (ModelStore.exists("preprocessors/bi_model.bin")) {
        println("[Cache] Cargando modelo TF-IDF Bigramas desde models/preprocessors/bi_model.bin")
        ModelStore.load[FeaturePipelines.SublinearTfIdfModel]("preprocessors/bi_model.bin")
      } else {
        println("[4/5] Ajustando modelo TF-IDF Bigramas...")
        val tokens = FeaturePipelines.tokenizeBigrams(trainDocs).cache()
        val m = FeaturePipelines.SublinearTfIdfModel.fit(tokens, minFrequency = 5L)
        ModelStore.save(m, "preprocessors/bi_model.bin")
        tokens.unpersist()
        m
      }
      val trainBiTokens = FeaturePipelines.tokenizeBigrams(trainDocs).cache()
      val trainBiTfidf = biModel.computeTfidfRDD(trainBiTokens).cache()
      val trainBiBinary = biModel.computeBinaryRDD(trainBiTokens).cache()

      def toDf(rdd: RDD[(Long, Double, Vector)], weights: Map[Double, Double]): DataFrame = {
        val bWeights = spark.sparkContext.broadcast(weights)
        spark.createDataFrame(
          rdd.map { case (id, label, vec) =>
            ModelInputRow(id, label, vec.asML, bWeights.value.getOrElse(label, 1.0))
          }
        ).cache()
      }

      for ((target, targetName, numClasses) <- targets) {
        println(s"ENTRENANDO Y PERSISTIENDO MODELOS BASE RÁPIDOS PARA TARGET: $targetName")

        // Selectores Chi-cuadrada
        val chiUni = if (ModelStore.exists(s"preprocessors/${targetName}_chi_uni.bin")) {
          println(s"[Cache] Cargando Chi-cuadrada Unigramas para $targetName...")
          ModelStore.load[features.selection.FeatureSelectionModel](s"preprocessors/${targetName}_chi_uni.bin")
        } else {
          println(s"Ajustando Chi-cuadrada Unigramas (K=2000) para $targetName...")
          val m = FeaturePipelines.fitChiSquareSelector(trainUniBinary, trainDocs, target, uniModel.vocabData, 2000)
          ModelStore.save(m, s"preprocessors/${targetName}_chi_uni.bin")
          m
        }
        val trUni = FeaturePipelines.applySelection(trainUniTfidf, chiUni).cache()

        val chiBi = if (ModelStore.exists(s"preprocessors/${targetName}_chi_bi.bin")) {
          println(s"[Cache] Cargando Chi-cuadrada Bigramas para $targetName...")
          ModelStore.load[features.selection.FeatureSelectionModel](s"preprocessors/${targetName}_chi_bi.bin")
        } else {
          println(s"Ajustando Chi-cuadrada Bigramas (K=2000) para $targetName...")
          val m = FeaturePipelines.fitChiSquareSelector(trainBiBinary, trainDocs, target, biModel.vocabData, 2000)
          ModelStore.save(m, s"preprocessors/${targetName}_chi_bi.bin")
          m
        }
        val trBi = FeaturePipelines.applySelection(trainBiTfidf, chiBi).cache()

        // Ensamblado del dataset
        val dummyVal = spark.sparkContext.emptyRDD[(Long, Vector)]
        val dummyTest = spark.sparkContext.emptyRDD[(Long, Vector)]
        val assembler = new DatasetAssembler(
          familiesData = Map(
            FeatureFamily.Numerical -> PartitionFeatureData(trainNum, dummyVal, dummyTest, 19),
            FeatureFamily.Sentiment -> PartitionFeatureData(trainSent, dummyVal, dummyTest, 15),
            FeatureFamily.Unigrams -> PartitionFeatureData(trUni, dummyVal, dummyTest, chiUni.outputDimension),
            FeatureFamily.Bigrams -> PartitionFeatureData(trBi, dummyVal, dummyTest, chiBi.outputDimension)
          ),
          trainDocs = trainDocs,
          valDocs = valDocs,
          testDocs = testDocs
        )

        val noNegFamilies: Set[FeatureFamily] = Set(FeatureFamily.Numerical, FeatureFamily.Unigrams, FeatureFamily.Bigrams)
        val dsAll = assembler.assemble(target, FeatureFamily.All)
        val dsNoNeg = assembler.assemble(target, noNegFamilies)
        val dimAll = dsAll.dimension

        val trainAllDf = toDf(dsAll.train, dsAll.classWeights)
        val trainNoNegDf = toDf(dsNoNeg.train, dsNoNeg.classWeights)

        //LogisticRegression
        val lrPath = s"base_models/${targetName}_LogisticRegression.bin"
        if (ModelStore.exists(lrPath)) {
          println(s"[Cache] $lrPath ya existe.")
        } else {
          val (lrReg, lrEn) = if (target == TargetVariable.Polarity) (0.1, 0.0) else (0.01, 0.0)
          println(s"Entrenando y guardando LogisticRegression ($targetName, regParam=$lrReg)...")
          val lrCfg = Models.ModelConfig(
            classifierType = Models.LogisticRegression,
            regParam = lrReg,
            elasticNetParam = lrEn,
            weightCol = Some("class_weight")
          )
          val lrEstimator = Models.buildLogisticRegression(lrCfg)
          val lrModel = lrEstimator.fit(trainAllDf)
          ModelStore.save(lrModel, lrPath)
        }

        //LinearSVC
        val svcPath = s"base_models/${targetName}_LinearSVC.bin"
        if (ModelStore.exists(svcPath)) {
          println(s"[Cache] $svcPath ya existe.")
        } else {
          println(s"Entrenando y guardando LinearSVC ($targetName, svcRegParam=0.01)...")
          val svcCfg = Models.ModelConfig(
            classifierType = Models.LinearSVC,
            svcRegParam = 0.01,
            weightCol = Some("class_weight")
          )
          val svcEstimator = Models.buildOneVsRest(svcCfg, dimAll)
          svcCfg.weightCol.foreach(svcEstimator.setWeightCol)
          val svcModel = svcEstimator.fit(trainAllDf)
          ModelStore.save(svcModel, svcPath)
        }

        //NaiveBayes
        val nbPath = s"base_models/${targetName}_NaiveBayes.bin"
        if (ModelStore.exists(nbPath)) {
          println(s"[Cache] $nbPath ya existe.")
        } else {
          val nbSm = if (target == TargetVariable.Polarity) 10.0 else 0.1
          println(s"Entrenando y guardando NaiveBayes ($targetName, nbSmoothing=$nbSm)...")
          val nbCfg = Models.ModelConfig(
            classifierType = Models.NaiveBayes,
            nbSmoothing = nbSm,
            weightCol = None
          )
          val nbEstimator = Models.buildNaiveBayes(nbCfg)
          val nbModel = nbEstimator.fit(trainNoNegDf)
          ModelStore.save(nbModel, nbPath)
        }

        //RandomForest
        val rfPath = s"base_models/${targetName}_RandomForest_Weighted.bin"
        if (ModelStore.exists(rfPath)) {
          println(s"[Cache] $rfPath ya existe.")
        } else {
          println(s"Entrenando y guardando RandomForest_Weighted ($targetName, 100 árboles)...")
          val rfCfg = Models.ModelConfig(
            classifierType = Models.RandomForest,
            rfNumTrees = 100,
            rfMaxDepth = 10,
            weightCol = Some("class_weight")
          )
          val rfEstimator = Models.buildRandomForest(rfCfg)
          rfEstimator.setWeightCol("class_weight")
          val rfModel = rfEstimator.fit(trainAllDf)
          ModelStore.save(rfModel, rfPath)
        }

        trainAllDf.unpersist()
        trainNoNegDf.unpersist()
        trUni.unpersist()
        trBi.unpersist()
      }

      val totalElapsed = (System.currentTimeMillis() - startTime) / 1000.0
      println(f"\nTODOS LOS ARTEFACTOS RÁPIDOS GUARDADOS EXITOSAMENTE EN ${totalElapsed}%.1f s.")
    } finally {
      spark.stop()
    }
  }
}
