package replica

import org.apache.spark.rdd.RDD
import org.apache.spark.SparkContext
import org.apache.spark.sql.SparkSession
import DataDocuments.{Document, VocabularyData}
import java.io.{PrintWriter, File, ObjectOutputStream, FileOutputStream}
import scala.reflect.ClassTag

/**
 * Pre-MLP Artifacts Manager.
 * Saves and loads all pre-MLP pipeline artifacts for reproducible fine-tuning.
 */
object PreMLPArtifacts {

  case class MetaFeatureArtifact(
      documentId: Long,
      features: Array[Double],
      label: String
  )

  case class SplitAssignment(
      docId: Long,
      split: String  // "train", "val", "test"
  )

  case class Manifest(
      version: String = "1.0",
      seed: Long,
      sampleFraction: Double,
      oofFolds: Int,
      trainCount: Long,
      valCount: Long,
      testCount: Long,
      vocabSize: Int,
      idfSize: Int,
      timestamp: Long = System.currentTimeMillis(),
      polarityClassCounts: Map[Int, Long] = Map.empty,
      typeClassCounts: Map[String, Long] = Map.empty
  )

  private def deleteRecursively(file: File): Unit = {
    if (file.isDirectory) {
      file.listFiles.foreach(deleteRecursively)
    }
    file.delete()
  }
  
  /**
   * Save all pre-MLP artifacts to disk.
   */
  def save(
      config: PipelineConfig,
      oofMetaPolarity: RDD[RDMMetaFeatures],
      oofMetaType: RDD[RDMMetaFeatures],
      valMetaPolarity: RDD[RDMMetaFeatures],
      valMetaType: RDD[RDMMetaFeatures],
      testMetaPolarity: RDD[RDMMetaFeatures],
      testMetaType: RDD[RDMMetaFeatures],
      trainDocs: RDD[Document],
      valDocs: RDD[Document],
      testDocs: RDD[Document],
      vocab: VocabularyData,
      idf: Map[Int, Double],
      typeLabelIndexerLabels: Array[String]
  )(implicit sc: SparkContext, spark: SparkSession): Unit = {

    val outputPath = s"${config.modelOutputPath}/meta"
    val outputDir = new File(outputPath)
    // Delete existing directory if it exists
    if (outputDir.exists()) {
      deleteRecursively(outputDir)
    }
    outputDir.mkdirs()

    println(s"\n=== Saving pre-MLP artifacts to $outputPath ===")

    // 1. Save OOF meta-features (train)
    println("  Saving OOF meta-features...")
    saveMetaFeatures(oofMetaPolarity, s"$outputPath/oof_polarity")
    saveMetaFeatures(oofMetaType, s"$outputPath/oof_type")

    // 2. Save validation meta-features
    println("  Saving validation meta-features...")
    saveMetaFeatures(valMetaPolarity, s"$outputPath/val_polarity")
    saveMetaFeatures(valMetaType, s"$outputPath/val_type")

    // 3. Save test meta-features
    println("  Saving test meta-features...")
    saveMetaFeatures(testMetaPolarity, s"$outputPath/test_polarity")
    saveMetaFeatures(testMetaType, s"$outputPath/test_type")

    // 4. Save split assignment
    println("  Saving split assignment...")
    val splitAssignment = trainDocs.map(d => SplitAssignment(d.id, "train"))
      .union(valDocs.map(d => SplitAssignment(d.id, "val")))
      .union(testDocs.map(d => SplitAssignment(d.id, "test")))
    splitAssignment.saveAsObjectFile(s"$outputPath/split_assignment")

    // 5. Save test document IDs
    println("  Saving test document IDs...")
    val testDocIds = testDocs.map(_.id).collect().sorted
    val testDocIdsWriter = new PrintWriter(new File(s"$outputPath/test_doc_ids.json"))
    try {
      testDocIdsWriter.println(testDocIds.mkString("[", ",", "]"))
    } finally testDocIdsWriter.close()

    // 6. Save vocabulary and IDF (already saved by RDDPipeline, but save again for completeness)
    println("  Saving vocabulary and IDF...")
    saveVocabAndIDF(vocab, idf, outputPath)

    // 7. Save Type StringIndexer labels
    println("  Saving Type label indexer labels...")
    val labelsWriter = new PrintWriter(new File(s"$outputPath/type_labels.json"))
    try {
      labelsWriter.println(typeLabelIndexerLabels.mkString("[\"", "\",\"", "\"]"))
    } finally labelsWriter.close()

    // 8. Save manifest
    println("  Saving manifest...")
    val polarityClassCounts = trainDocs.map(d => (d.polarity.toInt, 1L)).reduceByKey(_ + _).collectAsMap().toMap
    val typeClassCounts = trainDocs.map(d => (d.documentType, 1L)).reduceByKey(_ + _).collectAsMap().toMap
    val manifest = Manifest(
      seed = config.splitSeed,
      sampleFraction = config.sampleFraction,
      oofFolds = config.oofFolds,
      trainCount = trainDocs.count(),
      valCount = valDocs.count(),
      testCount = testDocs.count(),
      vocabSize = vocab.tokenToId.size,
      idfSize = idf.size,
      polarityClassCounts = polarityClassCounts,
      typeClassCounts = typeClassCounts
    )
    saveManifest(manifest, s"$outputPath/manifest.json")

    println("  All pre-MLP artifacts saved successfully")
  }

  private def saveMetaFeatures(
      metaFeatures: RDD[RDMMetaFeatures],
      path: String
  )(implicit sc: SparkContext): Unit = {
    // Convert to simple case class for serialization
    val artifacts = metaFeatures.map { mf =>
      MetaFeatureArtifact(mf.documentId, mf.features.toArray, mf.label)
    }
    artifacts.saveAsObjectFile(path)
  }

  private def saveVocabAndIDF(
      vocab: VocabularyData,
      idf: Map[Int, Double],
      outputPath: String
  ): Unit = {
    val vocabPath = s"$outputPath/vocab"
    new File(vocabPath).mkdirs()

    // Save vocabulary as JSON
    val vocabJson = vocab.tokenToId.map { case (k, v) => "\"" + k + "\":" + v }.mkString("{", ",", "}")
    val vocabWriter = new PrintWriter(new File(s"$vocabPath/vocab.json"))
    try vocabWriter.println(vocabJson) finally vocabWriter.close()

    // Save IDF as JSON
    val idfJson = idf.map { case (k, v) => k + ":" + v }.mkString("{", ",", "}")
    val idfWriter = new PrintWriter(new File(s"$vocabPath/idf.json"))
    try idfWriter.println(idfJson) finally idfWriter.close()

    // Save metadata
    val metaWriter = new PrintWriter(new File(s"$vocabPath/meta.json"))
    try metaWriter.println("{\"vocabSize\":" + vocab.tokenToId.size + ",\"idfSize\":" + idf.size + "}") finally metaWriter.close()
  }

  private def saveManifest(manifest: Manifest, path: String): Unit = {
    val writer = new PrintWriter(new File(path))
    try {
      val polarityJson = manifest.polarityClassCounts.map { case (k, v) => "\"" + k + "\":" + v }.mkString("{", ",", "}")
      val typeJson = manifest.typeClassCounts.map { case (k, v) => "\"" + k + "\":" + v }.mkString("{", ",", "}")
      val json = "{\n" +
        s"""  "version": "${manifest.version}",\n""" +
        s"""  "seed": ${manifest.seed},\n""" +
        s"""  "sampleFraction": ${manifest.sampleFraction},\n""" +
        s"""  "oofFolds": ${manifest.oofFolds},\n""" +
        s"""  "trainCount": ${manifest.trainCount},\n""" +
        s"""  "valCount": ${manifest.valCount},\n""" +
        s"""  "testCount": ${manifest.testCount},\n""" +
        s"""  "vocabSize": ${manifest.vocabSize},\n""" +
        s"""  "idfSize": ${manifest.idfSize},\n""" +
        s"""  "timestamp": ${manifest.timestamp},\n""" +
        s"""  "polarityClassCounts": $polarityJson,\n""" +
        s"""  "typeClassCounts": $typeJson\n""" +
        "}"
      writer.println(json)
    } finally writer.close()
  }

  /**
   * Load all pre-MLP artifacts from disk.
   */
  def load(config: PipelineConfig)(implicit sc: SparkContext, spark: SparkSession): PreMLPArtifactsLoaded = {
    val outputPath = s"${config.modelOutputPath}/meta"

    println(s"\n=== Loading pre-MLP artifacts from $outputPath ===")

    // Load meta-features
    val oofMetaPolarity = loadMetaFeatures(s"$outputPath/oof_polarity")
    val oofMetaType = loadMetaFeatures(s"$outputPath/oof_type")
    val valMetaPolarity = loadMetaFeatures(s"$outputPath/val_polarity")
    val valMetaType = loadMetaFeatures(s"$outputPath/val_type")
    val testMetaPolarity = loadMetaFeatures(s"$outputPath/test_polarity")
    val testMetaType = loadMetaFeatures(s"$outputPath/test_type")

    // Load split assignment
    val splitAssignment = sc.objectFile[SplitAssignment](s"$outputPath/split_assignment")

    // Load test document IDs
    val testDocIdsContent = scala.io.Source.fromFile(s"$outputPath/test_doc_ids.json").mkString
      .replaceAll("[\\[\\]\\s]", "")
    val testDocIds = if (testDocIdsContent.isEmpty) Set.empty[Long] else testDocIdsContent.split(",").map(_.toLong).toSet

    // Load Type labels
    val typeLabelsContent = scala.io.Source.fromFile(s"$outputPath/type_labels.json").mkString
      .replaceAll("[\\[\\]\\\"\\s]", "")
    val typeLabels = if (typeLabelsContent.isEmpty) Array.empty[String] else typeLabelsContent.split(",")

    // Load manifest
    val manifestJson = scala.io.Source.fromFile(s"$outputPath/manifest.json").mkString
    // Parse manifest (simplified)

    PreMLPArtifactsLoaded(
      oofMetaPolarity = oofMetaPolarity,
      oofMetaType = oofMetaType,
      valMetaPolarity = valMetaPolarity,
      valMetaType = valMetaType,
      testMetaPolarity = testMetaPolarity,
      testMetaType = testMetaType,
      splitAssignment = splitAssignment,
      testDocIds = testDocIds,
      typeLabels = typeLabels
    )
  }

  private def loadMetaFeatures(path: String)(implicit sc: SparkContext): RDD[RDMMetaFeatures] = {
    sc.objectFile[MetaFeatureArtifact](path).map { a =>
      RDMMetaFeatures(a.documentId, a.features, a.label)
    }
  }
}

case class PreMLPArtifactsLoaded(
    oofMetaPolarity: RDD[RDMMetaFeatures],
    oofMetaType: RDD[RDMMetaFeatures],
    valMetaPolarity: RDD[RDMMetaFeatures],
    valMetaType: RDD[RDMMetaFeatures],
    testMetaPolarity: RDD[RDMMetaFeatures],
    testMetaType: RDD[RDMMetaFeatures],
    splitAssignment: RDD[PreMLPArtifacts.SplitAssignment],
    testDocIds: Set[Long],
    typeLabels: Array[String]
)