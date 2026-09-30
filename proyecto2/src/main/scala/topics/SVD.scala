package topics
import DataDocuments.{TfidfDocument, ReducedDocument}
import org.apache.spark.mllib.linalg.Vectors
import org.apache.spark.mllib.linalg.distributed.RowMatrix
import org.apache.spark.rdd.RDD
object SVD {
  def build(
      documents: RDD[TfidfDocument],
      vocabularySize: Int,
      dimensions: Int = 100
  ): RDD[ReducedDocument] = {
    val indexedDocuments =
      documents.zipWithIndex().map { case (document, index) =>
        val indices = document.weights.keys.toArray.sorted
        val values = indices.map { wordId => document.weights(wordId) }
        val vector = Vectors.sparse(vocabularySize, indices, values)
        (index, document.id, vector)
      }

    val matrix = new RowMatrix(indexedDocuments.map { case (_, _, vector) =>
      vector
    })
    val svd = matrix.computeSVD(dimensions, computeU = true)
    val reducedVectors = svd.U.rows.zipWithIndex().map { case (vector, index) =>
      (index, vector)
    }
    indexedDocuments
      .map { case (index, documentId, _) => (index, documentId) }
      .join(reducedVectors)
      .map { case (_, (documentId, vector)) =>
        ReducedDocument(id = documentId, features = vector)
      }
  }
}
