

package pipeline

import org.apache.spark.sql.DataFrame
import org.apache.spark.ml.feature.PCAModel

case class PreparedData(
    trainPCA: DataFrame,
    validationPCA: DataFrame,
    testPCA: DataFrame,
    pcaModel: PCAModel
)
