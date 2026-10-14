package replica

import org.apache.spark.ml.linalg.Vector

package object replica {
  type CentroidMap = Map[ClassKey, Vector]
}