

package experiment

case class TrialResult(
    id: String,
    modelName: String,
    accuracy: Double,
    f1Macro: Double,
    f1Class0: Double,
    f1Class1: Double,
    elapsedSeconds: Double
)
