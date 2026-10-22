package analysis

case class SentimentFeatures(
    // Densidades y conteos básicos
    positiveDensity: Double,
    negativeDensity: Double,
    positiveCount: Int,
    negativeCount: Int,
    
    // Scores léxicos e intensidad
    lexicalSentimentScore: Double, // LSS
    sentimentIntensity: Double,
    
    // Intensificadores
    intensifierCount: Int,
    intensifierDensity: Double,
    
    // Características de Negación
    negationCount: Int,
    negatedPositiveCount: Int,
    negatedNegativeCount: Int,
    negatedSentimentScore: Double,
    averageNegationScope: Double,
    
    // Transición y Conectores
    transitionRate: Double,
    adversarialConnectorCount: Int
)