package analysis

import analysis.SentimentLexicons._
import org.apache.spark.rdd.RDD
import DataDocuments.Document // Asegura la compatibilidad con las clases de documentos del proyecto

class SentimentAnalyzer(val maxNegationWindow: Int = 3) extends Serializable {

  // Función para calcular el score base de un token: +1 positivo, -1 negativo, 0 neutro
  def getSentimentValue(token: String): Int = {
    val cleanToken = token.toLowerCase()
    if (positiveWords.contains(cleanToken)) 1
    else if (negativeWords.contains(cleanToken)) -1
    else 0
  }

  def extractFeatures(tokens: Seq[String]): SentimentFeatures = {
    val totalTokens = if (tokens.isEmpty) 1 else tokens.size.toDouble

    // 1. Conteos y Densidades básicas
    val sentimentVals = tokens.map(t => (t, getSentimentValue(t)))
    val posTokens = sentimentVals.filter(_._2 > 0) // o == 1
    val negTokens = sentimentVals.filter(_._2 < 0) // o == -1
    
    // Recalculando con base en getSentimentValue exacto
    val positiveList = sentimentVals.filter(_._2 > 0)
    val negativeList = sentimentVals.filter(_._2 < 0)

    val posCount = positiveList.size
    val negCount = negativeList.size
    
    val positiveDensity = posCount / totalTokens
    val negativeDensity = negCount / totalTokens

    // 2. Score léxico de sentimiento (LSS) y Sentiment Intensity
    val totalSentimentSum = sentimentVals.map(_._2).sum
    val lexicalSentimentScore = totalSentimentSum.toDouble / totalTokens

    val intensitySum = sentimentVals.map(t => math.abs(t._2)).sum
    val sentimentIntensity = intensitySum.toDouble / totalTokens

    // 3. Intensificadores
    val intensifierMatches = tokens.count(t => intensifiers.contains(t.toLowerCase()))
    val intensifierDensity = intensifierMatches.toDouble / totalTokens

    // 4. Mecanismo de Negación basado en Reglas (Delimitadores + Puntuación + Ventana Máxima)
    var negationCount = 0
    var negatedPosCount = 0
    var negatedNegCount = 0
    var negatedSentimentSum = 0.0
    var totalScopeSize = 0.0
    
    var i = 0
    while (i < tokens.size) {
      val token = tokens(i).toLowerCase()
      if (negators.contains(token)) {
        negationCount += 1
        var scopeSize = 0
        var j = i + 1
        
        // Determinar alcance hasta delimitador, puntuación fuerte o maxNegationWindow
        while (j < tokens.size && scopeSize < maxNegationWindow) {
          val nextToken = tokens(j).toLowerCase()
          if (delimiters.contains(nextToken) || strongPunctuation.contains(nextToken)) {
            // Se corta el alcance por delimitador lingüístico o puntuación
            j = tokens.size // salir del ciclo
          } else {
            scopeSize += 1
            val baseSentiment = getSentimentValue(nextToken)
            if (baseSentiment != 0) {
              // Palabra con sentimiento dentro del alcance de negación
              if (baseSentiment > 0) negatedPosCount += 1 else negatedNegCount += 1
              // Invierte o ajusta el score original bajo negación (ej. multiplicar por -1)
              negatedSentimentSum += (-1.0 * baseSentiment)
            }
            j += 1
          }
        }
        totalScopeSize += scopeSize
      }
      i += 1
    }

    val averageNegationScope = if (negationCount > 0) totalScopeSize / negationCount else 0.0
    val negatedSentimentScore = if (totalTokens > 0) negatedSentimentSum / totalTokens else 0.0

    // 5. Transición de sentimientos
    val activeSentimentTokens = sentimentVals.filter(_._2 != 0).map(_._2)
    val polarityChanges = activeSentimentTokens.sliding(2).count {
      case Seq(a, b) => (a > 0 && b < 0) || (a < 0 && b > 0)
      case _ => false
    }
    val denomTransition = activeSentimentTokens.size - 1
    val transitionRate = if (denomTransition > 0) polarityChanges.toDouble / denomTransition else 0.0

    // 6. Conectores adversativos
    val adversarialConnectorCount = tokens.count(t => delimiters.contains(t.toLowerCase()))

    SentimentFeatures(
      positiveDensity = positiveDensity,
      negativeDensity = negativeDensity,
      positiveCount = posCount,
      negativeCount = negCount,
      lexicalSentimentScore = lexicalSentimentScore,
      sentimentIntensity = sentimentIntensity,
      intensifierCount = intensifierMatches,
      intensifierDensity = intensifierDensity,
      negationCount = negationCount,
      negatedPositiveCount = negatedPosCount,
      negatedNegativeCount = negatedNegCount,
      negatedSentimentScore = negatedSentimentScore,
      averageNegationScope = averageNegationScope,
      transitionRate = transitionRate,
      adversarialConnectorCount = adversarialConnectorCount
    )
  }

  /**
   * Transforma un RDD de secuencias de tokens de forma distribuida para extraer características de sentimiento.
   */
  def extractRDD(tokenRdd: RDD[(Long, Seq[String])]): RDD[(Long, SentimentFeatures)] = {
    val window = maxNegationWindow
    tokenRdd.map { case (id, tokens) =>
      val analyzer = new SentimentAnalyzer(window)
      (id, analyzer.extractFeatures(tokens))
    }
  }

  /**
   * Sobrecarga para procesar directamente un RDD de Documents si se requiere en la canalización RDD.
   */
  def extractFromDocumentsRDD(docRdd: RDD[Document], tokenizerFunc: String => Seq[String]): RDD[(Long, SentimentFeatures)] = {
    val window = maxNegationWindow
    docRdd.map { doc =>
      val analyzer = new SentimentAnalyzer(window)
      val tokens = tokenizerFunc(doc.text)
      (doc.id, analyzer.extractFeatures(tokens))
    }
  }
}
