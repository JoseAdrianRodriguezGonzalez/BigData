package analysis

object SentimentLexicons {

  val positiveWords: Set[String] = Set(
    "excelente", "excelentes", "bueno", "buena", "buenos", "buenas",
    "encanta", "encantó", "encantado", "encantada",
    "delicioso", "deliciosa", "deliciosos", "deliciosas",
    "maravilloso", "maravillosa", "maravillosos", "maravillosas",
    "genial", "geniales", "hermoso", "hermosa", "hermosos", "hermosas",
    "feliz", "felices", "recomiendo", "recomendado", "recomendada",
    "recomendaría", "gusta", "gustó", "gustóme",
    "amigable", "amables", "agradable", "agradables",
    "increíble", "increíbles", "fantástico", "fantástica",
    "fantásticos", "fantásticas", "perfecto", "perfecta",
    "perfectos", "perfectas", "maravilla", "magnífico", "magnífica",
    "espectacular", "espectaculares", "impresionante", "impresionantes",
    "precioso", "preciosa", "bonito", "bonita", "bonitos", "bonitas",
    "acogedor", "acogedora", "acogedores", "acogedoras",
    "limpio", "limpia", "limpios", "limpias",
    "rápido", "rápida", "rápidos", "rápidas",
    "eficiente", "eficientes", "atento", "atenta", "atentos", "atentas",
    "profesional", "profesionales", "excelencia",
    "calidad", "sabor", "sabroso", "sabrosa", "sabrosos", "sabrosas",
    "fresco", "fresca", "frescos", "frescas",
    "rico", "rica", "ricos", "ricas",
    "exquisito", "exquisita", "exquisitos", "exquisitas",
    "económico", "económica", "económicos", "económicas",
    "accesible", "accesibles", "barato", "barata", "baratos", "baratas",
    "vale", "valió", "merece", "merecido", "satisfecho", "satisfecha",
    "satisfacción", "sorprendente", "sorprendentes",
    "repetiría", "volvería", "disfruté", "disfrutar",
    "experiencia", "experiencias", "atención", "servicio"
  )

  val negativeWords: Set[String] = Set(
    "malo", "mala", "malos", "malas",
    "pésimo", "pésima", "pésimos", "pésimas",
    "horrible", "horribles", "terrible", "terribles",
    "caro", "cara", "caros", "caras",
    "sucio", "sucia", "sucios", "sucias",
    "lento", "lenta", "lentos", "lentas",
    "grosero", "grosera", "groseros", "groseras",
    "decepción", "decepcionante", "decepcionantes",
    "decepcionado", "decepcionada",
    "feo", "fea", "feos", "feas",
    "peor", "peores",
    "deficiente", "deficientes",
    "mediocre", "mediocres",
    "desagradable", "desagradables",
    "incómodo", "incómoda", "incómodos", "incómodas",
    "ruidoso", "ruidosa", "ruidosos", "ruidosas",
    "suciedad", "basura", "desorden", "desordenado",
    "carísimo", "carísima", "costoso", "costosa",
    "costosos", "costosas",
    "pobre", "pobres", "insípido", "insípida",
    "quemado", "quemada", "crudo", "cruda",
    "frío", "fría", "fríos", "frías",
    "salado", "salada", "salados", "saladas",
    "amargo", "amarga", "amargos", "amargas",
    "tardado", "tardanza", "espera", "esperar",
    "error", "errores", "problema", "problemas",
    "queja", "quejas", "reclamo", "reclamos",
    "falló", "fallado", "falla", "fallas",
    "cancelado", "cancelada", "cancelación",
    "olvidaron", "olvidó", "equivocado", "equivocada",
    "insatisfecho", "insatisfecha", "insatisfacción",
    "decepcionó", "decepciona", "molesto", "molesta",
    "enojado", "enojada", "enojo", "pésima",
    "nunca", "jamás"
  )

  val intensifiers: Set[String] = Set(
    "muy", "súper", "super", "extremadamente", "sumamente",
    "terriblemente", "tan", "bastante", "mucho", "mucha",
    "muchos", "muchas", "demasiado", "demasiada",
    "demasiados", "demasiadas", "realmente", "verdaderamente",
    "totalmente", "completamente", "absolutamente",
    "increíblemente", "especialmente", "altamente"
  )

  val negators: Set[String] = Set(
    "no", "nunca", "jamás", "tampoco", "nadie",
    "nada", "ni", "ningún", "ninguna", "ninguno",
    "sin", "apenas"
  )

  val delimiters: Set[String] = Set(
    "pero", "sin embargo", "aunque", "mas",
    "no obstante", "sino", "aunque", "mientras",
    "excepto", "salvo", "por otro lado"
  )

  val strongPunctuation: Set[String] = Set(
    ".", ";", "!", "?", "¡", "¿"
  )
}