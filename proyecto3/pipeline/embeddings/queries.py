"""Consultas iniciales para evaluar embeddings en el dominio turístico.

Las etiquetas describen la intención de la consulta, no son todavía juicios
humanos de relevancia por destino. Esos juicios se construirán y revisarán
por separado antes de calcular métricas como Precision@5 o NDCG@5.
"""

QUERIES = [
    {
        "query_id": "Q001",
        "query": "Busco un pueblo tranquilo para descansar, lejos del ruido y de las multitudes.",
        "intent": "descanso_tranquilidad",
        "expected_concepts": ["descanso", "tranquilidad", "poco ruido", "poca afluencia"],
    },
    {
        "query_id": "Q002",
        "query": "Quiero visitar un lugar con playas bonitas y actividades para disfrutar del mar.",
        "intent": "playa_mar",
        "expected_concepts": ["playa", "mar", "actividades acuáticas"],
    },
    {
        "query_id": "Q003",
        "query": "Me interesan los destinos rodeados de naturaleza, bosques y paisajes para caminar.",
        "intent": "naturaleza_senderismo",
        "expected_concepts": ["naturaleza", "bosque", "senderismo", "caminatas"],
    },
    {
        "query_id": "Q004",
        "query": "Quiero conocer sitios históricos, arquitectura antigua y tradiciones locales.",
        "intent": "historia_cultura",
        "expected_concepts": ["historia", "arquitectura", "tradiciones", "cultura"],
    },
    {
        "query_id": "Q005",
        "query": "Busco un destino donde pueda probar comida típica y platillos tradicionales.",
        "intent": "gastronomia_tradicional",
        "expected_concepts": ["comida tradicional", "gastronomía", "platillos típicos"],
    },
    {
        "query_id": "Q006",
        "query": "Me gustaría encontrar restaurantes de mariscos y pescados frescos.",
        "intent": "gastronomia_mariscos",
        "expected_concepts": ["mariscos", "pescado", "restaurantes"],
    },
    {
        "query_id": "Q007",
        "query": "Prefiero un lugar con aguas termales, spas o actividades de relajación y bienestar.",
        "intent": "bienestar",
        "expected_concepts": ["aguas termales", "spa", "wellness", "relajación"],
    },
    {
        "query_id": "Q008",
        "query": "Busco actividades de aventura al aire libre, como recorridos, exploración y deportes.",
        "intent": "aventura",
        "expected_concepts": ["aventura", "actividades al aire libre", "deportes"],
    },
    {
        "query_id": "Q009",
        "query": "Quiero visitar cenotes, cascadas, lagunas o cuerpos de agua naturales.",
        "intent": "cuerpos_agua",
        "expected_concepts": ["cenotes", "cascadas", "lagunas", "agua"],
    },
    {
        "query_id": "Q010",
        "query": "Necesito un destino accesible, donde pueda recorrer el centro caminando.",
        "intent": "accesibilidad_caminable",
        "expected_concepts": ["accesibilidad", "caminable", "céntrico", "a pie"],
    },
    {
        "query_id": "Q011",
        "query": "Busco un lugar adecuado para viajar con niños y realizar actividades familiares.",
        "intent": "viaje_familiar",
        "expected_concepts": ["familia", "niños", "actividades familiares"],
    },
    {
        "query_id": "Q012",
        "query": "Me interesa un destino con vida nocturna, bares, música y lugares para salir por la noche.",
        "intent": "vida_nocturna",
        "expected_concepts": ["vida nocturna", "bares", "música", "noche"],
    },
    {
        "query_id": "Q013",
        "query": "Quiero un viaje económico, con opciones de comida y hospedaje a buen precio.",
        "intent": "presupuesto_economico",
        "expected_concepts": ["económico", "precios", "hospedaje", "comida"],
    },
    {
        "query_id": "Q014",
        "query": "Me gustaría conocer mercados, artesanías y productos elaborados por habitantes de la región.",
        "intent": "artesanias_comercio_local",
        "expected_concepts": ["artesanías", "mercados", "comercio local"],
    },
    {
        "query_id": "Q015",
        "query": "Busco paisajes atractivos y lugares bonitos para tomar fotografías.",
        "intent": "paisajes_fotografia",
        "expected_concepts": ["paisajes", "miradores", "fotografía", "atractivos"],
    },
    {
        "query_id": "Q016",
        "query": "Prefiero evitar los lugares muy concurridos y el turismo masivo.",
        "intent": "evitar_multitudes",
        "expected_concepts": ["poca afluencia", "tranquilidad", "evitar multitudes"],
    },
    {
        "query_id": "Q017",
        "query": "Quiero un destino cálido para disfrutar actividades al aire libre.",
        "intent": "clima_calido",
        "expected_concepts": ["clima cálido", "temperatura", "actividades al aire libre"],
    },
    {
        "query_id": "Q018",
        "query": "Me interesa observar animales y conocer áreas naturales protegidas.",
        "intent": "ecoturismo_fauna",
        "expected_concepts": ["fauna", "animales", "ecoturismo", "áreas naturales"],
    },
]


def get_queries() -> list[dict[str, object]]:
    """Devuelve una copia del conjunto para evitar modificaciones accidentales."""
    return [query.copy() for query in QUERIES]
