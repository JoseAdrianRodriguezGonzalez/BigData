"""
Queries para la evaluación final del sistema de embeddings.
Contiene 60 consultas (Q001-Q060) cubriendo diversos intents turísticos.

Incluye la función save_for_manual_evaluation() que ejecuta la recuperación con el modelo
de embeddings y guarda un CSV donde la columna retrieval_result contiene los documentos
recuperados automáticamente, mientras relevance_score y notes quedan vacías para juicio manual.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.paths import ARTIFACTS_DIR
from pipeline.embeddings.model_loader import load_ml02_model
from pipeline.embeddings.embedding_store import EMBEDDINGS_DIR

QUERIES = [
    {
        "query_id": "Q001",
        "query": "Busco un lugar fresco con clima templado para escapar del calor de la ciudad.",
        "intent": "clima_templado",
        "expected_concepts": ["clima templado", "fresco", "clima agradable"],
    },
    {
        "query_id": "Q002",
        "query": "Quiero hospedarme en una cabaña rústica en medio del bosque con chimenea.",
        "intent": "alojamiento_rustico",
        "expected_concepts": ["cabaña", "bosque", "chimenea", "hospedaje"],
    },
    {
        "query_id": "Q003",
        "query": "Me interesa visitar museos, galerías de arte y centros culturales importantes.",
        "intent": "arte_museos",
        "expected_concepts": ["museos", "galerías", "arte", "cultura"],
    },
    {
        "query_id": "Q004",
        "query": "Busco una playa virgen y aislada donde no haya construcciones grandes.",
        "intent": "playa_virgen",
        "expected_concepts": ["playa virgen", "aislada", "naturaleza"],
    },
    {
        "query_id": "Q005",
        "query": "Quiero hacer un recorrido guiado para conocer la historia oculta y leyendas del sitio.",
        "intent": "historia_cultura",
        "expected_concepts": ["recorrido guiado", "leyendas", "historia"],
    },
    {
        "query_id": "Q006",
        "query": "Me gustaría probar café de altura recién cosechado en una cafetería tradicional.",
        "intent": "gastronomia_cafe",
        "expected_concepts": ["café de altura", "cafetería", "gastronomía"],
    },
    {
        "query_id": "Q007",
        "query": "Busco practicar ecoturismo y avistamiento de aves en su hábitat natural.",
        "intent": "ecoturismo_fauna",
        "expected_concepts": ["ecoturismo", "avistamiento de aves", "fauna"],
    },
    {
        "query_id": "Q008",
        "query": "Quiero un destino costero con buen ambiente para practicar surf y deportes acuáticos.",
        "intent": "playa_mar",
        "expected_concepts": ["surf", "deportes acuáticos", "playa", "mar"],
    },
    {
        "query_id": "Q009",
        "query": "Me interesa visitar zonas arqueológicas y ruinas antiguas de civilizaciones pasadas.",
        "intent": "historia_cultura",
        "expected_concepts": ["zonas arqueológicas", "ruinas", "historia"],
    },
    {
        "query_id": "Q010",
        "query": "Busco un lugar con miradores panorámicos para ver el atardecer sobre las montañas.",
        "intent": "paisajes_fotografia",
        "expected_concepts": ["miradores", "atardecer", "montañas", "paisajes"],
    },
    {
        "query_id": "Q011",
        "query": "Quiero encontrar antojitos callejeros y comida típica accesible en los mercados.",
        "intent": "gastronomia_tradicional",
        "expected_concepts": ["comida típica", "antojitos", "mercados"],
    },
    {
        "query_id": "Q012",
        "query": "Prefiero un destino seguro y amigable para caminar de noche por sus calles principales.",
        "intent": "accesibilidad_caminable",
        "expected_concepts": ["seguro", "caminable", "calles", "tranquilidad"],
    },
    {
        "query_id": "Q013",
        "query": "Busco un balneario con albercas de aguas termales para pasar el día en familia.",
        "intent": "bienestar",
        "expected_concepts": ["balneario", "aguas termales", "albercas", "familia"],
    },
    {
        "query_id": "Q014",
        "query": "Quiero explorar senderos poco conocidos que lleven a cascadas escondidas.",
        "intent": "naturaleza_senderismo",
        "expected_concepts": ["senderos", "cascadas", "senderismo", "naturaleza"],
    },
    {
        "query_id": "Q015",
        "query": "Me gustaría visitar talleres artesanales donde elaboren piezas de cerámica a mano.",
        "intent": "artesanias_comercio_local",
        "expected_concepts": ["talleres artesanales", "cerámica", "artesanías"],
    },
    {
        "query_id": "Q016",
        "query": "Busco un sitio de camping bien equipado para pasar la noche bajo las estrellas.",
        "intent": "aventura",
        "expected_concepts": ["camping", "estrellas", "aire libre"],
    },
    {
        "query_id": "Q017",
        "query": "Quiero conocer catacumbas, criptas o construcciones subterráneas antiguas.",
        "intent": "historia_cultura",
        "expected_concepts": ["historia", "arquitectura antigua", "subterráneo"],
    },
    {
        "query_id": "Q018",
        "query": "Me interesa un destino pet-friendly donde pueda viajar con mi perro y caminar al aire libre.",
        "intent": "viaje_familiar",
        "expected_concepts": ["pet-friendly", "perro", "aire libre"],
    },
    {
        "query_id": "Q019",
        "query": "Busco un lugar con arquitectura colonial bien conservada y plazas arboladas.",
        "intent": "historia_cultura",
        "expected_concepts": ["arquitectura colonial", "plazas"],
    },
    {
        "query_id": "Q020",
        "query": "Quiero comer en restaurantes con vista directa al mar mientras disfruto la brisa.",
        "intent": "gastronomia_mariscos",
        "expected_concepts": ["restaurantes", "vista al mar", "mariscos"],
    },
    {
        "query_id": "Q021",
        "query": "Me gustaría hacer un recorrido en bicicleta por rutas rurales y caminos campestres.",
        "intent": "aventura",
        "expected_concepts": ["bicicleta", "rutas rurales", "deportes al aire libre"],
    },
    {
        "query_id": "Q022",
        "query": "Busco un spa especializado en aromaterapia y masajes relajantes con productos naturales.",
        "intent": "bienestar",
        "expected_concepts": ["spa", "masajes", "relajación", "bienestar"],
    },
    {
        "query_id": "Q023",
        "query": "Quiero visitar un lago tranquilo donde pueda rentar un kayak y remar un rato.",
        "intent": "cuerpos_agua",
        "expected_concepts": ["lago", "kayak", "agua", "tranquilidad"],
    },
    {
        "query_id": "Q024",
        "query": "Me interesa un destino con eventos culturales nocturnos y música en plazas públicas.",
        "intent": "vida_nocturna",
        "expected_concepts": ["eventos culturales", "música", "plazas", "noche"],
    },
    {
        "query_id": "Q025",
        "query": "Busco opciones de hostales y comida callejera económica para mochileros.",
        "intent": "presupuesto_economico",
        "expected_concepts": ["económico", "hostales", "mochileros", "comida"],
    },
    {
        "query_id": "Q026",
        "query": "Quiero tomar fotografías de fachadas coloridas y puertas antiguas tradicionales.",
        "intent": "paisajes_fotografia",
        "expected_concepts": ["fotografía", "fachadas", "coloridas", "paisajes"],
    },
    {
        "query_id": "Q027",
        "query": "Prefiero playas de arena blanca y fina con aguas cristalinas y poco oleaje.",
        "intent": "playa_mar",
        "expected_concepts": ["playa", "arena blanca", "mar", "aguas cristalinas"],
    },
    {
        "query_id": "Q028",
        "query": "Busco un refugio natural alejado de la señal de celular para desconectarme de todo.",
        "intent": "descanso_tranquilidad",
        "expected_concepts": ["descanso", "desconexión", "tranquilidad", "lejos del ruido"],
    },
    {
        "query_id": "Q029",
        "query": "Quiero visitar haciendas henequeneras o cafetaleras convertidas en museos históricos.",
        "intent": "historia_cultura",
        "expected_concepts": ["haciendas", "museos", "historia"],
    },
    {
        "query_id": "Q030",
        "query": "Me gustaría probar postres típicos y dulces regionales elaborados artesanalmente.",
        "intent": "gastronomia_tradicional",
        "expected_concepts": ["gastronomía", "dulces regionales", "comida tradicional"],
    },
    {
        "query_id": "Q031",
        "query": "Busco un parque nacional protegido con grandes extensiones de bosques y abetos.",
        "intent": "naturaleza_senderismo",
        "expected_concepts": ["parque nacional", "bosques", "naturaleza"],
    },
    {
        "query_id": "Q032",
        "query": "Quiero hacer esnórquel en arrecifes de coral llenos de peces de colores.",
        "intent": "playa_mar",
        "expected_concepts": ["esnórquel", "mar", "arrecifes", "actividades acuáticas"],
    },
    {
        "query_id": "Q033",
        "query": "Me interesa un destino histórico con castillos o murallas antiguas para explorar.",
        "intent": "historia_cultura",
        "expected_concepts": ["historia", "castillos", "arquitectura antigua"],
    },
    {
        "query_id": "Q034",
        "query": "Busco un lugar tranquilo con áreas verdes para hacer pícnic con la familia.",
        "intent": "viaje_familiar",
        "expected_concepts": ["áreas verdes", "familia", "pícnic", "tranquilidad"],
    },
    {
        "query_id": "Q035",
        "query": "Quiero visitar mercados flotantes o bazares locales llenos de vida y color.",
        "intent": "artesanias_comercio_local",
        "expected_concepts": ["mercados", "bazares", "comercio local"],
    },
    {
        "query_id": "Q036",
        "query": "Me gustaría encontrar un mirador natural en la cima de un cerro con vistas de 360 grados.",
        "intent": "paisajes_fotografia",
        "expected_concepts": ["mirador", "vistas", "fotografía", "paisajes"],
    },
    {
        "query_id": "Q037",
        "query": "Busco una zona desértica con formaciones rocosas interesantes para hacer caminatas.",
        "intent": "aventura",
        "expected_concepts": ["desierto", "caminatas", "actividades al aire libre"],
    },
    {
        "query_id": "Q038",
        "query": "Quiero probar cocteles tropicales y mariscos frescos a pie de playa.",
        "intent": "gastronomia_mariscos",
        "expected_concepts": ["mariscos", "playa", "restaurantes", "pescado"],
    },
    {
        "query_id": "Q039",
        "query": "Prefiero lugars pequeños donde la gente local sea muy amable y servicial con los visitantes.",
        "intent": "descanso_tranquilidad",
        "expected_concepts": ["tranquilidad", "poco ruido"],
    },
    {
        "query_id": "Q040",
        "query": "Busco un temazcal tradicional o rituales de sanación ancestral en un entorno natural.",
        "intent": "bienestar",
        "expected_concepts": ["bienestar", "relajación", "tradiciones"],
    },
    {
        "query_id": "Q041",
        "query": "Quiero nadar en cenotes abiertos rodeados de raíces de árboles y vegetación selvática.",
        "intent": "cuerpos_agua",
        "expected_concepts": ["cenotes", "agua", "naturaleza"],
    },
    {
        "query_id": "Q042",
        "query": "Me interesa un destino con bares bohemios y música acústica en vivo por las noches.",
        "intent": "vida_nocturna",
        "expected_concepts": ["bares", "música", "noche", "vida nocturna"],
    },
    {
        "query_id": "Q043",
        "query": "Busco paquetes turísticos accesibles que incluyan hospedaje y desayunos económicos.",
        "intent": "presupuesto_economico",
        "expected_concepts": ["económico", "hospedaje", "precios", "comida"],
    },
    {
        "query_id": "Q044",
        "query": "Quiero conocer templos religiosos antiguos con retablos dorados y valor histórico.",
        "intent": "historia_cultura",
        "expected_concepts": ["historia", "arquitectura", "cultura"],
    },
    {
        "query_id": "Q045",
        "query": "Me gustaría caminar por puentes colgantes sobre la copa de los árboles en la selva.",
        "intent": "aventura",
        "expected_concepts": ["aventura", "actividades al aire libre", "deportes"],
    },
    {
        "query_id": "Q046",
        "query": "Busco un valle cafetalero con clima cálido y neblina por las mañanas para descansar.",
        "intent": "clima_calido",
        "expected_concepts": ["clima cálido", "descanso", "tranquilidad"],
    },
    {
        "query_id": "Q047",
        "query": "Quiero visitar una reserva ecológica enfocada en la protección de tortugas marinas.",
        "intent": "ecoturismo_fauna",
        "expected_concepts": ["fauna", "áreas naturales", "ecoturismo"],
    },
    {
        "query_id": "Q048",
        "query": "Me interesa recorrer calles peatonales llenas de librerías antiguas y cafés literarios.",
        "intent": "accesibilidad_caminable",
        "expected_concepts": ["caminable", "céntrico", "a pie"],
    },
    {
        "query_id": "Q049",
        "query": "Busco un destino costero famoso por sus atardeceres dorados frente al océano.",
        "intent": "paisajes_fotografia",
        "expected_concepts": ["paisajes", "fotografía", "atractivos"],
    },
    {
        "query_id": "Q050",
        "query": "Quiero probar antojitos regionales elaborados con recetas prehispánicas y maíz nativo.",
        "intent": "gastronomia_tradicional",
        "expected_concepts": ["comida tradicional", "gastronomía", "platillos típicos"],
    },
    {
        "query_id": "Q051",
        "query": "Me gustaría encontrar un refugio termal privado rodeado de montañas y silencio.",
        "intent": "bienestar",
        "expected_concepts": ["aguas termales", "spa", "relajación", "tranquilidad"],
    },
    {
        "query_id": "Q052",
        "query": "Busco un parque acuático o atracciones mecánicas divertidas para ir con mis hijos.",
        "intent": "viaje_familiar",
        "expected_concepts": ["familia", "niños", "actividades familiares"],
    },
    {
        "query_id": "Q053",
        "query": "Quiero explorar cuevas y grutas subterráneas con formaciones de estalactitas.",
        "intent": "cuerpos_agua",
        "expected_concepts": ["agua", "cuevas", "naturaleza"],
    },
    {
        "query_id": "Q054",
        "query": "Me interesa un lugar apartado de la ciudad para observar constelaciones sin contaminación lumínica.",
        "intent": "descanso_tranquilidad",
        "expected_concepts": ["descanso", "tranquilidad", "lejos del ruido"],
    },
    {
        "query_id": "Q055",
        "query": "Busco comprar textiles bordados a mano directamente por artesanas de comunidades indígenas.",
        "intent": "artesanias_comercio_local",
        "expected_concepts": ["artesanías", "mercados", "comercio local"],
    },
    {
        "query_id": "Q056",
        "query": "Quiero caminar por un malecón animado lleno de artistas callejeros, puestos y música.",
        "intent": "vida_nocturna",
        "expected_concepts": ["vida nocturna", "música", "noche"],
    },
    {
        "query_id": "Q057",
        "query": "Me gustaría hacer un tour gastronómico por fondas locales para probar comida casera económica.",
        "intent": "presupuesto_economico",
        "expected_concepts": ["económico", "comida", "precios"],
    },
    {
        "query_id": "Q058",
        "query": "Busco un destino de montaña con desniveles pronunciados ideales para ciclismo de ruta.",
        "intent": "aventura",
        "expected_concepts": ["aventura", "actividades al aire libre", "deportes"],
    },
    {
        "query_id": "Q059",
        "query": "Quiero visitar un santuario natural donde lleguen mariposas monarca cada temporada.",
        "intent": "ecoturismo_fauna",
        "expected_concepts": ["fauna", "ecoturismo", "áreas naturales"],
    },
    {
        "query_id": "Q060",
        "query": "Me interesa un lugar pintoresco con casas de colores brillantes y balcones con flores.",
        "intent": "historia_cultura",
        "expected_concepts": ["historia", "arquitectura", "cultura", "tradiciones"],
    },
]


def get_queries() -> list[dict[str, object]]:
    return [query.copy() for query in QUERIES]


def save_for_manual_evaluation(top_k: int = 10, output_dir: Path | None = None) -> Path:
    """
    Ejecuta la recuperación con el modelo de embeddings y guarda un CSV con los resultados.

    Para cada query:
    1. Genera el embedding usando el modelo seleccionado.
    2. Calcula similitud coseno con todos los documentos.
    3. Recupera los top_k documentos más similares.
    4. Guarda en CSV con retrieval_result relleno por el modelo.

    El CSV incluye:
    - query_id: Identificador de la query (Q001-Q060).
    - query: Texto original de la query.
    - intent: Intento turístico de la query.
    - expected_concepts: Conceptos esperados en la recuperación.
    - retrieval_result: Documentos recuperados por el modelo (relleno automático).
    - relevance_score: Columna vacía para el juicio de valor (1-5).
    - notes: Columna vacía para notas adicionales.

    Args:
        top_k: Número de documentos a recuperar por query.
        output_dir: Directorio donde guardar el CSV. Por defecto pipeline/evaluation/.

    Returns:
        Path al archivo CSV generado.
    """
    if output_dir is None:
        output_dir = Path(__file__).parent.parent.parent / "pipeline" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Cargar modelo y configuración
    print("=" * 65)
    print("RECUPERACIÓN DE DOCUMENTOS - ML-04 (60 queries)")
    print("=" * 65)

    model, config = load_ml02_model()
    model_name = config["model_name"]
    print(f"Modelo: {model_name}")

    # Cargar documentos
    docs_path = ARTIFACTS_DIR / "data03_docs.parquet"
    docs = pd.read_parquet(docs_path)
    print(f"Documentos cargados: {len(docs):,}")

    # Cargar embeddings de documentos
    vectors_path = EMBEDDINGS_DIR / "documents" / "vectors.npy"
    doc_embeddings = np.load(vectors_path)
    print(f"Embeddings cargados: {doc_embeddings.shape[0]:,} vectores de {doc_embeddings.shape[1]} dim")

    # Normalizar embeddings para similitud coseno
    if config.get("normalized", True):
        norms = np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        doc_embeddings = doc_embeddings / norms

    queries = get_queries()
    print(f"Queries a evaluar: {len(queries)}")
    print(f"Top-k: {top_k}")
    print()

    rows = []
    for q in queries:
        query_text = q["query"]

        # Generar embedding de la query
        query_embedding = model.encode(
            query_text,
            normalize_embeddings=config.get("normalized", True)
        )

        # Calcular similitud coseno con todos los documentos
        similarities = doc_embeddings @ query_embedding

        # Obtener top_k índices
        top_indices = np.argsort(similarities)[::-1][:top_k]

        # Construir el resultado de recuperación como texto legible
        retrieval_parts = []
        for rank, idx in enumerate(top_indices, start=1):
            sim_score = float(similarities[idx])
            doc_row = docs.iloc[idx]
            part = f"[{rank}] {doc_row['town_name']} ({doc_row['region_name']}): {doc_row['embedding_text'][:120]}... (sim: {sim_score:.4f})"
            retrieval_parts.append(part)

        retrieval_result = " | ".join(retrieval_parts)

        top1_town = docs.iloc[top_indices[0]]["town_name"]
        top1_sim = float(similarities[top_indices[0]])
        print(f"  {q['query_id']}: Top-1 -> {top1_town} (sim: {top1_sim:.4f})")

        rows.append({
            "query_id": q["query_id"],
            "query": q["query"],
            "intent": q["intent"],
            "expected_concepts": json.dumps(q["expected_concepts"], ensure_ascii=False),
            "retrieval_result": retrieval_result,
            "relevance_score": "",
            "notes": "",
        })

    df = pd.DataFrame(rows)
    csv_path = output_dir / "retrieval_evaluation_ml04.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print()
    print(f"CSV guardado en: {csv_path}")
    print(f"Total queries: {len(df)}")
    print("Columna retrieval_result: rellena con resultados del modelo")
    print("Columnas vacías para evaluación manual: relevance_score, notes")
    print("=" * 65)

    return csv_path


if __name__ == "__main__":
    save_for_manual_evaluation()