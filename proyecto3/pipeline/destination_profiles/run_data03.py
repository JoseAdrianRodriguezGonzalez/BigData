#Punto de entrada para DATA-03: preparación de documentos para embeddings
import hashlib
import re
import time

import numpy as np
import pandas as pd

from pipeline.preprocessing.documents.chunker import build_chunks_dataframe
from pipeline.preprocessing.documents.config import (
    INPUT_CLEAN_PATH,
    OUTPUT_CHUNKS_PATH,
    OUTPUT_DOCS_PATH,
    OUTPUT_TOWN_STATS_PATH,
    RANDOM_SEED,
    SAMPLE_1000_CSV,
    TOWN_MAP_CSV,
    TOWN_STATS_MD,
    TRANSLATIONS_CSV,
    TYPE_MAP,
)
from pipeline.preprocessing.documents.keys import generate_doc_ids
from pipeline.destination_profiles.profile_builder import (
    ProfileBuilder,
    compute_destinations_hash,
    compute_evidence_hash,
    compute_features_hash,
    compute_profiles_hash,
)
from pipeline.preprocessing.documents.text_builder import build_all_embedding_texts
from pipeline.preprocessing.documents.town_map import build_town_map
from pipeline.destination_profiles.town_stats import compute_town_stats
from pipeline.preprocessing.documents.validate import validate_docs

# Vocabularios de palabras funcionales para filtro
FUNC_EN = {
    "the",
    "is",
    "and",
    "to",
    "of",
    "for",
    "in",
    "on",
    "with",
    "at",
    "this",
    "that",
    "very",
    "good",
    "great",
    "hotel",
    "place",
}
FUNC_ES = {
    "el",
    "la",
    "los",
    "las",
    "de",
    "en",
    "y",
    "que",
    "por",
    "para",
    "con",
    "del",
    "un",
    "una",
    "muy",
    "buen",
    "bueno",
    "buena",
}

# Heurística de idioma eficiente para lang_guess
STOPWORDS_ES = {
    "de",
    "la",
    "que",
    "el",
    "en",
    "y",
    "a",
    "los",
    "del",
    "se",
    "las",
    "por",
    "un",
    "para",
    "con",
    "no",
    "una",
    "su",
    "al",
    "lo",
    "como",
    "mas",
    "más",
    "pero",
    "sus",
    "le",
    "ya",
    "o",
    "este",
    "sí",
    "si",
    "porque",
    "esta",
    "entre",
    "cuando",
    "muy",
    "sin",
    "sobre",
    "también",
    "tambien",
    "me",
    "hasta",
    "hay",
    "donde",
    "quien",
    "desde",
    "todo",
    "nos",
    "durante",
    "todos",
    "uno",
    "les",
    "ni",
    "contra",
    "otros",
    "ese",
    "eso",
    "ante",
    "ellos",
    "e",
    "esto",
    "mí",
    "mi",
    "antes",
    "algunos",
    "unos",
}

STOPWORDS_EN = {
    "the",
    "be",
    "to",
    "of",
    "and",
    "a",
    "in",
    "that",
    "have",
    "i",
    "it",
    "for",
    "not",
    "on",
    "with",
    "he",
    "as",
    "you",
    "do",
    "at",
    "this",
    "but",
    "his",
    "by",
    "from",
    "they",
    "we",
    "say",
    "her",
    "she",
    "or",
    "an",
    "will",
    "my",
    "one",
    "all",
    "would",
    "there",
    "their",
    "what",
    "so",
    "up",
    "out",
    "if",
    "about",
    "who",
    "get",
    "which",
    "go",
    "me",
    "when",
    "make",
    "can",
    "like",
    "time",
    "no",
    "just",
    "him",
    "know",
    "take",
    "people",
    "into",
    "year",
    "your",
    "good",
    "some",
    "could",
    "them",
    "see",
    "other",
    "than",
    "then",
    "now",
    "look",
    "only",
    "come",
    "its",
    "over",
    "think",
    "also",
    "back",
    "after",
    "use",
    "two",
    "how",
    "our",
    "work",
    "first",
    "well",
    "way",
    "even",
    "new",
    "want",
    "because",
    "any",
    "these",
    "give",
    "day",
    "most",
    "us",
    "very",
    "was",
    "is",
    "were",
    "are",
    "been",
    "had",
}

WORD_PAT = re.compile(r"\b[a-zA-ZáéíóúÁÉÍÓÚüÜñÑ']+\b")


def detect_lang_fast(text: str) -> str:
    if not text:
        return "otro"
    tokens = [w.lower() for w in WORD_PAT.findall(text)]
    if not tokens:
        return "otro"
    es_m = sum(1 for w in tokens if w in STOPWORDS_ES)
    en_m = sum(1 for w in tokens if w in STOPWORDS_EN)
    if len(tokens) <= 3:
        return "en" if en_m > es_m else "es"
    if (en_m / len(tokens)) >= 0.15 and en_m > es_m * 2:
        return "en"
    if (es_m / len(tokens)) >= 0.10 or es_m >= en_m:
        return "es"
    return "en" if en_m > es_m else "otro"


def main() -> None:
    t0 = time.time()
    print("DATA-03: iniciando preparacion de documentos")

    if not INPUT_CLEAN_PATH.exists():
        raise FileNotFoundError(f"No existe el archivo de entrada: {INPUT_CLEAN_PATH}")

    df_raw = pd.read_parquet(INPUT_CLEAN_PATH)

    # 1. Filtrar únicamente filas kept y ordenar por raw_row
    kept_df = (
        df_raw[df_raw["status"] == "kept"].sort_values("raw_row").reset_index(drop=True)
    )
    n_docs = len(kept_df)
    print(f"DATA-03: documentos kept cargados: {n_docs}")

    # 2. Mapa de pueblos
    df_town_map = build_town_map(kept_df)
    TOWN_MAP_CSV.parent.mkdir(parents=True, exist_ok=True)
    df_town_map.to_csv(TOWN_MAP_CSV, index=False, encoding="utf-8")

    town_to_name = dict(zip(df_town_map["town_id"], df_town_map["town_name"]))
    town_to_region = dict(zip(df_town_map["town_id"], df_town_map["region"]))
    town_to_region_name = dict(zip(df_town_map["town_id"], df_town_map["region_name"]))

    # 3. Cargar traducciones si existen
    trans_map = {}
    if TRANSLATIONS_CSV.exists():
        df_trans = pd.read_csv(TRANSLATIONS_CSV)
        for _, tr_row in df_trans.iterrows():
            trans_map[str(tr_row["doc_id"])] = {
                "title_es": str(tr_row["title_es"])
                if pd.notna(tr_row["title_es"])
                else "",
                "review_es": str(tr_row["review_es"])
                if pd.notna(tr_row["review_es"])
                else "",
            }
        print(f"DATA-03: traducciones cargadas: {len(trans_map)}")
    else:
        try:
            from pipeline.preprocessing.documents.translations_data import (
                TRANSLATIONS_MAP,
            )

            trans_map = dict(TRANSLATIONS_MAP)
            print(
                f"DATA-03: traducciones cargadas desde translations_data: {len(trans_map)}"
            )
        except ImportError:
            pass

    # 4. Textos originales y generacion de claves invariantes
    titles_orig = kept_df["title_clean"].fillna("").astype(str).tolist()
    reviews_orig = kept_df["review_clean"].fillna("").astype(str).tolist()
    raw_lang_guesses = [detect_lang_fast(r) for r in reviews_orig]

    # Invariante criptográfica: doc_id y docs_hash calculados sobre textos limpios originales
    doc_ids, docs_hash = generate_doc_ids(kept_df)
    print(f"DATA-03: docs_hash global: {docs_hash}")

    # 5. Integrar traducciones y discriminar falsos positivos
    titles_final = []
    reviews_final = []
    translated_flags = []
    lang_guesses_final = []

    for i in range(n_docs):
        d_id = str(doc_ids.iloc[i])
        t_orig = titles_orig[i]
        r_orig = reviews_orig[i]
        lg = raw_lang_guesses[i]

        if lg == "en":
            # Calcular marcadores funcionales
            words = WORD_PAT.findall(f"{t_orig} {r_orig}".lower())
            c_en = sum(1 for w in words if w in FUNC_EN)
            c_es = sum(1 for w in words if w in FUNC_ES)
            if c_es > c_en:
                # Falso positivo: mayor proporcion espanola, mantener original y corregir a es
                titles_final.append(t_orig)
                reviews_final.append(r_orig)
                translated_flags.append(False)
                lang_guesses_final.append("es")
            else:
                if d_id not in trans_map:
                    raise ValueError(
                        f"Fila con lang_guess=='en' sin traduccion: doc_id {d_id}"
                    )
                tr_info = trans_map[d_id]
                titles_final.append(tr_info["title_es"])
                reviews_final.append(tr_info["review_es"])
                translated_flags.append(True)
                lang_guesses_final.append("en")
        else:
            titles_final.append(t_orig)
            reviews_final.append(r_orig)
            translated_flags.append(False)
            lang_guesses_final.append(lg)

    # 6. Construcción de texto para embeddings a partir de texto en espanol
    emb_texts, _branch_counts, _ = build_all_embedding_texts(
        titles_final, reviews_final
    )
    texts_hash = hashlib.sha1("".join(emb_texts).encode("utf-8")).hexdigest()
    print(f"DATA-03: texts_hash global: {texts_hash}")

    # 7. Mapeo de tipos y polaridad
    types_es = kept_df["Type"].map(TYPE_MAP).fillna("Otro").tolist()
    polarities = kept_df["Polarity"].astype(float).astype(np.int8).tolist()

    # 8. Métricas de longitud
    n_chars = [len(t) for t in emb_texts]
    n_words = [len(t.split()) for t in emb_texts]

    # 9. Ensamblar DataFrame final
    df_docs = pd.DataFrame(
        {
            "vector_row": np.arange(n_docs, dtype=np.int64),
            "doc_id": doc_ids.values,
            "raw_row": kept_df["raw_row"].astype(np.int64).values,
            "town_id": kept_df["Town"].astype(str).values,
            "town_name": [town_to_name[t] for t in kept_df["Town"]],
            "region": [town_to_region[t] for t in kept_df["Town"]],
            "region_name": [town_to_region_name[t] for t in kept_df["Town"]],
            "type": kept_df["Type"].astype(str).values,
            "type_es": types_es,
            "polarity": np.array(polarities, dtype=np.int8),
            "title": titles_final,
            "title_orig": titles_orig,
            "review": reviews_final,
            "review_orig": reviews_orig,
            "translated": np.array(translated_flags, dtype=bool),
            "embedding_text": emb_texts,
            "n_chars": n_chars,
            "n_words": n_words,
            "title_missing": kept_df["title_missing"].astype(bool).values,
            "review_short": kept_df["review_short"].astype(bool).values,
            "label_conflict": kept_df["label_conflict"].astype(bool).values,
            "lang_guess": lang_guesses_final,
        }
    )

    # 10. Validación del contrato de datos
    validate_docs(df_docs, expected_count=207834)

    # 11. Guardar artefacto principal
    OUTPUT_DOCS_PATH.parent.mkdir(parents=True, exist_ok=True)
    df_docs.to_parquet(OUTPUT_DOCS_PATH, index=False, compression="snappy")

    # 11. Estadísticas por pueblo
    df_stats, stats_md = compute_town_stats(df_docs)
    df_stats.to_parquet(OUTPUT_TOWN_STATS_PATH, index=False)
    # with open(TOWN_STATS_MD, "w", encoding="utf-8") as f:  # Desactivado para conservar contratos limpios
    #     f.write(stats_md)

    # 12. Chunking para documentos largos
    long_docs = df_docs[df_docs["n_words"] * 1.4 > 512]
    pct_long = round(100.0 * len(long_docs) / n_docs, 2)
    print(
        f"DATA-03: documentos con mas de 512 tokens estimados: {len(long_docs)} ({pct_long}%)"
    )
    df_chunks = build_chunks_dataframe(
        long_docs["doc_id"].tolist(),
        long_docs["embedding_text"].tolist(),
        max_words=300,
        overlap_words=50,
    )
    df_chunks.to_parquet(OUTPUT_CHUNKS_PATH, index=False)

    # 13. Muestra de 1000 documentos
    sample_1000 = df_docs.sample(n=1000, random_state=RANDOM_SEED).sort_values(
        "vector_row"
    )
    sample_1000.to_csv(SAMPLE_1000_CSV, index=False, encoding="utf-8")

    # 14. Generación de perfiles de los Pueblos Mágicos (FASE 3B)
    print("DATA-03: construyendo perfiles de Pueblos Mágicos")
    profile_builder = ProfileBuilder()
    df_dest, df_feat, df_ev, d_json = profile_builder.build_profiles(df_docs)

    from backend.infrastructure.profiles_loader import validate_profile_schemas
    validate_profile_schemas(
        df_dest,
        df_feat,
        df_ev,
        expected_count=40,
        strict_official_towns=True,
        df_docs=df_docs,
    )
    profile_builder.save_artifacts(df_dest, df_feat, df_ev, d_json)
    dest_h = compute_destinations_hash(df_dest)
    feat_h = compute_features_hash(df_feat)
    ev_h = compute_evidence_hash(df_ev)
    profiles_hash = compute_profiles_hash(df_dest, df_feat, df_ev)
    print(
        f"DATA-03: perfiles generados ({len(df_dest)} pueblos, "
        f"{len(df_feat)} características, {len(df_ev)} evidencias)"
    )
    print(f"DATA-03: destinations_hash: {dest_h}")
    print(f"DATA-03: features_hash: {feat_h}")
    print(f"DATA-03: evidence_hash: {ev_h}")
    print(f"DATA-03: profiles_hash global: {profiles_hash}")

    elapsed = round(time.time() - t0, 2)
    print(f"DATA-03: finalizado en {elapsed} s")


if __name__ == "__main__":
    main()
