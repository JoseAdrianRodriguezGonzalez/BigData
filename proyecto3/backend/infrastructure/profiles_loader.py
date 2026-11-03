# profiles_loader.py - DB-01.6 Cargador y validador de integridad para perfiles de Pueblos Mágicos
from pathlib import Path
from typing import Any
import pandas as pd
from pipeline.destination_profiles.profile_builder import (
    CONTRACT_VERSION,
    compute_destinations_hash,
    compute_evidence_hash,
    compute_features_hash,
    compute_profiles_hash,
)
from pipeline.preprocessing.documents.town_map import OFFICIAL_TOWN_NAMES
from backend.infrastructure.profile_repository import (
    LocalProfileRepository,
    ProfileRepository,
)
from pipeline.indexing.schema import (
    DestinationProfile,
    ProfileEvidence,
    ProfileFeature,
)

OFFICIAL_DESTINATIONS_COUNT = 40

DESTINATIONS_REQUIRED_COLUMNS = [
    "destination_id",
    "town_id",
    "town_name",
    "region",
    "region_name",
    "n_reviews",
    "polarity_mean",
    "polarity_std",
    "pol_1_pct",
    "pol_2_pct",
    "pol_3_pct",
    "pol_4_pct",
    "pol_5_pct",
    "hotel_count",
    "hotel_pct",
    "restaurant_count",
    "restaurant_pct",
    "attractive_count",
    "attractive_pct",
    "other_count",
    "other_pct",
    "profile_text",
    "contract_version",
]

FEATURES_REQUIRED_COLUMNS = [
    "destination_id",
    "town_id",
    "feature_id",
    "feature_category",
    "feature_value",
    "extraction_method",
    "affirmative_review_count",
    "negated_review_count",
    "ambiguous_review_count",
    "selected_evidence_count",
    "affirmative_prevalence",
    "negated_prevalence",
    "bayesian_prior",
    "adjusted_score",
    "support_status",
]

EVIDENCE_REQUIRED_COLUMNS = [
    "destination_id",
    "feature_id",
    "doc_id",
    "town_id",
    "polarity",
    "assertion",
    "matched_terms",
    "text_snippet",
    "source_language",
]

VALID_ASSERTIONS = {"affirmed", "negated", "ambiguous"}
VALID_SUPPORT_STATUSES = {"supported", "low_support", "unknown"}


def validate_profile_schemas(
    df_dest: pd.DataFrame,
    df_feat: pd.DataFrame,
    df_ev: pd.DataFrame,
    expected_count: int | None = OFFICIAL_DESTINATIONS_COUNT,
    strict_official_towns: bool = True,
    docs_path: Path | str | None = None,
    df_docs: pd.DataFrame | None = None,
    skip_doc_reference_check: bool = False,
) -> None:
    # Valida formalmente contratos, tipos, unicidad e integridad referencial de los perfiles

    # 1. Validación de esquemas y columnas obligatorias
    missing_dest = [
        c for c in DESTINATIONS_REQUIRED_COLUMNS if c not in df_dest.columns
    ]
    if missing_dest:
        raise ValueError(
            f"Faltan columnas obligatorias en destinations: {missing_dest}"
        )

    missing_feat = [c for c in FEATURES_REQUIRED_COLUMNS if c not in df_feat.columns]
    if missing_feat:
        raise ValueError(
            f"Faltan columnas obligatorias en profile_features: {missing_feat}"
        )

    missing_ev = [c for c in EVIDENCE_REQUIRED_COLUMNS if c not in df_ev.columns]
    if missing_ev:
        raise ValueError(
            f"Faltan columnas obligatorias en profile_evidence: {missing_ev}"
        )

    # 2. Volumen y unicidad de destinos
    if expected_count is not None and len(df_dest) != expected_count:
        raise ValueError(
            f"Volumen de destinos incorrecto: esperado {expected_count}, encontrado {len(df_dest)}"
        )

    if df_dest["destination_id"].duplicated().any():
        dups = df_dest["destination_id"][
            df_dest["destination_id"].duplicated()
        ].tolist()
        raise ValueError(
            f"Identificadores destination_id duplicados en destinations: {dups}"
        )

    if strict_official_towns:
        unknown_towns = [
            t for t in df_dest["town_id"].unique() if t not in OFFICIAL_TOWN_NAMES
        ]
        if unknown_towns:
            raise ValueError(
                f"Destinos desconocidos fuera del catálogo oficial de 40 Pueblos Mágicos: {unknown_towns}"
            )

    # 3. Validación de unicidad de claves compuestas
    feat_keys = list(zip(df_feat["destination_id"], df_feat["feature_id"]))
    if len(feat_keys) != len(set(feat_keys)):
        raise ValueError(
            "Clave compuesta (destination_id, feature_id) duplicada en profile_features"
        )

    ev_keys = list(zip(df_ev["destination_id"], df_ev["feature_id"], df_ev["doc_id"]))
    if len(ev_keys) != len(set(ev_keys)):
        raise ValueError(
            "Clave compuesta (destination_id, feature_id, doc_id) duplicada en profile_evidence"
        )

    # 4. Integridad referencial: features -> destinations
    valid_dest_ids = set(df_dest["destination_id"].unique())
    orphan_feat_dest = set(df_feat["destination_id"].unique()) - valid_dest_ids
    if orphan_feat_dest:
        raise ValueError(
            f"Características huérfanas: destination_id no registrados en destinations: {orphan_feat_dest}"
        )

    # 5. Integridad referencial: evidence -> features
    valid_feat_pairs = set(feat_keys)
    ev_feat_pairs = set(zip(df_ev["destination_id"], df_ev["feature_id"]))
    orphan_ev_feat = ev_feat_pairs - valid_feat_pairs
    if orphan_ev_feat:
        raise ValueError(
            f"Evidencias huérfanas: pares (destination_id, feature_id) no registrados en features: {orphan_ev_feat}"
        )

    # 5b. Coherencia biunívoca de town_id entre destinos, características y evidencias
    dest_town_map = dict(zip(df_dest["destination_id"], df_dest["town_id"]))
    for _, r in df_feat.iterrows():
        expected_town = dest_town_map.get(r["destination_id"])
        if expected_town is not None and r["town_id"] != expected_town:
            raise ValueError(
                f"Inconsistencia en característica: destination_id '{r['destination_id']}' "
                f"tiene town_id '{r['town_id']}' pero en destinos corresponde a '{expected_town}'"
            )

    for _, r in df_ev.iterrows():
        expected_town = dest_town_map.get(r["destination_id"])
        if expected_town is not None and r["town_id"] != expected_town:
            raise ValueError(
                f"Inconsistencia en evidencia: destination_id '{r['destination_id']}' "
                f"tiene town_id '{r['town_id']}' pero en destinos corresponde a '{expected_town}'"
            )

    # 6. Comprobación de snippets (longitud máxima <= 200 caracteres)
    long_snippets = df_ev[df_ev["text_snippet"].astype(str).str.len() > 200]
    if not long_snippets.empty:
        raise ValueError(
            f"Se encontraron {len(long_snippets)} evidencias con text_snippet superior a 200 caracteres"
        )

    # 7. Dominio de assertion
    invalid_assertions = set(df_ev["assertion"].unique()) - VALID_ASSERTIONS
    if invalid_assertions:
        raise ValueError(
            f"Valores de assertion inválidos en evidence: {invalid_assertions}"
        )

    # 8. Dominio de support_status y semántica estricta de incertidumbre
    invalid_statuses = set(df_feat["support_status"].unique()) - VALID_SUPPORT_STATUSES
    if invalid_statuses:
        raise ValueError(
            f"Valores de support_status inválidos en features: {invalid_statuses}"
        )

    # En estado 'unknown', adjusted_score debe ser estrictamente null / NaN
    unknown_mask = df_feat["support_status"] == "unknown"
    non_null_unknown = df_feat[unknown_mask & df_feat["adjusted_score"].notna()]
    if not non_null_unknown.empty:
        raise ValueError(
            f"Violación de incertidumbre: {len(non_null_unknown)} características en estado 'unknown' poseen adjusted_score no nulo"
        )

    # En estados soportados, adjusted_score debe ser un número finito válido
    supported_mask = df_feat["support_status"].isin(["supported", "low_support"])
    null_supported = df_feat[supported_mask & df_feat["adjusted_score"].isna()]
    if not null_supported.empty:
        raise ValueError(
            f"Características soportadas con adjusted_score nulo: {len(null_supported)}"
        )

    # 9. Validación formal contra documentos limpios (DataFrame en memoria o data03_docs.parquet)
    docs_df_to_check = df_docs
    if docs_df_to_check is None and docs_path is not None:
        p_docs = Path(docs_path)
        if not p_docs.exists():
            if not skip_doc_reference_check:
                raise FileNotFoundError(
                    f"docs_path especificado no existe para validación referencial de perfiles: {docs_path}"
                )
        else:
            docs_df_to_check = pd.read_parquet(p_docs)

    if docs_df_to_check is not None:
        if "doc_id" in docs_df_to_check.columns:
            valid_doc_ids = set(docs_df_to_check["doc_id"].unique())
            orphan_docs = set(df_ev["doc_id"].unique()) - valid_doc_ids
            if orphan_docs:
                source_label = str(docs_path) if docs_path is not None else "df_docs"
                raise ValueError(
                    f"Evidencias referencian doc_id inexistentes en {source_label}: {len(orphan_docs)} huérfanos"
                )

            if "town_id" in docs_df_to_check.columns:
                doc_town_map = dict(zip(docs_df_to_check["doc_id"], docs_df_to_check["town_id"]))
                for _, r in df_ev.iterrows():
                    real_doc_town = doc_town_map.get(r["doc_id"])
                    if real_doc_town is not None and r["town_id"] != real_doc_town:
                        raise ValueError(
                            f"Inconsistencia cruzada: evidencia asigna doc_id '{r['doc_id']}' "
                            f"al pueblo '{r['town_id']}', pero en documentos pertenece a '{real_doc_town}'"
                        )


def load_profiles_data(
    destinations_path: Path | str,
    features_path: Path | str,
    evidence_path: Path | str,
    expected_count: int | None = OFFICIAL_DESTINATIONS_COUNT,
    validate_hashes: bool = True,
    strict_official_towns: bool = True,
    docs_path: Path | str | None = None,
    expected_destinations_hash: str | None = None,
    expected_features_hash: str | None = None,
    expected_evidence_hash: str | None = None,
    expected_profiles_hash: str | None = None,
) -> tuple[
    list[DestinationProfile],
    list[ProfileFeature],
    list[ProfileEvidence],
    dict[str, Any],
]:
    # Carga y valida integralmente los tres artefactos de perfiles estructurados
    p_dest = Path(destinations_path)
    p_feat = Path(features_path)
    p_ev = Path(evidence_path)

    if not p_dest.exists():
        raise FileNotFoundError(f"Archivo de destinos no encontrado: {p_dest}")
    if not p_feat.exists():
        raise FileNotFoundError(f"Archivo de características no encontrado: {p_feat}")
    if not p_ev.exists():
        raise FileNotFoundError(f"Archivo de evidencias no encontrado: {p_ev}")

    df_dest = pd.read_parquet(p_dest)
    df_feat = pd.read_parquet(p_feat)
    df_ev = pd.read_parquet(p_ev)

    validate_profile_schemas(
        df_dest=df_dest,
        df_feat=df_feat,
        df_ev=df_ev,
        expected_count=expected_count,
        strict_official_towns=strict_official_towns,
        docs_path=docs_path,
    )

    hashes = {}
    if validate_hashes:
        dest_hash = compute_destinations_hash(df_dest)
        feat_hash = compute_features_hash(df_feat)
        ev_hash = compute_evidence_hash(df_ev)
        prof_hash = compute_profiles_hash(
            dest_hash, feat_hash, ev_hash, contract_version=CONTRACT_VERSION
        )

        if expected_destinations_hash and dest_hash != expected_destinations_hash:
            raise ValueError(
                f"Discrepancia en destinations_hash: esperado {expected_destinations_hash}, calculado {dest_hash}"
            )
        if expected_features_hash and feat_hash != expected_features_hash:
            raise ValueError(
                f"Discrepancia en features_hash: esperado {expected_features_hash}, calculado {feat_hash}"
            )
        if expected_evidence_hash and ev_hash != expected_evidence_hash:
            raise ValueError(
                f"Discrepancia en evidence_hash: esperado {expected_evidence_hash}, calculado {ev_hash}"
            )
        if expected_profiles_hash and prof_hash != expected_profiles_hash:
            raise ValueError(
                f"Discrepancia en profiles_hash: esperado {expected_profiles_hash}, calculado {prof_hash}"
            )

        hashes = {
            "destinations_hash": dest_hash,
            "features_hash": feat_hash,
            "evidence_hash": ev_hash,
            "profiles_hash": prof_hash,
        }

    destinations = [
        DestinationProfile.from_dict(row) for row in df_dest.to_dict(orient="records")
    ]
    features = [
        ProfileFeature.from_dict(row) for row in df_feat.to_dict(orient="records")
    ]
    evidences = [
        ProfileEvidence.from_dict(row) for row in df_ev.to_dict(orient="records")
    ]

    metadata = {
        "n_destinations": len(destinations),
        "n_features": len(features),
        "n_evidences": len(evidences),
        "hashes": hashes,
    }

    return destinations, features, evidences, metadata


def load_into_repository(
    destinations_path: Path | str,
    features_path: Path | str,
    evidence_path: Path | str,
    repository: ProfileRepository | None = None,
    expected_count: int | None = OFFICIAL_DESTINATIONS_COUNT,
    validate_hashes: bool = True,
    strict_official_towns: bool = True,
    docs_path: Path | str | None = None,
) -> ProfileRepository:
    # Helper que valida y puebla un ProfileRepository a partir de los artefactos Parquet
    repo = repository or LocalProfileRepository()
    dests, feats, evs, _ = load_profiles_data(
        destinations_path=destinations_path,
        features_path=features_path,
        evidence_path=evidence_path,
        expected_count=expected_count,
        validate_hashes=validate_hashes,
        strict_official_towns=strict_official_towns,
        docs_path=docs_path,
    )

    repo.upsert_destinations(dests)
    repo.upsert_features(feats)
    repo.upsert_evidences(evs)
    return repo
