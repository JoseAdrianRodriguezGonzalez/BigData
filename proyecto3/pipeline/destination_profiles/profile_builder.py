#Constructor de perfiles de los Pueblos Mágicos
import hashlib
import json
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline.feature_extraction.aspect_extractor import AspectExtractor
from pipeline.preprocessing.documents.config import (
    OUTPUT_DESTINATIONS_JSON_PATH,
    OUTPUT_DESTINATIONS_PATH,
    OUTPUT_PROFILE_EVIDENCE_PATH,
    OUTPUT_PROFILE_FEATURES_PATH,
)
from pipeline.feature_extraction.ontology_loader import (
    DEFAULT_ONTOLOGY_PATH,
    load_ontology,
)
from pipeline.preprocessing.documents.town_map import OFFICIAL_TOWN_NAMES, REGION_MAP_ES

# Mapeo canónico determinista para los 40 pueblos oficiales (orden alfabético estricto)
CANONICAL_DESTINATION_MAP: dict[str, str] = {
    town: f"dest_{i + 1:03d}"
    for i, town in enumerate(sorted(OFFICIAL_TOWN_NAMES.keys()))
}

CONTRACT_VERSION = "1.2.0"


def _escape_token(val: object) -> str:
    # Escapa barras invertidas y delimitadores para garantizar serialización canónica unívoca
    if val is None or pd.isna(val):
        return "NULL"
    s = str(val)
    return (
        s.replace("\\", "\\\\")
        .replace("|", "\\|")
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def compute_destination_id(town_id: str) -> str:
    # Retorna el identificador canónico de destino; si es un pueblo sintético, usa hash SHA-1 determinista
    if town_id in CANONICAL_DESTINATION_MAP:
        return CANONICAL_DESTINATION_MAP[town_id]
    return f"dest_{hashlib.sha1(str(town_id).encode('utf-8')).hexdigest()[:8]}"


def compute_destinations_hash(df_destinations: pd.DataFrame) -> str:
    # Calcula el SHA-256 canónico de los destinos ordenados por destination_id protegiendo todos los campos
    if df_destinations.empty:
        return hashlib.sha256(b"").hexdigest()
    sorted_df = df_destinations.sort_values("destination_id").reset_index(drop=True)
    lines = []
    for _, r in sorted_df.iterrows():
        tokens = [
            _escape_token(r["destination_id"]),
            _escape_token(r["town_id"]),
            _escape_token(r["town_name"]),
            _escape_token(r["region"]),
            _escape_token(r["region_name"]),
            str(r["n_reviews"]),
            f"{r['polarity_mean']:.4f}",
            f"{r['polarity_std']:.4f}",
            f"{r['pol_1_pct']:.2f}",
            f"{r['pol_2_pct']:.2f}",
            f"{r['pol_3_pct']:.2f}",
            f"{r['pol_4_pct']:.2f}",
            f"{r['pol_5_pct']:.2f}",
            str(r["hotel_count"]),
            f"{r['hotel_pct']:.2f}",
            str(r["restaurant_count"]),
            f"{r['restaurant_pct']:.2f}",
            str(r["attractive_count"]),
            f"{r['attractive_pct']:.2f}",
            str(r["other_count"]),
            f"{r['other_pct']:.2f}",
            _escape_token(r["profile_text"]),
            _escape_token(r["contract_version"]),
        ]
        lines.append("|".join(tokens))
    content = "\n".join(lines)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def compute_features_hash(df_features: pd.DataFrame) -> str:
    # Calcula el SHA-256 canónico de las características ordenadas por (destination_id, feature_id)
    if df_features.empty:
        return hashlib.sha256(b"").hexdigest()
    sorted_df = df_features.sort_values(["destination_id", "feature_id"]).reset_index(
        drop=True
    )
    lines = []
    for _, r in sorted_df.iterrows():
        adj = r["adjusted_score"]
        adj_str = "NULL" if (pd.isna(adj) or adj is None) else f"{float(adj):.4f}"
        prior_str = f"{float(r['bayesian_prior']):.4f}"
        ev_count = (
            str(r["selected_evidence_count"]) if "selected_evidence_count" in r else "0"
        )
        tokens = [
            _escape_token(r["destination_id"]),
            _escape_token(r["town_id"]),
            _escape_token(r["feature_id"]),
            _escape_token(r["feature_category"]),
            _escape_token(r["feature_value"]),
            _escape_token(r["extraction_method"]),
            str(r["affirmative_review_count"]),
            str(r["negated_review_count"]),
            str(r["ambiguous_review_count"]),
            ev_count,
            f"{r['affirmative_prevalence']:.4f}",
            f"{r['negated_prevalence']:.4f}",
            prior_str,
            adj_str,
            _escape_token(r["support_status"]),
        ]
        lines.append("|".join(tokens))
    content = "\n".join(lines)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def compute_evidence_hash(df_evidence: pd.DataFrame) -> str:
    # Calcula el SHA-256 canónico de las evidencias ordenadas por (destination_id, feature_id, doc_id)
    if df_evidence.empty:
        return hashlib.sha256(b"").hexdigest()
    sorted_df = df_evidence.sort_values(
        ["destination_id", "feature_id", "doc_id"]
    ).reset_index(drop=True)
    lines = []
    for _, r in sorted_df.iterrows():
        tokens = [
            _escape_token(r["destination_id"]),
            _escape_token(r["feature_id"]),
            _escape_token(r["doc_id"]),
            _escape_token(r["town_id"]),
            str(r["polarity"]),
            _escape_token(r["assertion"]),
            _escape_token(r["matched_terms"]),
            _escape_token(r["text_snippet"]),
            _escape_token(r["source_language"]),
        ]
        lines.append("|".join(tokens))
    content = "\n".join(lines)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def compute_profiles_hash(
    df_destinations: pd.DataFrame | str,
    df_features: pd.DataFrame | str | None = None,
    df_evidence: pd.DataFrame | str | None = None,
    contract_version: str = CONTRACT_VERSION,
) -> str:
    # Calcula el SHA-256 global jerárquico a partir de los hashes de destinos, características y evidencias
    if isinstance(df_destinations, str):
        dest_h = df_destinations
    else:
        dest_h = compute_destinations_hash(df_destinations)

    if isinstance(df_features, str):
        feat_h = df_features
    elif df_features is not None:
        feat_h = compute_features_hash(df_features)
    else:
        feat_h = ""

    if isinstance(df_evidence, str):
        ev_h = df_evidence
    elif df_evidence is not None:
        ev_h = compute_evidence_hash(df_evidence)
    else:
        ev_h = ""

    composite = f"{contract_version}\x1f{dest_h}\x1f{feat_h}\x1f{ev_h}"
    return hashlib.sha256(composite.encode("utf-8")).hexdigest()


class ProfileBuilder:
    # Construye y persiste los tres artefactos de perfiles para los Pueblos Mágicos
    def __init__(
        self,
        extractor: AspectExtractor | None = None,
        m_smoothing: float = 20.0,
        contract_version: str = CONTRACT_VERSION,
        strict_official_towns: bool = True,
    ):
        self.extractor = extractor or AspectExtractor()
        self.m_smoothing = float(m_smoothing)
        self.contract_version = contract_version
        self.strict_official_towns = strict_official_towns

    def build_profiles(
        self, df_docs: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
        # Ejecuta la construcción integral de destinos, características y evidencias
        if df_docs.empty:
            raise ValueError("df_docs no puede estar vacío para construir perfiles")

        # 1. Identificar destinos únicos y validar contra el catálogo oficial
        town_ids = sorted(df_docs["town_id"].unique().tolist())
        if self.strict_official_towns:
            unknown_towns = [t for t in town_ids if t not in OFFICIAL_TOWN_NAMES]
            if unknown_towns:
                raise ValueError(
                    f"Pueblos no reconocidos en catálogo oficial (40 Pueblos Mágicos): {unknown_towns}. "
                    f"Catálogo de referencia: town_map.OFFICIAL_TOWN_NAMES (versión {CONTRACT_VERSION})."
                )

        dest_records = []

        # 2. Extracción de aspectos a nivel de cada documento
        all_features_catalog: dict[str, tuple[str, str]] = {}
        for cat, feats in self.extractor.taxonomy.items():
            for f_val in feats:
                all_features_catalog[f"{cat}:{f_val}"] = (cat, f_val)

        # Separar conteos afirmativos, negativos y ambiguos por documento único
        town_feat_affirmed: dict[str, dict[str, int]] = {
            t: {fid: 0 for fid in all_features_catalog} for t in town_ids
        }
        town_feat_negated: dict[str, dict[str, int]] = {
            t: {fid: 0 for fid in all_features_catalog} for t in town_ids
        }
        town_feat_ambiguous: dict[str, dict[str, int]] = {
            t: {fid: 0 for fid in all_features_catalog} for t in town_ids
        }
        town_feat_evidence: dict[str, dict[str, list[dict]]] = {
            t: {fid: [] for fid in all_features_catalog} for t in town_ids
        }

        has_lang = "lang_guess" in df_docs.columns
        has_text_orig = "review" in df_docs.columns
        has_title = "title" in df_docs.columns

        for _, row in df_docs.iterrows():
            t_id = str(row["town_id"])
            d_id = str(row["doc_id"])
            pol = int(row["polarity"])
            lang = str(row["lang_guess"]) if has_lang else "es"
            title_text = str(row["title"]) if has_title and pd.notna(row["title"]) else ""
            text = (
                str(row["review"])
                if has_text_orig and pd.notna(row["review"])
                else str(row.get("embedding_text", ""))
            )

            summaries = self.extractor.extract_review_features(text, title=title_text)

            for f_id, s in summaries.items():
                if f_id in all_features_catalog:
                    if s.assertion == "affirmed":
                        town_feat_affirmed[t_id][f_id] += 1
                    elif s.assertion == "negated":
                        town_feat_negated[t_id][f_id] += 1
                    else:
                        town_feat_ambiguous[t_id][f_id] += 1

                    for m in s.matches:
                        town_feat_evidence[t_id][f_id].append(
                            {
                                "destination_id": compute_destination_id(t_id),
                                "feature_id": f_id,
                                "doc_id": d_id,
                                "town_id": t_id,
                                "polarity": np.int8(pol),
                                "assertion": m.assertion,
                                "matched_terms": m.matched_term,
                                "text_snippet": m.text_snippet,
                                "source_language": lang,
                            }
                        )

        # 3. Métricas cuantitativas explícitas por destino
        town_totals: dict[str, int] = {}
        for t_id in town_ids:
            g = df_docs[df_docs["town_id"] == t_id]
            n = len(g)
            town_totals[t_id] = n

            t_name = (
                str(g["town_name"].iloc[0])
                if "town_name" in g.columns
                else OFFICIAL_TOWN_NAMES.get(t_id, t_id)
            )
            reg = str(g["region"].iloc[0]) if "region" in g.columns else "Desconocida"
            reg_name = (
                str(g["region_name"].iloc[0])
                if "region_name" in g.columns
                else REGION_MAP_ES.get(reg, reg)
            )

            pols = g["polarity"].astype(float)
            pol_mean = round(float(pols.mean()), 4)
            pol_std = round(float(pols.std(ddof=0 if n == 1 else 1)), 4)
            p_counts = g["polarity"].value_counts().to_dict()

            p1_pct = round(100.0 * p_counts.get(1, 0) / n, 2)
            p2_pct = round(100.0 * p_counts.get(2, 0) / n, 2)
            p3_pct = round(100.0 * p_counts.get(3, 0) / n, 2)
            p4_pct = round(100.0 * p_counts.get(4, 0) / n, 2)
            p5_pct = round(100.0 * p_counts.get(5, 0) / n, 2)

            type_counts = (
                g["type"].value_counts().to_dict() if "type" in g.columns else {}
            )
            h_count = int(type_counts.get("Hotel", 0))
            r_count = int(type_counts.get("Restaurant", 0))
            a_count = int(type_counts.get("Attractive", 0))
            other_count = int(n - (h_count + r_count + a_count))

            h_pct = round(100.0 * h_count / n, 2)
            r_pct = round(100.0 * r_count / n, 2)
            a_pct = round(100.0 * a_count / n, 2)
            other_pct = round(100.0 * other_count / n, 2)

            dest_id = compute_destination_id(t_id)

            dest_records.append(
                {
                    "destination_id": dest_id,
                    "town_id": t_id,
                    "town_name": t_name,
                    "region": reg,
                    "region_name": reg_name,
                    "n_reviews": np.int64(n),
                    "polarity_mean": pol_mean,
                    "polarity_std": pol_std,
                    "pol_1_pct": p1_pct,
                    "pol_2_pct": p2_pct,
                    "pol_3_pct": p3_pct,
                    "pol_4_pct": p4_pct,
                    "pol_5_pct": p5_pct,
                    "hotel_count": np.int64(h_count),
                    "hotel_pct": h_pct,
                    "restaurant_count": np.int64(r_count),
                    "restaurant_pct": r_pct,
                    "attractive_count": np.int64(a_count),
                    "attractive_pct": a_pct,
                    "other_count": np.int64(other_count),
                    "other_pct": other_pct,
                    "contract_version": self.contract_version,
                }
            )

        df_destinations = (
            pd.DataFrame(dest_records)
            .sort_values("destination_id")
            .reset_index(drop=True)
        )

        # 4. Prior Macro-Promediado μ(A) basado exclusivamente en menciones afirmativas
        feature_priors: dict[str, float] = {}
        for f_id in all_features_catalog:
            aff_prevalences = [
                town_feat_affirmed[t_id][f_id] / town_totals[t_id] for t_id in town_ids
            ]
            feature_priors[f_id] = float(np.mean(aff_prevalences))

        # 5. Generar filas de data03_profile_features y evidencias trazables
        feature_rows = []
        evidence_rows = []
        top_features_per_town: dict[str, list[str]] = {t: [] for t in town_ids}

        for t_id in town_ids:
            dest_id = compute_destination_id(t_id)
            n_p = town_totals[t_id]
            town_feat_scores = []

            for f_id, (cat, val) in all_features_catalog.items():
                aff_count = town_feat_affirmed[t_id][f_id]
                neg_count = town_feat_negated[t_id][f_id]
                amb_count = town_feat_ambiguous[t_id][f_id]
                mu_a = feature_priors[f_id]

                aff_prev = round(aff_count / n_p, 4)
                neg_prev = round(neg_count / n_p, 4)

                # Política de incertidumbre
                if aff_count >= 5:
                    status = "supported"
                elif aff_count >= 1:
                    status = "low_support"
                else:
                    status = "unknown"

                if status == "unknown":
                    adj_score = np.nan
                else:
                    adj_score = round(
                        (aff_count + self.m_smoothing * mu_a)
                        / (n_p + self.m_smoothing),
                        4,
                    )

                # Selección de evidencias trazables (máximo 5 por característica)
                ev_candidates = town_feat_evidence[t_id][f_id]
                seen_docs = set()
                unique_ev = []
                for ev in ev_candidates:
                    if ev["doc_id"] not in seen_docs:
                        seen_docs.add(ev["doc_id"])
                        unique_ev.append(ev)

                # Ordenar determinísticamente por doc_id para garantizar invarianza ante permutaciones
                unique_ev.sort(key=lambda x: x["doc_id"])

                selected: list[dict] = []
                if status in ("supported", "low_support"):
                    town_feat_scores.append((f_id, val, adj_score, status))
                    aff_ev = [e for e in unique_ev if e["assertion"] == "affirmed"]
                    neg_ev = [e for e in unique_ev if e["assertion"] == "negated"]
                    other_ev = [e for e in unique_ev if e["assertion"] == "ambiguous"]
                    if neg_ev:
                        # Priorizar afirmativas reservando espacio para contraste negativo
                        selected = aff_ev[:4] + neg_ev[:1]
                        if len(selected) < 5:
                            selected_doc_ids = {s["doc_id"] for s in selected}
                            remaining = [
                                e
                                for e in (aff_ev[4:] + neg_ev[1:] + other_ev)
                                if e["doc_id"] not in selected_doc_ids
                            ]
                            selected.extend(remaining[: 5 - len(selected)])
                    else:
                        selected = (aff_ev + other_ev)[:5]
                    evidence_rows.extend(selected)
                elif neg_count > 0:
                    neg_ev = [e for e in unique_ev if e["assertion"] == "negated"]
                    selected = neg_ev[:5]
                    evidence_rows.extend(selected)

                feature_rows.append(
                    {
                        "destination_id": dest_id,
                        "town_id": t_id,
                        "feature_id": f_id,
                        "feature_category": cat,
                        "feature_value": val,
                        "extraction_method": self.extractor.method_name,
                        "affirmative_review_count": np.int64(aff_count),
                        "negated_review_count": np.int64(neg_count),
                        "ambiguous_review_count": np.int64(amb_count),
                        "selected_evidence_count": np.int64(len(selected)),
                        "affirmative_prevalence": float(aff_prev),
                        "negated_prevalence": float(neg_prev),
                        "bayesian_prior": float(round(mu_a, 4)),
                        "adjusted_score": adj_score,
                        "support_status": status,
                    }
                )

            town_feat_scores.sort(
                key=lambda x: x[2] if not pd.isna(x[2]) else -1.0, reverse=True
            )
            top_features_per_town[t_id] = [
                f"{val} ({score:.2%})"
                for _, val, score, st in town_feat_scores[:6]
                if not pd.isna(score)
            ]

        df_features = (
            pd.DataFrame(feature_rows)
            .sort_values(["destination_id", "feature_category", "feature_value"])
            .reset_index(drop=True)
        )

        df_evidence = pd.DataFrame(evidence_rows)
        if df_evidence.empty:
            df_evidence = pd.DataFrame(
                columns=[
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
            )
        else:
            df_evidence["polarity"] = df_evidence["polarity"].astype(np.int8)
            df_evidence = df_evidence.sort_values(
                ["destination_id", "feature_id", "doc_id"]
            ).reset_index(drop=True)

        # 6. Preparar profile_text listo para vectorización por Miembro 2 (sin generar vectores falsos)
        profile_texts = []
        for _, r in df_destinations.iterrows():
            t_id = r["town_id"]
            top_feats_str = (
                ", ".join(top_features_per_town[t_id])
                if top_features_per_town[t_id]
                else "información general"
            )
            text_summary = (
                f"{r['town_name']} ({r['region_name']}): Destino turístico con {r['n_reviews']:,} opiniones evaluadas, "
                f"polaridad media de {r['polarity_mean']:.2f}/5 (desv. estándar {r['polarity_std']:.2f}). "
                f"Composición de oferta: {r['hotel_pct']:.1f}% hoteles ({r['hotel_count']}), "
                f"{r['restaurant_pct']:.1f}% restaurantes ({r['restaurant_count']}) y "
                f"{r['attractive_pct']:.1f}% atractivos ({r['attractive_count']}). "
                f"Aspectos representativos identificados en reseñas: {top_feats_str}."
            )
            profile_texts.append(text_summary)

        df_destinations["profile_text"] = profile_texts

        # 7. Generar representación JSON derivada
        destinations_json = self._build_json_export(
            df_destinations, df_features, df_evidence
        )

        return df_destinations, df_features, df_evidence, destinations_json

    def _build_json_export(
        self,
        df_destinations: pd.DataFrame,
        df_features: pd.DataFrame,
        df_evidence: pd.DataFrame,
    ) -> dict:
        # Construye la estructura JSON canónica derivada de las tres tablas
        dest_h = compute_destinations_hash(df_destinations)
        feat_h = compute_features_hash(df_features)
        ev_h = compute_evidence_hash(df_evidence)
        prof_h = compute_profiles_hash(
            df_destinations, df_features, df_evidence, self.contract_version
        )

        # En producción la ontología debe ser estrictamente el JSON oficial verificado
        ont_obj = load_ontology(validate=True, strict=True, allow_fallback=False)
        ont_ver = ont_obj.ontology_version
        if not DEFAULT_ONTOLOGY_PATH.exists():
            raise FileNotFoundError(
                f"No se encuentra el JSON de ontología oficial en: {DEFAULT_ONTOLOGY_PATH}"
            )
        ont_sha = hashlib.sha256(DEFAULT_ONTOLOGY_PATH.read_bytes()).hexdigest()
        if not ont_sha:
            raise ValueError(
                "No se pudo calcular el hash SHA-256 de la ontología oficial."
            )

        build_id = f"build_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

        export_data = {
            "profile_build_id": build_id,
            "contract_version": self.contract_version,
            "ontology_version": ont_ver,
            "ontology_file_sha256": ont_sha,
            "python_version": sys.version.split()[0],
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "destinations_hash": dest_h,
            "features_hash": feat_h,
            "evidence_hash": ev_h,
            "profiles_hash": prof_h,
            "n_destinations": len(df_destinations),
            "destinations": [],
        }

        for _, d_row in df_destinations.iterrows():
            dest_id = d_row["destination_id"]
            d_feats = df_features[df_features["destination_id"] == dest_id]
            d_ev = df_evidence[df_evidence["destination_id"] == dest_id]

            def _clean_feat_record(rec: dict) -> dict:
                out = dict(rec)
                if pd.isna(out.get("adjusted_score")):
                    out["adjusted_score"] = None
                return out

            supported_feats = [
                _clean_feat_record(r)
                for r in d_feats[d_feats["support_status"] == "supported"].to_dict(
                    orient="records"
                )
            ]
            low_support_feats = [
                _clean_feat_record(r)
                for r in d_feats[d_feats["support_status"] == "low_support"].to_dict(
                    orient="records"
                )
            ]

            dest_dict = {
                "destination_id": dest_id,
                "town_id": d_row["town_id"],
                "town_name": d_row["town_name"],
                "region": d_row["region"],
                "region_name": d_row["region_name"],
                "n_reviews": int(d_row["n_reviews"]),
                "polarity": {
                    "mean": float(d_row["polarity_mean"]),
                    "std": float(d_row["polarity_std"]),
                    "pct_1": float(d_row["pol_1_pct"]),
                    "pct_2": float(d_row["pol_2_pct"]),
                    "pct_3": float(d_row["pol_3_pct"]),
                    "pct_4": float(d_row["pol_4_pct"]),
                    "pct_5": float(d_row["pol_5_pct"]),
                },
                "offer_distribution": {
                    "hotel_pct": float(d_row["hotel_pct"]),
                    "restaurant_pct": float(d_row["restaurant_pct"]),
                    "attractive_pct": float(d_row["attractive_pct"]),
                    "other_pct": float(d_row["other_pct"]),
                },
                "profile_text": d_row["profile_text"],
                "features_summary": {
                    "supported_count": len(supported_feats),
                    "low_support_count": len(low_support_feats),
                },
                "supported_features": supported_feats,
                "sample_evidence": d_ev.head(10).to_dict(orient="records"),
            }
            export_data["destinations"].append(dest_dict)

        return export_data

    def save_artifacts(
        self,
        df_destinations: pd.DataFrame,
        df_features: pd.DataFrame,
        df_evidence: pd.DataFrame,
        destinations_json: dict,
        destinations_path: str | Path = OUTPUT_DESTINATIONS_PATH,
        features_path: str | Path = OUTPUT_PROFILE_FEATURES_PATH,
        evidence_path: str | Path = OUTPUT_PROFILE_EVIDENCE_PATH,
        json_path: str | Path = OUTPUT_DESTINATIONS_JSON_PATH,
    ) -> None:
        # Persiste los artefactos en formato Parquet y JSON
        p_dest = Path(destinations_path)
        p_feat = Path(features_path)
        p_ev = Path(evidence_path)
        p_json = Path(json_path)

        p_dest.parent.mkdir(parents=True, exist_ok=True)
        df_destinations.to_parquet(p_dest, index=False, compression="snappy")
        df_features.to_parquet(p_feat, index=False, compression="snappy")
        df_evidence.to_parquet(p_ev, index=False, compression="snappy")

        with open(p_json, "w", encoding="utf-8") as f:
            json.dump(destinations_json, f, ensure_ascii=False, indent=2)

        # Guardar manifiesto formal de trazabilidad y versiones en el directorio de artefactos
        manifest_path = p_dest.parent / "manifest.json"
        manifest_payload = {
            "profile_build_id": destinations_json.get("profile_build_id"),
            "contract_version": destinations_json.get("contract_version"),
            "ontology_version": destinations_json.get("ontology_version"),
            "ontology_file_sha256": destinations_json.get("ontology_file_sha256"),
            "python_version": destinations_json.get("python_version"),
            "created_at_utc": destinations_json.get("created_at_utc"),
            "counts": {
                "destinations": len(df_destinations),
                "features": len(df_features),
                "evidence": len(df_evidence),
            },
            "hashes": {
                "destinations_hash": destinations_json.get("destinations_hash"),
                "features_hash": destinations_json.get("features_hash"),
                "evidence_hash": destinations_json.get("evidence_hash"),
                "profiles_hash": destinations_json.get("profiles_hash"),
            },
        }
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest_payload, f, ensure_ascii=False, indent=2)
