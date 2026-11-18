# profile_repository.py - DB-01.5 Interfaz agnóstica e implementación local de persistencia estructurada de perfiles
import hashlib
import json
import os
import shutil
import sys
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline.feature_extraction.ontology_loader import (
    DEFAULT_ONTOLOGY_PATH,
    load_ontology,
)
from pipeline.indexing.schema import (
    DestinationProfile,
    ProfileEvidence,
    ProfileFeature,
)


class ProfileRepository(ABC):
    # Interfaz agnóstica para almacenamiento y recuperación estructurada de perfiles de Pueblos Mágicos

    @abstractmethod
    def upsert_destinations(self, destinations: list[DestinationProfile]) -> None:
        # Inserta o actualiza por lote los perfiles de destino
        pass

    @abstractmethod
    def upsert_features(self, features: list[ProfileFeature]) -> None:
        # Inserta o actualiza por lote las características de destino
        pass

    @abstractmethod
    def upsert_evidences(self, evidences: list[ProfileEvidence]) -> None:
        # Inserta o actualiza por lote las evidencias representativas
        pass

    @abstractmethod
    def get_destination(self, destination_id: str) -> DestinationProfile | None:
        # Recupera un perfil de destino por su identificador único
        pass

    @abstractmethod
    def list_destinations(self) -> list[DestinationProfile]:
        # Lista la totalidad de perfiles de destino disponibles
        pass

    @abstractmethod
    def get_features(
        self, destination_id: str, category: str | None = None
    ) -> list[ProfileFeature]:
        # Recupera las características de un destino, opcionalmente filtradas por categoría taxonómica
        pass

    @abstractmethod
    def get_evidences(
        self, destination_id: str, feature_id: str | None = None
    ) -> list[ProfileEvidence]:
        # Recupera las evidencias de un destino, opcionalmente filtradas por feature_id
        pass

    @abstractmethod
    def get_evidences_by_doc_ids(self, doc_ids: list[str]) -> list[ProfileEvidence]:
        # Recupera evidencias asociadas a una lista de identificadores de documento
        pass

    @abstractmethod
    def count(self) -> dict[str, int]:
        # Retorna el volumen de destinos, características y evidencias almacenados
        pass

    @abstractmethod
    def sync_profiles(
        self,
        destinations: list[DestinationProfile],
        features: list[ProfileFeature],
        evidences: list[ProfileEvidence],
        clean_obsolete: bool = True,
    ) -> dict[str, int]:
        # Sincroniza integralmente una versión completa de perfiles eliminando registros obsoletos
        pass

    @abstractmethod
    def save(self, path: Path | str) -> None:
        # Serializa el estado estructurado completo en disco
        pass

    @abstractmethod
    def load(self, path: Path | str) -> None:
        # Carga el estado estructurado previamente guardado en disco
        pass


class LocalProfileRepository(ProfileRepository):
    # Repositorio estructurado en memoria y basado en Parquet para perfiles de Pueblos Mágicos

    def __init__(self, validate_foreign_keys: bool = True) -> None:
        self.validate_foreign_keys = validate_foreign_keys
        self._destinations: dict[str, DestinationProfile] = {}
        self._features: dict[tuple[str, str], ProfileFeature] = {}
        self._evidences: dict[tuple[str, str, str], ProfileEvidence] = {}
        self.active_profile_build_id: str | None = None

        # Índices secundarios para acelerar consultas sin recorrer la totalidad de datos
        self._dest_to_features: dict[str, set[str]] = {}
        self._feat_to_evidences: dict[tuple[str, str], list[str]] = {}
        self._doc_to_evidences: dict[str, list[tuple[str, str, str]]] = {}

    def upsert_destinations(self, destinations: list[DestinationProfile]) -> None:
        if not destinations:
            return

        for dest in destinations:
            if not isinstance(dest, DestinationProfile):
                raise TypeError(
                    f"Elemento inválido en destinations: esperado DestinationProfile, obtenido {type(dest)}"
                )
            if not dest.destination_id:
                raise ValueError("destination_id no puede ser vacío")
            self._destinations[dest.destination_id] = dest
            if dest.destination_id not in self._dest_to_features:
                self._dest_to_features[dest.destination_id] = set()

    def upsert_features(self, features: list[ProfileFeature]) -> None:
        if not features:
            return

        for feat in features:
            if not isinstance(feat, ProfileFeature):
                raise TypeError(
                    f"Elemento inválido en features: esperado ProfileFeature, obtenido {type(feat)}"
                )
            if not feat.destination_id or not feat.feature_id:
                raise ValueError(
                    "destination_id y feature_id son obligatorios en ProfileFeature"
                )

            if (
                self.validate_foreign_keys
                and feat.destination_id not in self._destinations
            ):
                raise ValueError(
                    f"Violación de clave foránea: destination_id '{feat.destination_id}' no existe en destinos"
                )

            key = (feat.destination_id, feat.feature_id)
            self._features[key] = feat

            if feat.destination_id not in self._dest_to_features:
                self._dest_to_features[feat.destination_id] = set()
            self._dest_to_features[feat.destination_id].add(feat.feature_id)

    def upsert_evidences(self, evidences: list[ProfileEvidence]) -> None:
        if not evidences:
            return

        for ev in evidences:
            if not isinstance(ev, ProfileEvidence):
                raise TypeError(
                    f"Elemento inválido en evidences: esperado ProfileEvidence, obtenido {type(ev)}"
                )
            if not ev.destination_id or not ev.feature_id or not ev.doc_id:
                raise ValueError(
                    "destination_id, feature_id y doc_id son obligatorios en ProfileEvidence"
                )

            feat_key = (ev.destination_id, ev.feature_id)
            if self.validate_foreign_keys and feat_key not in self._features:
                raise ValueError(
                    f"Violación de clave foránea: característica '{feat_key}' no existe en features"
                )

            ev_key = (ev.destination_id, ev.feature_id, ev.doc_id)
            self._evidences[ev_key] = ev

            if feat_key not in self._feat_to_evidences:
                self._feat_to_evidences[feat_key] = []
            if ev.doc_id not in self._feat_to_evidences[feat_key]:
                self._feat_to_evidences[feat_key].append(ev.doc_id)

            if ev.doc_id not in self._doc_to_evidences:
                self._doc_to_evidences[ev.doc_id] = []
            if ev_key not in self._doc_to_evidences[ev.doc_id]:
                self._doc_to_evidences[ev.doc_id].append(ev_key)

    def get_destination(self, destination_id: str) -> DestinationProfile | None:
        return self._destinations.get(destination_id)

    def list_destinations(self) -> list[DestinationProfile]:
        return [self._destinations[k] for k in sorted(self._destinations.keys())]

    def get_features(
        self, destination_id: str, category: str | None = None
    ) -> list[ProfileFeature]:
        feature_ids = self._dest_to_features.get(destination_id, set())
        results = []
        for fid in feature_ids:
            feat = self._features.get((destination_id, fid))
            if feat is not None and (
                category is None or feat.feature_category == category
            ):
                results.append(feat)
        return sorted(results, key=lambda f: (f.feature_category, f.feature_value))

    def get_evidences(
        self, destination_id: str, feature_id: str | None = None
    ) -> list[ProfileEvidence]:
        results = []
        if feature_id is not None:
            doc_ids = self._feat_to_evidences.get((destination_id, feature_id), [])
            for did in doc_ids:
                ev = self._evidences.get((destination_id, feature_id, did))
                if ev is not None:
                    results.append(ev)
        else:
            feature_ids = self._dest_to_features.get(destination_id, set())
            for fid in feature_ids:
                doc_ids = self._feat_to_evidences.get((destination_id, fid), [])
                for did in doc_ids:
                    ev = self._evidences.get((destination_id, fid, did))
                    if ev is not None:
                        results.append(ev)
        return sorted(results, key=lambda e: (e.feature_id, e.doc_id))

    def get_evidences_by_doc_ids(self, doc_ids: list[str]) -> list[ProfileEvidence]:
        results = []
        seen = set()
        for did in doc_ids:
            ev_keys = self._doc_to_evidences.get(did, [])
            for key in ev_keys:
                if key not in seen:
                    seen.add(key)
                    ev = self._evidences.get(key)
                    if ev is not None:
                        results.append(ev)
        return sorted(results, key=lambda e: (e.destination_id, e.feature_id, e.doc_id))

    def count(self) -> dict[str, int]:
        return {
            "destinations": len(self._destinations),
            "features": len(self._features),
            "evidence": len(self._evidences),
        }

    def _rebuild_secondary_indexes(self) -> None:
        self._dest_to_features.clear()
        self._feat_to_evidences.clear()
        self._doc_to_evidences.clear()

        for dest_id in self._destinations:
            self._dest_to_features[dest_id] = set()

        for dest_id, feat_id in self._features:
            if dest_id not in self._dest_to_features:
                self._dest_to_features[dest_id] = set()
            self._dest_to_features[dest_id].add(feat_id)

        for dest_id, feat_id, doc_id in self._evidences:
            feat_key = (dest_id, feat_id)
            if feat_key not in self._feat_to_evidences:
                self._feat_to_evidences[feat_key] = []
            if doc_id not in self._feat_to_evidences[feat_key]:
                self._feat_to_evidences[feat_key].append(doc_id)

            if doc_id not in self._doc_to_evidences:
                self._doc_to_evidences[doc_id] = []
            ev_key = (dest_id, feat_id, doc_id)
            if ev_key not in self._doc_to_evidences[doc_id]:
                self._doc_to_evidences[doc_id].append(ev_key)

    def sync_profiles(
        self,
        destinations: list[DestinationProfile],
        features: list[ProfileFeature],
        evidences: list[ProfileEvidence],
        clean_obsolete: bool = True,
    ) -> dict[str, int]:
        if clean_obsolete:
            new_dest_ids = {d.destination_id for d in destinations}
            new_feat_keys = {(f.destination_id, f.feature_id) for f in features}
            new_ev_keys = {
                (e.destination_id, e.feature_id, e.doc_id) for e in evidences
            }

            # 1. Eliminar evidencias obsoletas
            obs_ev = [k for k in self._evidences if k not in new_ev_keys]
            for k in obs_ev:
                del self._evidences[k]

            # 2. Eliminar características obsoletas
            obs_feat = [k for k in self._features if k not in new_feat_keys]
            for k in obs_feat:
                del self._features[k]

            # 3. Eliminar destinos obsoletos
            obs_dest = [k for k in self._destinations if k not in new_dest_ids]
            for k in obs_dest:
                del self._destinations[k]

            self._rebuild_secondary_indexes()

        self.upsert_destinations(destinations)
        self.upsert_features(features)
        self.upsert_evidences(evidences)
        return self.count()

    def save(
        self,
        path: Path | str,
        profile_build_id: str | None = None,
        validate: bool = True,
        expected_count: int | None = None,
        strict_official_towns: bool = False,
    ) -> Path:
        target_dir = Path(path)
        target_dir.mkdir(parents=True, exist_ok=True)

        build_id = (
            profile_build_id
            or f"build_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        )
        staging_dir = target_dir / f".staging_{build_id}"
        staging_dir.mkdir(parents=True, exist_ok=True)

        try:
            # 1. Preparar DataFrames en memoria
            from backend.infrastructure.profiles_loader import (
                DESTINATIONS_REQUIRED_COLUMNS,
                EVIDENCE_REQUIRED_COLUMNS,
                FEATURES_REQUIRED_COLUMNS,
                validate_profile_schemas,
            )

            dest_records = [d.to_dict() for d in self.list_destinations()]
            df_dest = (
                pd.DataFrame(dest_records)
                if dest_records
                else pd.DataFrame(columns=DESTINATIONS_REQUIRED_COLUMNS)
            )

            feat_records = [f.to_dict() for f in self._features.values()]
            df_feat = (
                pd.DataFrame(feat_records)
                if feat_records
                else pd.DataFrame(columns=FEATURES_REQUIRED_COLUMNS)
            )
            if not df_feat.empty:
                df_feat = df_feat.sort_values(
                    ["destination_id", "feature_category", "feature_value"]
                ).reset_index(drop=True)

            ev_records = [e.to_dict() for e in self._evidences.values()]
            df_ev = (
                pd.DataFrame(ev_records)
                if ev_records
                else pd.DataFrame(columns=EVIDENCE_REQUIRED_COLUMNS)
            )
            if not df_ev.empty:
                df_ev = df_ev.sort_values(
                    ["destination_id", "feature_id", "doc_id"]
                ).reset_index(drop=True)

            # 2. Validar esquemas antes de persistir
            if validate:
                validate_profile_schemas(
                    df_dest,
                    df_feat,
                    df_ev,
                    expected_count=expected_count,
                    strict_official_towns=strict_official_towns,
                )

            # 3. Escribir artefactos en staging
            staged_dest = staging_dir / "data03_destinations.parquet"
            staged_feat = staging_dir / "data03_profile_features.parquet"
            staged_ev = staging_dir / "data03_profile_evidence.parquet"

            df_dest.to_parquet(staged_dest, index=False)
            df_feat.to_parquet(staged_feat, index=False)
            df_ev.to_parquet(staged_ev, index=False)

            # 4. Calcular hashes de datos y de archivos
            from pipeline.destination_profiles.profile_builder import (
                compute_destinations_hash,
                compute_evidence_hash,
                compute_features_hash,
                compute_profiles_hash,
            )

            def _file_sha256(filepath: Path) -> str:
                h = hashlib.sha256()
                with open(filepath, "rb") as f:
                    while chunk := f.read(65536):
                        h.update(chunk)
                return h.hexdigest()

            d_hash = compute_destinations_hash(df_dest)
            f_hash = compute_features_hash(df_feat)
            e_hash = compute_evidence_hash(df_ev)
            p_hash = compute_profiles_hash(d_hash, f_hash, e_hash)

            # En producción la ontología debe ser estrictamente el JSON oficial verificado
            ont_obj = load_ontology(validate=True, strict=True, allow_fallback=False)
            ont_ver = ont_obj.ontology_version
            if not DEFAULT_ONTOLOGY_PATH.exists():
                raise FileNotFoundError(
                    f"No se encuentra el JSON de ontología oficial en: {DEFAULT_ONTOLOGY_PATH}"
                )
            ont_sha = _file_sha256(DEFAULT_ONTOLOGY_PATH)
            if not ont_sha:
                raise ValueError(
                    "No se pudo calcular el hash SHA-256 de la ontología oficial."
                )

            manifest_data = {
                "profile_build_id": build_id,
                "contract_version": (
                    df_dest["contract_version"].iloc[0]
                    if not df_dest.empty
                    else "1.3.0"
                ),
                "ontology_version": ont_ver,
                "ontology_file_sha256": ont_sha,
                "python_version": sys.version.split()[0],
                "created_at": datetime.now(timezone.utc).isoformat(),
                "counts": {
                    "destinations": len(df_dest),
                    "features": len(df_feat),
                    "evidence": len(df_ev),
                },
                "hashes": {
                    "destinations_hash": d_hash,
                    "features_hash": f_hash,
                    "evidence_hash": e_hash,
                    "profiles_hash": p_hash,
                },
                "file_sha256": {
                    "data03_destinations.parquet": _file_sha256(staged_dest),
                    "data03_profile_features.parquet": _file_sha256(staged_feat),
                    "data03_profile_evidence.parquet": _file_sha256(staged_ev),
                },
            }

            staged_manifest = staging_dir / "manifest.json"
            with open(staged_manifest, "w", encoding="utf-8") as f:
                json.dump(manifest_data, f, indent=2)

            # 5. Publicación atómica mediante reemplazo de archivos (manifiesto al final)
            for fname in [
                "data03_destinations.parquet",
                "data03_profile_features.parquet",
                "data03_profile_evidence.parquet",
                "manifest.json",
            ]:
                src_file = staging_dir / fname
                dst_file = target_dir / fname
                os.replace(src_file, dst_file)

            self.active_profile_build_id = build_id

        except Exception:
            shutil.rmtree(staging_dir, ignore_errors=True)
            raise
        finally:
            if staging_dir.exists():
                shutil.rmtree(staging_dir, ignore_errors=True)

        return target_dir

    def load(
        self,
        path: Path | str,
        validate: bool = True,
        expected_count: int | None = None,
        strict_official_towns: bool = False,
        require_manifest: bool = False,
    ) -> None:
        target_dir = Path(path)
        dest_file = target_dir / "data03_destinations.parquet"
        feat_file = target_dir / "data03_profile_features.parquet"
        ev_file = target_dir / "data03_profile_evidence.parquet"
        manifest_file = target_dir / "manifest.json"

        if not dest_file.exists():
            raise FileNotFoundError(
                f"Archivo de destinos no encontrado en: {dest_file}"
            )
        if not feat_file.exists():
            raise FileNotFoundError(
                f"Archivo de características no encontrado en: {feat_file}"
            )
        if not ev_file.exists():
            raise FileNotFoundError(
                f"Archivo de evidencias no encontrado en: {ev_file}"
            )

        if require_manifest and not manifest_file.exists():
            raise FileNotFoundError(
                f"Manifiesto de snapshot 'manifest.json' obligatorio no encontrado en: {manifest_file}"
            )

        manifest: dict[str, Any] | None = None
        if manifest_file.exists():
            with open(manifest_file, "r", encoding="utf-8") as f:
                manifest = json.load(f)

            # 1. Comprobar integridad criptográfica por archivo si está presente en manifiesto
            if "file_sha256" in manifest:

                def _file_sha256(filepath: Path) -> str:
                    h = hashlib.sha256()
                    with open(filepath, "rb") as f_in:
                        while chunk := f_in.read(65536):
                            h.update(chunk)
                    return h.hexdigest()

                for fname, exp_hash in manifest["file_sha256"].items():
                    f_path = target_dir / fname
                    if not f_path.exists():
                        raise FileNotFoundError(
                            f"Archivo referenciado en manifiesto no existe: {f_path}"
                        )
                    actual_file_hash = _file_sha256(f_path)
                    if actual_file_hash != exp_hash:
                        raise ValueError(
                            f"Corrupción detectada en snapshot: SHA256 de {fname} no coincide con manifest.json "
                            f"(esperado {exp_hash[:8]}, obtenido {actual_file_hash[:8]})"
                        )

        df_dest = pd.read_parquet(dest_file)
        df_feat = pd.read_parquet(feat_file)
        df_ev = pd.read_parquet(ev_file)

        # 2. Si hay manifiesto, comprobar conteos y hashes de datos
        if manifest is not None:
            if "counts" in manifest:
                counts = manifest["counts"]
                if len(df_dest) != counts.get("destinations", len(df_dest)):
                    raise ValueError(
                        f"Discrepancia en conteo de destinos con respecto a manifest.json: "
                        f"esperado {counts.get('destinations')}, encontrado {len(df_dest)}"
                    )
                if len(df_feat) != counts.get("features", len(df_feat)):
                    raise ValueError(
                        f"Discrepancia en conteo de características con respecto a manifest.json: "
                        f"esperado {counts.get('features')}, encontrado {len(df_feat)}"
                    )
                if len(df_ev) != counts.get("evidence", len(df_ev)):
                    raise ValueError(
                        f"Discrepancia en conteo de evidencias con respecto a manifest.json: "
                        f"esperado {counts.get('evidence')}, encontrado {len(df_ev)}"
                    )

            if "hashes" in manifest:
                from pipeline.destination_profiles.profile_builder import (
                    compute_destinations_hash,
                    compute_evidence_hash,
                    compute_features_hash,
                    compute_profiles_hash,
                )

                act_d_hash = compute_destinations_hash(df_dest)
                act_f_hash = compute_features_hash(df_feat)
                act_e_hash = compute_evidence_hash(df_ev)
                act_p_hash = compute_profiles_hash(act_d_hash, act_f_hash, act_e_hash)

                exp_hashes = manifest["hashes"]
                if (
                    "destinations_hash" in exp_hashes
                    and act_d_hash != exp_hashes["destinations_hash"]
                ):
                    raise ValueError(
                        f"destinations_hash no coincide con manifest.json (esperado {exp_hashes['destinations_hash'][:8]}, obtenido {act_d_hash[:8]})"
                    )
                if (
                    "features_hash" in exp_hashes
                    and act_f_hash != exp_hashes["features_hash"]
                ):
                    raise ValueError(
                        f"features_hash no coincide con manifest.json (esperado {exp_hashes['features_hash'][:8]}, obtenido {act_f_hash[:8]})"
                    )
                if (
                    "evidence_hash" in exp_hashes
                    and act_e_hash != exp_hashes["evidence_hash"]
                ):
                    raise ValueError(
                        f"evidence_hash no coincide con manifest.json (esperado {exp_hashes['evidence_hash'][:8]}, obtenido {act_e_hash[:8]})"
                    )
                if (
                    "profiles_hash" in exp_hashes
                    and act_p_hash != exp_hashes["profiles_hash"]
                ):
                    raise ValueError(
                        f"profiles_hash no coincide con manifest.json (esperado {exp_hashes['profiles_hash'][:8]}, obtenido {act_p_hash[:8]})"
                    )

            self.active_profile_build_id = manifest.get("profile_build_id")

        if validate:
            from backend.infrastructure.profiles_loader import validate_profile_schemas

            validate_profile_schemas(
                df_dest,
                df_feat,
                df_ev,
                expected_count=expected_count,
                strict_official_towns=strict_official_towns,
            )

        destinations = [
            DestinationProfile.from_dict(row)
            for row in df_dest.to_dict(orient="records")
        ]
        features = [
            ProfileFeature.from_dict(row) for row in df_feat.to_dict(orient="records")
        ]
        evidences = [
            ProfileEvidence.from_dict(row) for row in df_ev.to_dict(orient="records")
        ]

        self._destinations.clear()
        self._features.clear()
        self._evidences.clear()
        self._dest_to_features.clear()
        self._feat_to_evidences.clear()
        self._doc_to_evidences.clear()

        self.upsert_destinations(destinations)
        self.upsert_features(features)
        self.upsert_evidences(evidences)
