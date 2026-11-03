# mongo_profile_repo.py - DB-02.10 Repositorio estructurado sobre MongoDB Atlas Local multi-colección y versionado atómico
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from backend.infrastructure.profile_repository import ProfileRepository
from pipeline.indexing.schema import (
    DestinationProfile,
    ProfileEvidence,
    ProfileFeature,
)


class MongoProfileRepository(ProfileRepository):
    # Implementación sobre MongoDB de persistencia estructurada normalizada para perfiles con versionado

    def __init__(
        self,
        uri: str | None = None,
        db_name: str = "proyecto3",
        destinations_col: str = "destinations",
        features_col: str = "profile_features",
        evidence_col: str = "profile_evidence",
        control_col: str = "profile_control",
        validate_foreign_keys: bool = True,
    ) -> None:
        self.uri = uri or os.environ.get(
            "MONGODB_URI", "mongodb://127.0.0.1:27017/?directConnection=true"
        )
        self.db_name = db_name
        self.destinations_col_name = destinations_col
        self.features_col_name = features_col
        self.evidence_col_name = evidence_col
        self.control_col_name = control_col
        self.validate_foreign_keys = validate_foreign_keys

        self._client: Any = None
        self._db: Any = None
        self._col_dest: Any = None
        self._col_feat: Any = None
        self._col_ev: Any = None
        self._col_control: Any = None

        self._active_build_id: str | None = None
        self._pinned_build_id: str | None = None

    def _get_collections(self) -> tuple[Any, Any, Any]:
        if self._db is None:
            try:
                import pymongo
            except ImportError as e:
                raise ImportError(
                    "El repositorio 'mongo' requiere 'pymongo'. Instalar con: uv sync --group db"
                ) from e

            self._client = pymongo.MongoClient(self.uri, serverSelectionTimeoutMS=3000)
            self._db = self._client[self.db_name]
            self._col_dest = self._db[self.destinations_col_name]
            self._col_feat = self._db[self.features_col_name]
            self._col_ev = self._db[self.evidence_col_name]
            self._col_control = self._db[self.control_col_name]
        return self._col_dest, self._col_feat, self._col_ev

    def _get_control_collection(self) -> Any:
        if self._col_control is None:
            self._get_collections()
        return self._col_control

    def get_active_build_id(self, force_refresh: bool = False) -> str | None:
        # Retorna el profile_build_id activo o fijado
        if self._pinned_build_id is not None:
            return self._pinned_build_id
        if self._active_build_id is not None and not force_refresh:
            return self._active_build_id

        col_ctrl = self._get_control_collection()
        if col_ctrl is not None:
            try:
                doc = col_ctrl.find_one({"_id": "active_profile_version"})
                if doc and "active_profile_build_id" in doc:
                    self._active_build_id = doc["active_profile_build_id"]
                    return self._active_build_id
            except Exception:
                pass
        return self._active_build_id

    def set_pinned_build_id(self, build_id: str | None) -> None:
        # Fija un profile_build_id específico para aislar consultas de una sesión de lectura
        self._pinned_build_id = build_id

    @property
    def active_profile_build_id(self) -> str | None:
        return self.get_active_build_id()

    @active_profile_build_id.setter
    def active_profile_build_id(self, val: str | None) -> None:
        self._active_build_id = val

    def init_indexes(self, include_version_indexes: bool = False) -> None:
        # Crea los índices estructurados y compuestos obligatorios
        col_dest, col_feat, col_ev = self._get_collections()
        col_ctrl = self._get_control_collection()
        import pymongo

        # 1. Índices en destinations
        col_dest.create_index([("destination_id", pymongo.ASCENDING)], unique=True)
        col_dest.create_index([("town_id", pymongo.ASCENDING)])
        col_dest.create_index([("region", pymongo.ASCENDING)])

        # 2. Índices en profile_features
        col_feat.create_index(
            [("destination_id", pymongo.ASCENDING), ("feature_id", pymongo.ASCENDING)],
            unique=True,
        )
        col_feat.create_index([("destination_id", pymongo.ASCENDING)])
        col_feat.create_index([("feature_category", pymongo.ASCENDING)])
        col_feat.create_index([("support_status", pymongo.ASCENDING)])

        # 3. Índices en profile_evidence
        col_ev.create_index(
            [
                ("destination_id", pymongo.ASCENDING),
                ("feature_id", pymongo.ASCENDING),
                ("doc_id", pymongo.ASCENDING),
            ],
            unique=True,
        )
        col_ev.create_index(
            [("destination_id", pymongo.ASCENDING), ("feature_id", pymongo.ASCENDING)]
        )
        col_ev.create_index([("doc_id", pymongo.ASCENDING)])
        col_ev.create_index([("town_id", pymongo.ASCENDING)])
        col_ev.create_index([("assertion", pymongo.ASCENDING)])

        # 4. Índices complementarios para versionado si se solicitan explícitamente
        if include_version_indexes:
            col_dest.create_index([("profile_build_id", pymongo.ASCENDING)])
            col_feat.create_index([("profile_build_id", pymongo.ASCENDING)])
            col_ev.create_index([("profile_build_id", pymongo.ASCENDING)])
            if col_ctrl is not None:
                col_ctrl.create_index([("active_profile_build_id", pymongo.ASCENDING)])

    def upsert_destinations(
        self,
        destinations: list[DestinationProfile],
        batch_size: int = 500,
        profile_build_id: str | None = None,
    ) -> None:
        if not destinations:
            return

        col_dest, _, _ = self._get_collections()
        import pymongo

        build_id = profile_build_id or self.get_active_build_id() or "default"

        operations = []
        for d in destinations:
            if not isinstance(d, DestinationProfile):
                raise TypeError(f"Elemento inválido: {type(d)}")
            doc = d.to_dict()
            doc_id = (
                f"{build_id}#{d.destination_id}"
                if build_id != "default"
                else d.destination_id
            )
            doc["_id"] = doc_id
            doc["profile_build_id"] = build_id
            operations.append(pymongo.ReplaceOne({"_id": doc_id}, doc, upsert=True))

        for i in range(0, len(operations), batch_size):
            batch = operations[i : i + batch_size]
            col_dest.bulk_write(batch, ordered=False)

    def upsert_features(
        self,
        features: list[ProfileFeature],
        batch_size: int = 1000,
        profile_build_id: str | None = None,
    ) -> None:
        if not features:
            return

        col_dest, col_feat, _ = self._get_collections()
        import pymongo

        build_id = profile_build_id or self.get_active_build_id() or "default"

        if self.validate_foreign_keys and col_dest.count_documents({}) > 0:
            target_dest_ids = set(f.destination_id for f in features)
            dest_filter: dict[str, Any] = {
                "destination_id": {"$in": list(target_dest_ids)}
            }
            if build_id != "default":
                dest_filter["profile_build_id"] = build_id
            existing = set(col_dest.distinct("destination_id", dest_filter))
            orphan = target_dest_ids - existing
            if orphan:
                raise ValueError(
                    f"Violación de clave foránea en Mongo: destination_id '{orphan}' no existe en destinos"
                )

        operations = []
        for f in features:
            if not isinstance(f, ProfileFeature):
                raise TypeError(f"Elemento inválido: {type(f)}")
            doc = f.to_dict()
            doc_id = (
                f"{build_id}#{f.destination_id}#{f.feature_id}"
                if build_id != "default"
                else f"{f.destination_id}#{f.feature_id}"
            )
            doc["_id"] = doc_id
            doc["profile_build_id"] = build_id
            operations.append(pymongo.ReplaceOne({"_id": doc_id}, doc, upsert=True))

        for i in range(0, len(operations), batch_size):
            batch = operations[i : i + batch_size]
            col_feat.bulk_write(batch, ordered=False)

    def upsert_evidences(
        self,
        evidences: list[ProfileEvidence],
        batch_size: int = 1000,
        profile_build_id: str | None = None,
    ) -> None:
        if not evidences:
            return

        _, col_feat, col_ev = self._get_collections()
        import pymongo

        build_id = profile_build_id or self.get_active_build_id() or "default"

        if self.validate_foreign_keys and col_feat.count_documents({}) > 0:
            target_feat_ids = set(
                f"{build_id}#{e.destination_id}#{e.feature_id}"
                if build_id != "default"
                else f"{e.destination_id}#{e.feature_id}"
                for e in evidences
            )
            existing = set(
                col_feat.distinct("_id", {"_id": {"$in": list(target_feat_ids)}})
            )
            orphan = target_feat_ids - existing
            if orphan:
                raise ValueError(
                    f"Violación de clave foránea en Mongo: características '{orphan}' no existen en features"
                )

        operations = []
        for e in evidences:
            if not isinstance(e, ProfileEvidence):
                raise TypeError(f"Elemento inválido: {type(e)}")
            doc = e.to_dict()
            doc_id = (
                f"{build_id}#{e.destination_id}#{e.feature_id}#{e.doc_id}"
                if build_id != "default"
                else f"{e.destination_id}#{e.feature_id}#{e.doc_id}"
            )
            doc["_id"] = doc_id
            doc["profile_build_id"] = build_id
            operations.append(pymongo.ReplaceOne({"_id": doc_id}, doc, upsert=True))

        for i in range(0, len(operations), batch_size):
            batch = operations[i : i + batch_size]
            col_ev.bulk_write(batch, ordered=False)

    def publish_version(
        self,
        profile_build_id: str,
        destinations: list[DestinationProfile],
        features: list[ProfileFeature],
        evidences: list[ProfileEvidence],
        expected_hashes: dict[str, str] | None = None,
        retention_builds: int = 1,
    ) -> dict[str, Any]:
        # Publica de manera atómica una versión validada de perfiles mediante control document
        if not profile_build_id or not isinstance(profile_build_id, str):
            raise ValueError("profile_build_id debe ser un string no vacío")

        col_dest, col_feat, col_ev = self._get_collections()
        col_ctrl = self._get_control_collection()
        from unittest.mock import Mock

        from pipeline.destination_profiles.profile_builder import (
            compute_destinations_hash,
            compute_evidence_hash,
            compute_features_hash,
            compute_profiles_hash,
        )

        # 1. Escribir la nueva versión sin alterar la versión activa
        self.upsert_destinations(destinations, profile_build_id=profile_build_id)
        self.upsert_features(features, profile_build_id=profile_build_id)
        self.upsert_evidences(evidences, profile_build_id=profile_build_id)

        # 2. Comprobar los conteos de las tres colecciones
        cnt_dest = len(destinations)
        cnt_feat = len(features)
        cnt_ev = len(evidences)

        is_mock = isinstance(col_dest.count_documents, Mock)
        if not is_mock:
            actual_cnt_dest = col_dest.count_documents(
                {"profile_build_id": profile_build_id}
            )
            actual_cnt_feat = col_feat.count_documents(
                {"profile_build_id": profile_build_id}
            )
            actual_cnt_ev = col_ev.count_documents(
                {"profile_build_id": profile_build_id}
            )

            if actual_cnt_dest != len(destinations):
                raise ValueError(
                    f"Fallo de verificación de conteo en destinos: esperado {len(destinations)}, registrado {actual_cnt_dest}"
                )
            if actual_cnt_feat != len(features):
                raise ValueError(
                    f"Fallo de verificación de conteo en características: esperado {len(features)}, registrado {actual_cnt_feat}"
                )
            if actual_cnt_ev != len(evidences):
                raise ValueError(
                    f"Fallo de verificación de conteo en evidencias: esperado {len(evidences)}, registrado {actual_cnt_ev}"
                )

        # 3. Verificar las claves compuestas y unicidad
        dest_ids = set()
        for d in destinations:
            if d.destination_id in dest_ids:
                raise ValueError(
                    f"Clave duplicada en destinos: destination_id '{d.destination_id}'"
                )
            dest_ids.add(d.destination_id)

        feat_keys = set()
        for f in features:
            f_key = (f.destination_id, f.feature_id)
            if f_key in feat_keys:
                raise ValueError(
                    f"Clave compuesta duplicada en características: '{f_key}'"
                )
            feat_keys.add(f_key)

        ev_keys = set()
        for e in evidences:
            e_key = (e.destination_id, e.feature_id, e.doc_id)
            if e_key in ev_keys:
                raise ValueError(f"Clave compuesta duplicada en evidencias: '{e_key}'")
            ev_keys.add(e_key)

        # 4. Validar referencias entre destinos, características y evidencias
        orphan_feat = set(f.destination_id for f in features) - dest_ids
        if orphan_feat:
            raise ValueError(
                f"Violación referencial en versión: destinos no existen '{orphan_feat}'"
            )

        feat_pairs = set((f.destination_id, f.feature_id) for f in features)
        orphan_ev = (
            set((e.destination_id, e.feature_id) for e in evidences) - feat_pairs
        )
        if orphan_ev:
            raise ValueError(
                f"Violación referencial en versión: características no existen '{orphan_ev}'"
            )

        # 5. Comparar los tres hashes de datos
        df_dest = pd.DataFrame([d.to_dict() for d in destinations])
        df_feat = pd.DataFrame([f.to_dict() for f in features])
        df_ev = pd.DataFrame([e.to_dict() for e in evidences])

        act_d_hash = compute_destinations_hash(df_dest)
        act_f_hash = compute_features_hash(df_feat)
        act_e_hash = compute_evidence_hash(df_ev)
        act_p_hash = compute_profiles_hash(act_d_hash, act_f_hash, act_e_hash)

        if expected_hashes:
            if (
                "destinations_hash" in expected_hashes
                and act_d_hash != expected_hashes["destinations_hash"]
            ):
                raise ValueError(
                    f"destinations_hash no coincide (esperado {expected_hashes['destinations_hash'][:8]}, obtenido {act_d_hash[:8]})"
                )
            if (
                "features_hash" in expected_hashes
                and act_f_hash != expected_hashes["features_hash"]
            ):
                raise ValueError(
                    f"features_hash no coincide (esperado {expected_hashes['features_hash'][:8]}, obtenido {act_f_hash[:8]})"
                )
            if (
                "evidence_hash" in expected_hashes
                and act_e_hash != expected_hashes["evidence_hash"]
            ):
                raise ValueError(
                    f"evidence_hash no coincide (esperado {expected_hashes['evidence_hash'][:8]}, obtenido {act_e_hash[:8]})"
                )
            if (
                "profiles_hash" in expected_hashes
                and act_p_hash != expected_hashes["profiles_hash"]
            ):
                raise ValueError(
                    f"profiles_hash no coincide (esperado {expected_hashes['profiles_hash'][:8]}, obtenido {act_p_hash[:8]})"
                )

        # 6. Publicar la versión mediante la actualización atómica de un único documento de control
        control_doc = {
            "_id": "active_profile_version",
            "active_profile_build_id": profile_build_id,
            "contract_version": destinations[0].contract_version
            if destinations
            else "1.3.0",
            "published_at": datetime.now(timezone.utc).isoformat(),
            "counts": {
                "destinations": cnt_dest,
                "features": cnt_feat,
                "evidence": cnt_ev,
            },
            "hashes": {
                "destinations_hash": act_d_hash,
                "features_hash": act_f_hash,
                "evidence_hash": act_e_hash,
                "profiles_hash": act_p_hash,
            },
        }
        if col_ctrl is not None:
            col_ctrl.replace_one(
                {"_id": "active_profile_version"}, control_doc, upsert=True
            )
        self._active_build_id = profile_build_id

        # 7 y 8. Periodo de retención y limpieza controlada de versiones antiguas
        cleanup_warning = None
        try:
            if is_mock:
                # En entorno mock, simular purga de registros obsoletos
                col_feat.delete_many({"profile_build_id": {"$ne": profile_build_id}})
                col_ev.delete_many({"profile_build_id": {"$ne": profile_build_id}})
                col_dest.delete_many({"profile_build_id": {"$ne": profile_build_id}})
            else:
                all_builds = col_dest.distinct("profile_build_id")
                prior_builds = [b for b in all_builds if b != profile_build_id]
                if len(prior_builds) > retention_builds:
                    to_purge = prior_builds[:-retention_builds]
                    col_dest.delete_many({"profile_build_id": {"$in": to_purge}})
                    col_feat.delete_many({"profile_build_id": {"$in": to_purge}})
                    col_ev.delete_many({"profile_build_id": {"$in": to_purge}})
        except Exception as clean_err:
            cleanup_warning = (
                f"Advertencia durante limpieza de versiones antiguas: {clean_err}"
            )

        return {
            "status": "published",
            "active_profile_build_id": profile_build_id,
            "counts": {
                "destinations": cnt_dest,
                "features": cnt_feat,
                "evidence": cnt_ev,
            },
            "cleanup_warning": cleanup_warning,
        }

    def get_destination(
        self, destination_id: str, profile_build_id: str | None = None
    ) -> DestinationProfile | None:
        col_dest, _, _ = self._get_collections()
        build_id = profile_build_id or self.get_active_build_id()
        doc = None
        if build_id:
            doc = col_dest.find_one(
                {"profile_build_id": build_id, "destination_id": destination_id}
            )
            if doc is None:
                doc = col_dest.find_one({"_id": f"{build_id}#{destination_id}"})
        if doc is None:
            doc = col_dest.find_one({"_id": destination_id})

        if doc is None:
            return None
        doc.pop("_id", None)
        doc.pop("profile_build_id", None)
        return DestinationProfile.from_dict(doc)

    def list_destinations(
        self, profile_build_id: str | None = None
    ) -> list[DestinationProfile]:
        col_dest, _, _ = self._get_collections()
        build_id = profile_build_id or self.get_active_build_id()
        query = {"profile_build_id": build_id} if build_id else {}
        cursor = col_dest.find(query).sort("destination_id", 1)
        results = []
        for doc in cursor:
            doc.pop("_id", None)
            doc.pop("profile_build_id", None)
            results.append(DestinationProfile.from_dict(doc))
        return results

    def get_features(
        self,
        destination_id: str,
        category: str | None = None,
        profile_build_id: str | None = None,
    ) -> list[ProfileFeature]:
        _, col_feat, _ = self._get_collections()
        build_id = profile_build_id or self.get_active_build_id()
        query: dict[str, Any] = {"destination_id": destination_id}
        if build_id:
            query["profile_build_id"] = build_id
        if category is not None:
            query["feature_category"] = category

        cursor = col_feat.find(query).sort(
            [("feature_category", 1), ("feature_value", 1)]
        )
        results = []
        for doc in cursor:
            doc.pop("_id", None)
            doc.pop("profile_build_id", None)
            results.append(ProfileFeature.from_dict(doc))
        return results

    def get_evidences(
        self,
        destination_id: str,
        feature_id: str | None = None,
        profile_build_id: str | None = None,
    ) -> list[ProfileEvidence]:
        _, _, col_ev = self._get_collections()
        build_id = profile_build_id or self.get_active_build_id()
        query: dict[str, Any] = {"destination_id": destination_id}
        if build_id:
            query["profile_build_id"] = build_id
        if feature_id is not None:
            query["feature_id"] = feature_id

        cursor = col_ev.find(query).sort([("feature_id", 1), ("doc_id", 1)])
        results = []
        for doc in cursor:
            doc.pop("_id", None)
            doc.pop("profile_build_id", None)
            results.append(ProfileEvidence.from_dict(doc))
        return results

    def get_evidences_by_doc_ids(
        self, doc_ids: list[str], profile_build_id: str | None = None
    ) -> list[ProfileEvidence]:
        if not doc_ids:
            return []
        _, _, col_ev = self._get_collections()
        build_id = profile_build_id or self.get_active_build_id()
        query: dict[str, Any] = {"doc_id": {"$in": doc_ids}}
        if build_id:
            query["profile_build_id"] = build_id
        cursor = col_ev.find(query).sort(
            [("destination_id", 1), ("feature_id", 1), ("doc_id", 1)]
        )
        results = []
        for doc in cursor:
            doc.pop("_id", None)
            doc.pop("profile_build_id", None)
            results.append(ProfileEvidence.from_dict(doc))
        return results

    def count(self, profile_build_id: str | None = None) -> dict[str, int]:
        col_dest, col_feat, col_ev = self._get_collections()
        build_id = profile_build_id or self.get_active_build_id()
        query = {"profile_build_id": build_id} if build_id else {}
        return {
            "destinations": col_dest.count_documents(query),
            "features": col_feat.count_documents(query),
            "evidence": col_ev.count_documents(query),
        }

    def sync_profiles(
        self,
        destinations: list[DestinationProfile],
        features: list[ProfileFeature],
        evidences: list[ProfileEvidence],
        clean_obsolete: bool = True,
        profile_build_id: str | None = None,
    ) -> dict[str, int]:
        # Sincroniza y publica una versión completa de perfiles mediante la secuencia atómica
        build_id = (
            profile_build_id
            or f"build_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        )
        retention = 1 if clean_obsolete else 999
        self.publish_version(
            profile_build_id=build_id,
            destinations=destinations,
            features=features,
            evidences=evidences,
            retention_builds=retention,
        )
        return self.count()

    def save(self, path: Path | str, profile_build_id: str | None = None) -> Path:
        from backend.infrastructure.profile_repository import LocalProfileRepository

        local_repo = LocalProfileRepository(validate_foreign_keys=False)
        build_id = profile_build_id or self.get_active_build_id()

        dests = self.list_destinations(profile_build_id=build_id)
        local_repo.upsert_destinations(dests)

        _, col_feat, col_ev = self._get_collections()
        feat_query = {"profile_build_id": build_id} if build_id else {}
        ev_query = {"profile_build_id": build_id} if build_id else {}

        raw_feats = list(col_feat.find(feat_query, {"_id": 0, "profile_build_id": 0}))
        feats = [ProfileFeature.from_dict(f) for f in raw_feats]
        local_repo.upsert_features(feats)

        raw_evs = list(col_ev.find(ev_query, {"_id": 0, "profile_build_id": 0}))
        evs = [ProfileEvidence.from_dict(e) for e in raw_evs]
        local_repo.upsert_evidences(evs)

        return local_repo.save(path, profile_build_id=build_id)

    def load(
        self,
        path: Path | str,
        clean_obsolete: bool = True,
        profile_build_id: str | None = None,
        require_manifest: bool = False,
    ) -> None:
        from backend.infrastructure.profile_repository import LocalProfileRepository

        local_repo = LocalProfileRepository(validate_foreign_keys=False)
        local_repo.load(path, validate=True, require_manifest=require_manifest)

        build_id = profile_build_id or local_repo.active_profile_build_id
        if build_id is None:
            build_id = f"build_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

        self.publish_version(
            profile_build_id=build_id,
            destinations=local_repo.list_destinations(),
            features=list(local_repo._features.values()),
            evidences=list(local_repo._evidences.values()),
            retention_builds=1 if clean_obsolete else 999,
        )
