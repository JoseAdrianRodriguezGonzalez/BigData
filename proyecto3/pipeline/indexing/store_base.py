#Interfaz abstracta agnóstica para motores de búsqueda vectorial
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Optional
import numpy as np

from pipeline.indexing.schema import Hit


class VectorStore(ABC):
    # Interfaz agnóstica para motores de almacenamiento e indexación de vectores

    @abstractmethod
    def create(self, dim: int, metric: str = "cosine") -> None:
        # Inicializa o reinicia el almacén con la dimensión y métrica especificadas
        pass

    @abstractmethod
    def upsert(
        self,
        ids: list[str],
        vectors: np.ndarray,
        metadatas: Optional[list[dict[str, Any]]] = None,
    ) -> None:
        # Inserta o actualiza vectores con sus identificadores y metadatos asociados
        pass

    @abstractmethod
    def query(
        self, vector: np.ndarray, k: int = 10, where: Optional[dict[str, Any]] = None
    ) -> list[Hit]:
        # Busca los k vectores más cercanos; retorna lista ordenada de Hit (mayor score = más similar)
        pass

    @abstractmethod
    def get(self, ids: list[str]) -> list[Optional[dict[str, Any]]]:
        # Recupera metadatos y vectores para los identificadores dados
        pass

    @abstractmethod
    def delete(self, ids: list[str]) -> None:
        # Elimina vectores e información asociada para los identificadores dados
        pass

    @abstractmethod
    def count(self) -> int:
        # Retorna el número total de vectores actualmente almacenados
        pass

    @abstractmethod
    def save(self, path: Path | str) -> None:
        # Serializa el índice y su estado en disco
        pass

    @abstractmethod
    def load(self, path: Path | str) -> None:
        # Carga el índice y su estado previamente guardados en disco
        pass
