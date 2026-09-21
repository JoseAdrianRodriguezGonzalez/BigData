from abc import ABC, abstractmethod
import optuna

class BaseModel(ABC):
    """Interfaz base para encapsular definicion y 
    busqueda de hiperparametros."""
    
    @abstractmethod
    def sample_params(self, trial: optuna.Trial) -> dict:
        """Define el espacio de busqueda de Optuna 
        y retorna el diccionario de parametros."""
        pass

    @abstractmethod
    def build(self, params: dict):
        """Construye e instancia el estimador 
        listo para entrenar con los parametros dados."""
        pass
