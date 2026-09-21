#para la optimizacion de hiperparametros
import string

import optuna

#realmente no se usara, solo es para el tipo de dato
import pandas as pd

#importacion de algoritmos
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.svm import SVC
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier

#para evaluar el modelo
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score

class testbed:
	def __init__(self, dataset:str) -> None:
		
		self.dataset = dataset.lower()
		
		DATASET_MODELOS = {
			"epsilon" : ["svm", "bayesgauss", "regresionlogistica", "knn"],
			"higgs"   : ["gradientboost", "randomforest", "xgboost", "adaboost", "arbol"],
			"kdd"     : ["svm",  "bayesgauss", "arbol", "randomforest"],
			"rlcp"    : ["svm", "bayesgauss", "bayesmulti", "arbol", "randomforest"]
			
		}
		#lista de strings con el nombre de los modelos que puede usar dependiendo del dataset
		self.modelos = DATASET_MODELOS.get(self.dataset, ["knn", "randomforest", "bayesmulti"])
		pass
	#funcion auxiliar de las objetive
	def evaluation(self, model, x_train:pd.DataFrame, y_train:pd.Series, splits:int=5) -> float:
		cv = StratifiedKFold(n_splits=splits, shuffle=True, random_state=42)
		score = cross_val_score(model, x_train, y_train, cv=cv, n_jobs=-1, scoring="f1_weighted").mean()
		return score
	
	# de aqui hasta el siguiente "+++" son donde se debe de ajustar los espacios de busqueda
	
	def objetive_SVM(self, trial, x_train:pd.DataFrame, y_train:pd.Series) -> float:
		c = trial.suggest_float("svm_c", 1e-2, 1e2, log=True)
		#						    ^       ^ aqui
		#							 no cambies estos, esto es le nombre en la variable, si se cambian tienes que cambiarlklos donde se usen
		model = SVC(C=c, probability=True, random_state=42)
		score = self.evaluation(model, x_train, y_train)
		return score
	
	def objetive_Bayes_Gauss(self, trial, x_train:pd.DataFrame, y_train:pd.Series) -> float:
		var_smooth = trial.suggest_float("var_smooth", 1e-11, 1e-2, log=True)
		#						    			^  aqui minimo, maximo
		#eso aplica para todos
		model = GaussianNB(var_smoothing=var_smooth)
		score = self.evaluation(model, x_train, y_train)
		return score
	
	def objetive_Bayes_Multi(self, trial, x_train:pd.DataFrame, y_train:pd.Series) -> float:
		alpha = trial.suggest_float("alpha", 1e-3, 1e1, log=True)
#												^ aqui
		model = MultinomialNB(alpha=alpha)
		score = self.evaluation(model, x_train, y_train)
		return score
	
	def objetive_RandomForest(self, trial, x_train:pd.DataFrame, y_train:pd.Series) -> float:
		n_estimators = trial.suggest_int("n_estimators", 20, 300)
		#						         		^ aqui
		max_depth = trial.suggest_int("max_depth", 6, 20)
		#						    			 ^ aqui
		min_samples_split = trial.suggest_int("min_samples_split", 2, 20)
		#						    			 ^ aqui
		min_samples_leaf = trial.suggest_int("min_samples_leaf", 2, 20)
		#						    			 ^ aqui
		model = RandomForestClassifier(
			n_estimators=n_estimators,
			max_depth=max_depth,
			min_samples_split=min_samples_split,
			min_samples_leaf=min_samples_leaf
		)
		score = self.evaluation(model, x_train, y_train)
		return score
	
	def objetive_AdaBoost(self, trial, x_train:pd.DataFrame, y_train:pd.Series) -> float:
		n_estimators = trial.suggest_int("n_estimators", 20, 300)
		#						    			 ^ aqui
		learning_rate = trial.suggest_float("learning_rate", 1e-3, 1e-1, log=True)
		#						    			 			^ aqui
		
		model = AdaBoostClassifier(
			n_estimators=n_estimators,
			learning_rate=learning_rate
		)
		score = self.evaluation(model, x_train, y_train)
		return score
	
	def objetive_GradientBoost(self, trial, x_train:pd.DataFrame, y_train:pd.Series) -> float:
		n_estimators = trial.suggest_int("n_estimators", 20, 300)
		#						    			 ^ aqui
		learning_rate = trial.suggest_float("learning_rate", 1e-3, 1e-1, log=True)
		#						    			 			^ aqui
		model = GradientBoostingClassifier(
			n_estimators=n_estimators,
			learning_rate=learning_rate
		)
		score = self.evaluation(model, x_train, y_train)
		return score
		
	def objetive_LogisticRegression(self, trial, x_train:pd.DataFrame, y_train:pd.Series) -> float:
		c = trial.suggest_float("C", 1e-3, 1e2, log=True)
		#						    	^ aqui
		max_iter = trial.suggest_int("max_iter", 10, 100)
		#						    		 ^ aqui
		regressor = LogisticRegression(
			C=c,
			max_iter=max_iter
		)
		score = self.evaluation(regressor, x_train, y_train)
		return score
	
	def objetive_DecisionTree(self, trial, x_train:pd.DataFrame, y_train:pd.Series) -> float:
		max_depth = trial.suggest_int("max_depth", 6, 20)
		#						    		 ^ aqui
		min_samples_split = trial.suggest_int("min_samples_split", 2, 20)
		#						    			 ^ aqui
		min_samples_leaf = trial.suggest_int("min_samples_leaf", 1, 5)
		#						    			 ^ aqui
		model = DecisionTreeClassifier(
			max_depth=max_depth,
			min_samples_split=min_samples_split,
			min_samples_leaf=min_samples_leaf
		)
		score = self.evaluation(model, x_train, y_train)
		return score
	
	def objetive_KNN(self, trial, x_train:pd.DataFrame, y_train:pd.Series) -> float:
		n_neighbors = trial.suggest_int("n_neighbors", 1, 31, step=2)
		#						    			 ^ aqui
		distances = trial.suggest_categorical("distances", ["euclidean", "manhattan", "chebyshev", "hamming", "cosine"])
		#						    			 				^ aqui puedes agregar o quitar distancias
		model = KNeighborsClassifier(
			n_neighbors=n_neighbors,
			metric=distances
		)
		score = self.evaluation(model, x_train, y_train)
		return score
		
	def objetive_XGBoost(self, trial, x_train:pd.DataFrame, y_train:pd.Series) -> float:
		max_depth = trial.suggest_int("max_depth", 6, 20)
		#						    			 ^ aqui
		learning_rate = trial.suggest_float("learning_rate", 1e-3, 1e-1, log=True)
		#						    			 			^ aqui
		n_estimators = trial.suggest_int("n_estimators", 2, 30)
		#						    			 	^ aqui
		model = XGBClassifier(
			max_depth=max_depth,
			learning_rate=learning_rate,
			n_estimators=n_estimators
		)
		score = self.evaluation(model, x_train, y_train)
		return score
	# +++
	def _objetive_map(self):
		return {
			'svm': self.objetive_SVM,
			'knn': self.objetive_KNN,
			'adaboost': self.objetive_AdaBoost,
			'gradientboost': self.objetive_GradientBoost,
			'xgboost': self.objetive_XGBoost,
			'regresionlogistica': self.objetive_LogisticRegression,
			'arbol': self.objetive_DecisionTree,
			'bayesgauss': self.objetive_Bayes_Gauss,
			'bayesmulti': self.objetive_Bayes_Multi,
			'randomforest': self.objetive_RandomForest
		}
	
	def run(self, x_train:pd.DataFrame, y_train:pd.Series, n_trials:int = 50):
		#aqui toda via falta el menú
		map = self._objetive_map()
		self.results = {}
		
		for model in self.modelos:
			aux = model
			if aux not in map.keys():
				continue
			study = optuna.create_study(
				direction="maximize"
			)
			study.optimize(
				lambda trial, m=aux: map[m](trial, x_train, y_train),
				n_trials=n_trials
			)
			self.results[model] = {
				"score": study.best_value,
				"params": study.best_params,
				"study": study
			}
		
	#si se quiere hacer que esta funcion regrese solo como un diccionario se debe de cambiar
	#los nombres en las funciones objetive, por ejemplo, cambiar en trial.suggest_categorical("distances", etc)
	#por trial.suggest_categorical("metric", etc), si no se trendria que mapear manualmente cada uno y de
	#nada serviria la funcion
	def _build_model(self, model_name:str, params:dict):
		"""
		
		:param model_name: nombre del modelo que se quiere reconstruir
		:param params: mejores parametros del modelo a reconstruir
		:return: el modelo reconstruido
		"""
		name = model_name.lower()
		
		if name == "svm":
			return SVC(C=params["svm_c"], probability=True, random_state=42)
		
		elif name == "bayesgauss":
			return GaussianNB(var_smoothing=params["var_smooth"])
		
		elif name == "bayesmulti":
			return MultinomialNB(alpha=params["alpha"])
		
		elif name == "randomforest":
			return RandomForestClassifier(
				n_estimators=params["n_estimators"],
				max_depth=params["max_depth"],
				min_samples_split=params["min_samples_split"],
				min_samples_leaf=params["min_samples_leaf"],
				random_state=42
			)
		
		elif name == "adaboost":
			return AdaBoostClassifier(
				n_estimators=params["n_estimators"],
				learning_rate=params["learning_rate"],
				random_state=42
			)
		
		elif name == "gradientboost":
			return GradientBoostingClassifier(
				n_estimators=params["n_estimators"],
				learning_rate=params["learning_rate"],
				random_state=42
			)
		
		elif name == "regresionlogistica":
			return LogisticRegression(
				C=params["C"],
				max_iter=params["max_iter"],
				random_state=42
			)
		
		elif name == "arbol":
			return DecisionTreeClassifier(
				max_depth=params["max_depth"],
				min_samples_split=params["min_samples_split"],
				min_samples_leaf=params["min_samples_leaf"],
				random_state=42
			)
		
		elif name == "knn":
			return KNeighborsClassifier(
				n_neighbors=params["n_neighbors"],
				metric=params["distances"]
			)
		
		elif name == "xgboost":
			return XGBClassifier(
				max_depth=params["max_depth"],
				learning_rate=params["learning_rate"],
				n_estimators=params["n_estimators"],
				eval_metric="logloss",
				random_state=42
			)
	
	def return_bests_models(self) -> dict:
		"""
		se encarga de construir el mejor modelo de cada uno con sus parametros
		NO VAN ENTRENADOS
		:return: diccionarion de mejores modelos entrenados
		"""
		models = {}
		for model, info in self.results.items():
			best_model = self._build_model(
				model,
				info["params"]
			)
			models[model] = best_model
		return models