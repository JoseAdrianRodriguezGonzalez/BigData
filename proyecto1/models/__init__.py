from models.classical import SVMModel, BayesGaussModel, BayesMultiModel, LogisticRegressionModel, KNNModel,LinearSVMModel
from models.trees import DecisionTreeModel, RandomForestModel
from models.boosting import AdaBoostModel, GradientBoostModel, XGBoostModel,LightGBMModel,CatBoostModel

MODEL_REGISTRY = {
    'svm': SVMModel,'linearsvm':LinearSVMModel, 'knn': KNNModel, 'adaboost': AdaBoostModel,
    'gradientboost': GradientBoostModel, 'xgboost': XGBoostModel,
    'regresionlogistica': LogisticRegressionModel, 'arbol': DecisionTreeModel,
    'bayesgauss': BayesGaussModel, 'bayesmulti': BayesMultiModel,
    'randomforest': RandomForestModel,'lightgbm':LightGBMModel,'catboost':CatBoostModel
}
