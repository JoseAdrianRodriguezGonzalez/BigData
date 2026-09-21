from sklearn.linear_model import LogisticRegression
import numpy as np
import recordlinkage


# --------------- Logistic Regression Model --------------- #
def logistic_model():
    return LogisticRegression(max_iter=1000)


# --------------- Fellegi-Sunter (EM) Model --------------- #
class FellegiSunterClassifier:
    def __init__(self):
        self.model = recordlinkage.ECMClassifier()

    def fit(self, X, y=None):
        """
            X: DataFrame containing the features for record linkage.
            y: Optional. Series containing the true labels for supervised learning.
        """
        self.model.fit(X)

    def predict_proba(self, X):
        probs = self.model.prob(X)

        return np.column_stack([1 - probs, probs])