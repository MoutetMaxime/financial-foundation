from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from src.models.classification.mlp import BinaryMLP
from src.utils.log import get_logger

logger = get_logger()

class ModelType:
    LOG: str = "log"
    RF: str = "rf"
    XGB: str = "xgb"
    MLP: str = "mlp"
    LSTM: str = "lstm"


class ClassifierModel:
    def __init__(self, model_type: str):
        self.model_type = model_type
        self.model = None

        if self.model_type == ModelType.LOG:
            self.model = LogisticRegression()
        
        elif self.model_type == ModelType.RF:
            self.model = RandomForestClassifier()
        
        elif self.model_type == ModelType.XGB:
            self.model = XGBClassifier()
        
        elif self.model_type == ModelType.MLP:
            self.model = BinaryMLP(
                input_size=X.shape[1],
                hidden_size=100,
                output_size=1,
                dropout=0.2,
                num_layers=2,
                lr=0.001,
                epochs=100
            )


    def fit(self, X, y):
        self.model.fit(X, y)
    
    def predict(self, X):
        return self.model.predict(X)


class ClassifierModels:
    def __init__(self):
        self.models = []

        for model_type in [ModelType.LOG, ModelType.RF, ModelType.XGB, ModelType.MLP]:
            self.models.append(
                ClassifierModel(model_type)
            )
