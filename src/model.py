from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.metrics import precision_score, recall_score, f1_score
import warnings

# Suppress feature name warnings
warnings.filterwarnings("ignore", category=UserWarning)

class FraudBenchmarker:
    def __init__(self, contamination=0.01):
        self.contamination = contamination
        self.models = {
            "Isolation Forest": IsolationForest(
                contamination=contamination, 
                random_state=42
            ),
            "One-Class SVM": OneClassSVM(
                nu=contamination, 
                kernel='rbf', 
                gamma='scale'
            )
        }
        self.results = {}

    def train_and_eval(self, X, y_true):
        for name, model in self.models.items():
            print(f"Training {name}...")
            model.fit(X)
            
            # Predict
            preds = model.predict(X)
            
            # Convert -1 (Anomaly) to 1, and 1 (Normal) to 0
            y_pred = [1 if p == -1 else 0 for p in preds]
            
            # Calculate Metrics
            self.results[name] = {
                "Precision": precision_score(y_true, y_pred, zero_division=0),
                "Recall": recall_score(y_true, y_pred, zero_division=0),
                "F1-Score": f1_score(y_true, y_pred, zero_division=0)
            }
        return self.results