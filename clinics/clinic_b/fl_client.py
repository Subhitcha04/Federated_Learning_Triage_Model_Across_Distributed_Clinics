"""
clinics/clinic_b/fl_client.py
Clinic B — Hyderabad | Students & Young Adults | XGBoost
"""
import os, sys, json
import numpy as np, pandas as pd
import flwr as fl, joblib
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config import FEATURE_COLS, TARGET_COL

DATA_PATH  = os.path.join(os.path.dirname(__file__), "../../data/clinic_b.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "clinic_b_model.pkl")
SCALER_PATH= os.path.join(os.path.dirname(__file__), "clinic_b_scaler.pkl")
LOG_PATH   = os.path.join(os.path.dirname(__file__), "../../server/logs/clinic_b.jsonl")

def load_data():
    df = pd.read_csv(DATA_PATH)
    X  = df[FEATURE_COLS].values.astype(np.float32)
    y  = df[TARGET_COL].values.astype(np.int32)
    return train_test_split(X, y, test_size=0.2, random_state=42,
                            stratify=y if len(np.unique(y)) >= 2 else None)

class ClinicBClient(fl.client.NumPyClient):
    def __init__(self):
        self.X_train, self.X_test, self.y_train, self.y_test = load_data()
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test  = self.scaler.transform(self.X_test)
        joblib.dump(self.scaler, SCALER_PATH)
        self.model = self._build()
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        print(f"[Clinic B] {len(self.X_train)} train / {len(self.X_test)} test")

    def _build(self, n=200, depth=6, lr=0.1):
        return XGBClassifier(
            n_estimators=n, max_depth=depth, learning_rate=lr,
            objective="multi:softprob", num_class=4,
            use_label_encoder=False, eval_metric="mlogloss",
            random_state=42, n_jobs=-1)

    def get_parameters(self, config):
        if not hasattr(self.model, "feature_importances_"):
            self.model.fit(self.X_train, self.y_train, verbose=False)
        return [self.model.feature_importances_.astype(np.float32)]

    def set_parameters(self, parameters):
        pass

    def fit(self, parameters, config):
        n     = int(config.get("n_estimators", 200))
        depth = int(config.get("max_depth", 6))
        lr    = float(config.get("learning_rate", 0.1))
        self.model = self._build(n, depth, lr)
        self.model.fit(self.X_train, self.y_train,
                       eval_set=[(self.X_test, self.y_test)], verbose=False)
        joblib.dump(self.model, MODEL_PATH)
        return self.get_parameters(config), len(self.X_train), {"clinic": "B"}

    def evaluate(self, parameters, config):
        if not hasattr(self.model, "feature_importances_"):
            self.model.fit(self.X_train, self.y_train, verbose=False)
        preds = self.model.predict(self.X_test)
        acc = float(accuracy_score(self.y_test, preds))
        f1  = float(f1_score(self.y_test, preds, average="macro", zero_division=0))
        with open(LOG_PATH, "a") as fh:
            fh.write(json.dumps({"round": config.get("round", 0),
                                  "clinic": "B", "accuracy": acc, "f1_macro": f1}) + "\n")
        print(f"[Clinic B] acc={acc:.4f}  f1={f1:.4f}")
        return 1 - acc, len(self.X_test), {"accuracy": acc, "f1_macro": f1}

if __name__ == "__main__":
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=ClinicBClient())
