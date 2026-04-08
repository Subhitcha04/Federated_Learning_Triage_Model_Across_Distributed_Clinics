"""
clinics/clinic_a/fl_client.py
Clinic A — Bangalore | IT Professionals | Random Forest
"""
import os, sys, json
import numpy as np, pandas as pd
import flwr as fl, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config import FEATURE_COLS, TARGET_COL

DATA_PATH  = os.path.join(os.path.dirname(__file__), "../../data/clinic_a.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "clinic_a_model.pkl")
SCALER_PATH= os.path.join(os.path.dirname(__file__), "clinic_a_scaler.pkl")
LOG_PATH   = os.path.join(os.path.dirname(__file__), "../../server/logs/clinic_a.jsonl")

def load_data():
    df = pd.read_csv(DATA_PATH)
    X  = df[FEATURE_COLS].values.astype(np.float32)
    y  = df[TARGET_COL].values.astype(np.int32)
    if len(np.unique(y)) < 2:
        return X, X[:10], y, y[:10]
    return train_test_split(X, y, test_size=0.2, random_state=42,
                            stratify=y if len(np.unique(y)) >= 2 else None)

class ClinicAClient(fl.client.NumPyClient):
    def __init__(self):
        self.X_train, self.X_test, self.y_train, self.y_test = load_data()
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test  = self.scaler.transform(self.X_test)
        joblib.dump(self.scaler, SCALER_PATH)
        self.model = self._build()
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        print(f"[Clinic A] {len(self.X_train)} train / {len(self.X_test)} test")

    def _build(self, n=100):
        return RandomForestClassifier(
            n_estimators=n, max_depth=12, min_samples_split=4,
            class_weight="balanced", random_state=42, n_jobs=-1)

    def get_parameters(self, config):
        if not hasattr(self.model, "feature_importances_"):
            self.model.fit(self.X_train, self.y_train)
        return [self.model.feature_importances_.astype(np.float32)]

    def set_parameters(self, parameters):
        pass  # RF uses importance hints, not direct weight transfer

    def fit(self, parameters, config):
        n = int(config.get("n_estimators", 100))
        self.model = self._build(n)
        self.model.fit(self.X_train, self.y_train)
        joblib.dump(self.model, MODEL_PATH)
        return self.get_parameters(config), len(self.X_train), {"clinic": "A"}

    def evaluate(self, parameters, config):
        if not hasattr(self.model, "feature_importances_"):
            self.model.fit(self.X_train, self.y_train)
        preds = self.model.predict(self.X_test)
        acc = float(accuracy_score(self.y_test, preds))
        f1  = float(f1_score(self.y_test, preds, average="macro", zero_division=0))
        with open(LOG_PATH, "a") as fh:
            fh.write(json.dumps({"round": config.get("round", 0),
                                  "clinic": "A", "accuracy": acc, "f1_macro": f1}) + "\n")
        print(f"[Clinic A] acc={acc:.4f}  f1={f1:.4f}")
        return 1 - acc, len(self.X_test), {"accuracy": acc, "f1_macro": f1}

    def retrain_incremental(self):
        """Called when a new patient is submitted via UI."""
        self.X_train, self.X_test, self.y_train, self.y_test = load_data()
        self.X_train = self.scaler.transform(self.X_train)
        self.X_test  = self.scaler.transform(self.X_test)
        self.model.fit(self.X_train, self.y_train)
        joblib.dump(self.model, MODEL_PATH)
        print(f"[Clinic A] Incremental retrain complete ({len(self.X_train)} rows)")

if __name__ == "__main__":
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=ClinicAClient())
