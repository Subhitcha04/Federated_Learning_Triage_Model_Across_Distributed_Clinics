"""
clinics/clinic_a/retrain.py
Incremental retrain for Clinic A triggered when new patient is submitted via UI.
"""
import os, sys, joblib
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config import FEATURE_COLS, TARGET_COL

DATA_PATH   = os.path.join(os.path.dirname(__file__), "../../data/clinic_a.csv")
MODEL_PATH  = os.path.join(os.path.dirname(__file__), "clinic_a_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "clinic_a_scaler.pkl")

if __name__ == "__main__":
    if not os.path.exists(DATA_PATH):
        print("[Retrain A] No data."); exit()
    df = pd.read_csv(DATA_PATH)
    X  = df[FEATURE_COLS].values.astype(np.float32)
    y  = df[TARGET_COL].values.astype(np.int32)
    if len(np.unique(y)) < 2:
        print("[Retrain A] Not enough classes."); exit()
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)
    model  = RandomForestClassifier(
        n_estimators=100, max_depth=12, class_weight="balanced",
        random_state=42, n_jobs=-1)
    model.fit(X_sc, y)
    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[Retrain A] Done. {len(df)} rows. Model saved.")
