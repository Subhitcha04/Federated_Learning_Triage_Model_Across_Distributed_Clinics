"""clinics/clinic_b/retrain.py"""
import os, sys, joblib
import numpy as np, pandas as pd
from xgboost import XGBClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config import FEATURE_COLS, TARGET_COL

DATA_PATH   = os.path.join(os.path.dirname(__file__), "../../data/clinic_b.csv")
MODEL_PATH  = os.path.join(os.path.dirname(__file__), "clinic_b_model.pkl")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "clinic_b_scaler.pkl")

if __name__ == "__main__":
    if not os.path.exists(DATA_PATH): exit()
    df = pd.read_csv(DATA_PATH)
    X  = df[FEATURE_COLS].values.astype(np.float32)
    y  = df[TARGET_COL].values.astype(np.int32)
    if len(np.unique(y)) < 2: exit()
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)
    model  = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        objective="multi:softprob", num_class=4,
        use_label_encoder=False, eval_metric="mlogloss",
        random_state=42, n_jobs=-1)
    model.fit(X_sc, y, verbose=False)
    joblib.dump(model,  MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[Retrain B] Done. {len(df)} rows.")
