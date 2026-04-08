"""clinics/clinic_c/retrain.py"""
import os, sys, joblib
import numpy as np, pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config import FEATURE_COLS, TARGET_COL

DATA_PATH   = os.path.join(os.path.dirname(__file__), "../../data/clinic_c.csv")
MODEL_PATH  = os.path.join(os.path.dirname(__file__), "clinic_c_model.keras")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "clinic_c_scaler.pkl")

if __name__ == "__main__":
    if not os.path.exists(DATA_PATH): exit()
    df = pd.read_csv(DATA_PATH)
    X  = df[FEATURE_COLS].values.astype(np.float32)
    y  = df[TARGET_COL].values.astype(np.int32)
    if len(np.unique(y)) < 2: exit()
    scaler = StandardScaler()
    X_sc   = scaler.fit_transform(X)
    inp  = keras.Input(shape=(X_sc.shape[1],))
    x    = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(inp)
    x    = layers.BatchNormalization()(x); x = layers.Dropout(0.3)(x)
    x    = layers.Dense(64, activation="relu", kernel_regularizer=regularizers.l2(1e-4))(x)
    x    = layers.BatchNormalization()(x); x = layers.Dropout(0.3)(x)
    x    = layers.Dense(32, activation="relu")(x)
    out  = layers.Dense(4, activation="softmax")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(X_sc, y, epochs=10, batch_size=32, verbose=0)
    model.save(MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"[Retrain C] Done. {len(df)} rows.")
