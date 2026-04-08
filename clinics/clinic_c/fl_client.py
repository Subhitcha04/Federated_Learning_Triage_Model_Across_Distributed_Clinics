"""
clinics/clinic_c/fl_client.py
Clinic C — Pune | Chronic & Elderly Patients | TF Neural Network
"""
import os, sys, json
import numpy as np, pandas as pd
import flwr as fl, joblib
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../.."))
from config import FEATURE_COLS, TARGET_COL

DATA_PATH   = os.path.join(os.path.dirname(__file__), "../../data/clinic_c.csv")
MODEL_PATH  = os.path.join(os.path.dirname(__file__), "clinic_c_model.keras")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "clinic_c_scaler.pkl")
LOG_PATH    = os.path.join(os.path.dirname(__file__), "../../server/logs/clinic_c.jsonl")
tf.random.set_seed(42)

def load_data():
    df = pd.read_csv(DATA_PATH)
    X  = df[FEATURE_COLS].values.astype(np.float32)
    y  = df[TARGET_COL].values.astype(np.int32)
    return train_test_split(X, y, test_size=0.2, random_state=42,
                            stratify=y if len(np.unique(y)) >= 2 else None)

def build_model(input_dim):
    inp = keras.Input(shape=(input_dim,))
    x   = layers.Dense(128, activation="relu",
                        kernel_regularizer=regularizers.l2(1e-4))(inp)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.3)(x)
    x   = layers.Dense(64, activation="relu",
                        kernel_regularizer=regularizers.l2(1e-4))(x)
    x   = layers.BatchNormalization()(x)
    x   = layers.Dropout(0.3)(x)
    x   = layers.Dense(32, activation="relu")(x)
    out = layers.Dense(4, activation="softmax")(x)
    m   = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3),
               loss="sparse_categorical_crossentropy",
               metrics=["accuracy"])
    return m

class ClinicCClient(fl.client.NumPyClient):
    def __init__(self):
        self.X_train, self.X_test, self.y_train, self.y_test = load_data()
        self.scaler = StandardScaler()
        self.X_train = self.scaler.fit_transform(self.X_train)
        self.X_test  = self.scaler.transform(self.X_test)
        joblib.dump(self.scaler, SCALER_PATH)
        self.model = build_model(self.X_train.shape[1])
        os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
        print(f"[Clinic C] {len(self.X_train)} train / {len(self.X_test)} test")

    def get_parameters(self, config):
        return self.model.get_weights()

    def set_parameters(self, parameters):
        self.model.set_weights(parameters)

    def fit(self, parameters, config):
        self.set_parameters(parameters)
        self.model.fit(self.X_train, self.y_train,
                       epochs=int(config.get("local_epochs", 5)),
                       batch_size=int(config.get("batch_size", 32)),
                       validation_data=(self.X_test, self.y_test),
                       verbose=0)
        self.model.save(MODEL_PATH)
        return self.get_parameters(config), len(self.X_train), {"clinic": "C"}

    def evaluate(self, parameters, config):
        self.set_parameters(parameters)
        loss, acc = self.model.evaluate(self.X_test, self.y_test, verbose=0)
        preds     = np.argmax(self.model.predict(self.X_test, verbose=0), axis=1)
        f1        = float(f1_score(self.y_test, preds, average="macro", zero_division=0))
        with open(LOG_PATH, "a") as fh:
            fh.write(json.dumps({"round": config.get("round", 0),
                                  "clinic": "C", "accuracy": float(acc),
                                  "f1_macro": f1}) + "\n")
        print(f"[Clinic C] acc={acc:.4f}  f1={f1:.4f}")
        return float(loss), len(self.X_test), {"accuracy": float(acc), "f1_macro": f1}

if __name__ == "__main__":
    fl.client.start_numpy_client(server_address="127.0.0.1:8080", client=ClinicCClient())
