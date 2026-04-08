"""
server/aggregator.py — FedAvg server with RL schedule injection
"""
import os, sys, json
import numpy as np
import flwr as fl
from flwr.server.strategy import FedAvg
from flwr.common import parameters_to_ndarrays

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

LOG_DIR          = os.path.join(os.path.dirname(__file__), "logs")
LOG_PATH         = os.path.join(LOG_DIR, "global.jsonl")
RL_SCHEDULE_PATH = os.path.join(os.path.dirname(__file__), "rl_schedule.json")
os.makedirs(LOG_DIR, exist_ok=True)

def load_rl_schedule():
    if os.path.exists(RL_SCHEDULE_PATH):
        with open(RL_SCHEDULE_PATH) as f:
            return {int(k): v for k, v in json.load(f).items()}
    return {r: {"n_estimators": 100+r*10, "max_depth": 6,
                "learning_rate": 0.1, "local_epochs": 5, "batch_size": 32}
            for r in range(1, 11)}

RL_SCHEDULE = load_rl_schedule()

def fit_config(server_round):
    config = RL_SCHEDULE.get(server_round, {})
    config["round"] = server_round
    return config

def evaluate_config(server_round):
    return {"round": server_round}

def weighted_average(metrics):
    total = sum(n for n, _ in metrics)
    acc   = sum(n * m.get("accuracy", 0) for n, m in metrics) / total
    f1    = sum(n * m.get("f1_macro",  0) for n, m in metrics) / total
    with open(LOG_PATH, "a") as fh:
        fh.write(json.dumps({"global_accuracy": acc, "global_f1_macro": f1}) + "\n")
    print(f"[Server] Global acc={acc:.4f}  f1={f1:.4f}")
    return {"accuracy": acc, "f1_macro": f1}

class FedMindStrategy(FedAvg):
    def aggregate_fit(self, server_round, results, failures):
        agg_params, agg_metrics = super().aggregate_fit(server_round, results, failures)
        if agg_params is not None:
            ndarrays = parameters_to_ndarrays(agg_params)
            np.save(os.path.join(LOG_DIR, f"global_weights_r{server_round}.npy"),
                    np.array(ndarrays, dtype=object), allow_pickle=True)
        return agg_params, agg_metrics

if __name__ == "__main__":
    strategy = FedMindStrategy(
        fraction_fit=1.0, fraction_evaluate=1.0,
        min_fit_clients=3, min_evaluate_clients=3, min_available_clients=3,
        on_fit_config_fn=fit_config,
        on_evaluate_config_fn=evaluate_config,
        evaluate_metrics_aggregation_fn=weighted_average,
    )
    print("[Server] Starting FedMind on port 8080 …")
    fl.server.start_server(
        server_address="0.0.0.0:8080",
        config=fl.server.ServerConfig(num_rounds=10),
        strategy=strategy,
    )
