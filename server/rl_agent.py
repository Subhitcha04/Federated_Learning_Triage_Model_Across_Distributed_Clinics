"""
server/rl_agent.py — PPO hyperparameter optimiser
"""
import os, sys, json
import numpy as np, pandas as pd
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import FEATURE_COLS, TARGET_COL

DATA_PATH     = os.path.join(os.path.dirname(__file__), "../data/processed.csv")
SCHEDULE_PATH = os.path.join(os.path.dirname(__file__), "rl_schedule.json")
N_ROUNDS = 10

N_EST_CHOICES  = [50, 75, 100, 125, 150, 175, 200]
DEPTH_CHOICES  = [4, 5, 6, 7, 8]
LR_CHOICES     = [0.01, 0.05, 0.1, 0.15, 0.2]
EPOCHS_CHOICES = [3, 5, 7, 10]
BATCH_CHOICES  = [16, 32, 64]

class TriageHyperEnv(gym.Env):
    def __init__(self, X, y):
        super().__init__()
        self.X, self.y = X, y
        self.round, self.prev_f1 = 0, 0.0
        self.action_space = spaces.MultiDiscrete([
            len(N_EST_CHOICES), len(DEPTH_CHOICES), len(LR_CHOICES),
            len(EPOCHS_CHOICES), len(BATCH_CHOICES)])
        self.observation_space = spaces.Box(
            low=np.array([0., 0., 0.], dtype=np.float32),
            high=np.array([1., 1., 1.], dtype=np.float32))
        self.last_action_params = {}

    def _obs(self):
        return np.array([self.round / N_ROUNDS, self.prev_f1, 0.0], dtype=np.float32)

    def step(self, action):
        n_est  = N_EST_CHOICES[action[0]]
        depth  = DEPTH_CHOICES[action[1]]
        lr     = LR_CHOICES[action[2]]
        epochs = EPOCHS_CHOICES[action[3]]
        batch  = BATCH_CHOICES[action[4]]
        clf = RandomForestClassifier(n_estimators=n_est, max_depth=depth,
                                     class_weight="balanced", random_state=42, n_jobs=-1)
        f1 = float(cross_val_score(clf, self.X, self.y, cv=3, scoring="f1_macro").mean())
        self.last_action_params = {"n_estimators": n_est, "max_depth": depth,
                                   "learning_rate": lr, "local_epochs": epochs,
                                   "batch_size": batch}
        self.prev_f1  = f1
        self.round   += 1
        done = self.round >= N_ROUNDS
        print(f"  [RL] R{self.round:02d} n_est={n_est} depth={depth} lr={lr} → F1={f1:.4f}")
        return self._obs(), f1, done, False, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.round, self.prev_f1 = 0, 0.0
        return self._obs(), {}

def main():
    if not os.path.exists(DATA_PATH):
        print(f"[RL] Run preprocess.py first."); return
    df = pd.read_csv(DATA_PATH)
    X  = StandardScaler().fit_transform(df[FEATURE_COLS].values.astype(np.float32))
    y  = df[TARGET_COL].values.astype(np.int32)
    print("[RL] Training PPO agent …")
    env = TriageHyperEnv(X, y)
    check_env(env, warn=True)
    agent = PPO("MlpPolicy", env, verbose=0, learning_rate=3e-4,
                n_steps=N_ROUNDS, batch_size=N_ROUNDS, n_epochs=20, seed=42)
    agent.learn(total_timesteps=N_ROUNDS * 50)
    eval_env = TriageHyperEnv(X, y)
    obs, _   = eval_env.reset()
    schedule = {}
    for r in range(1, N_ROUNDS + 1):
        act, _ = agent.predict(obs, deterministic=True)
        obs, _, done, _, _ = eval_env.step(act)
        schedule[r] = eval_env.last_action_params.copy()
        if done: break
    with open(SCHEDULE_PATH, "w") as f:
        json.dump(schedule, f, indent=2)
    print(f"[RL] Schedule saved → {SCHEDULE_PATH}")

if __name__ == "__main__":
    main()
