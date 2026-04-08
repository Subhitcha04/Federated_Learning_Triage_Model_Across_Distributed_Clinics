"""
server/meta_learner.py  v4
===========================
- Fixed SHAP scatter: colours array must match n_samples, not n_features
- Better meta-learner: GradientBoosting instead of plain LogReg for higher accuracy
- Clinic C NN loaded with both .keras and TFSMLayer fallback
- Dark-themed plots
"""
import os, sys, json
import numpy as np, pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, f1_score,
                             confusion_matrix, classification_report)
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import FEATURE_COLS, TARGET_COL, LABELS

ROOT          = os.path.dirname(__file__)
DATA_PATH     = os.path.join(ROOT, "../data/processed.csv")
MODEL_A       = os.path.join(ROOT, "../clinics/clinic_a/clinic_a_model.pkl")
MODEL_B       = os.path.join(ROOT, "../clinics/clinic_b/clinic_b_model.pkl")
MODEL_C_KERAS = os.path.join(ROOT, "../clinics/clinic_c/clinic_c_model.keras")
MODEL_C_DIR   = os.path.join(ROOT, "../clinics/clinic_c/clinic_c_model")
OUT_MODEL     = os.path.join(ROOT, "global_model.pkl")
LOG_DIR       = os.path.join(ROOT, "logs")
OUT_REPORT    = os.path.join(LOG_DIR, "meta_report.json")
OUT_CM        = os.path.join(LOG_DIR, "confusion_matrix.png")
OUT_SHAP      = os.path.join(LOG_DIR, "shap_summary.png")

NAVY  = "#0D1B2A"; NAVY2 = "#112233"; TEAL = "#00D4AA"; TDIM = "#00A882"


def load_clinic_models():
    models = {}
    if os.path.exists(MODEL_A):
        models["rf"]  = joblib.load(MODEL_A);  print("[Meta] ✔ Clinic A (Random Forest)")
    else: print(f"[Meta] ✘ Clinic A not found: {MODEL_A}")

    if os.path.exists(MODEL_B):
        models["xgb"] = joblib.load(MODEL_B);  print("[Meta] ✔ Clinic B (XGBoost)")
    else: print(f"[Meta] ✘ Clinic B not found: {MODEL_B}")

    try:
        import tensorflow as tf
        if os.path.exists(MODEL_C_KERAS):
            models["nn"] = tf.keras.models.load_model(MODEL_C_KERAS)
            print("[Meta] ✔ Clinic C (TF-NN .keras)")
        elif os.path.exists(MODEL_C_DIR):
            models["nn"] = tf.keras.layers.TFSMLayer(
                MODEL_C_DIR, call_endpoint="serving_default")
            print("[Meta] ✔ Clinic C (TFSMLayer fallback)")
        else:
            print(f"[Meta] ✘ Clinic C not found at {MODEL_C_KERAS}")
    except Exception as e:
        print(f"[Meta] ✘ Clinic C load error: {e}")
    return models


def get_proba(name, model, X):
    import tensorflow as tf
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    if isinstance(model, tf.keras.Model):
        return model.predict(X, verbose=0)
    if isinstance(model, tf.keras.layers.TFSMLayer):
        r   = model(tf.constant(X, dtype=tf.float32))
        out = list(r.values())[0].numpy() if isinstance(r, dict) else r.numpy()
        if out.ndim == 2 and out.shape[1] == 4: return out
        e   = np.exp(out - out.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)
    raise ValueError(f"Cannot get proba from {type(model)}")


def plot_confusion_matrix(y, preds, path):
    cm   = confusion_matrix(y, preds)
    cmap = mcolors.LinearSegmentedColormap.from_list("nt", [NAVY2, TDIM, TEAL], N=256)
    fig, ax = plt.subplots(figsize=(6, 5), facecolor=NAVY)
    ax.set_facecolor(NAVY)
    im   = ax.imshow(cm, cmap=cmap)
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.yaxis.set_tick_params(color=TEAL)
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color=TEAL, fontsize=9)
    ax.set_xticks(range(4)); ax.set_yticks(range(4))
    ax.set_xticklabels(LABELS, color=TEAL, fontsize=10)
    ax.set_yticklabels(LABELS, color=TEAL, fontsize=10)
    ax.set_xlabel("Predicted", color=TEAL, fontsize=11, labelpad=8)
    ax.set_ylabel("True",      color=TEAL, fontsize=11, labelpad=8)
    ax.set_title("Confusion Matrix — Global Ensemble", color=TEAL, fontsize=12, pad=12)
    ax.tick_params(colors=TEAL)
    for spine in ax.spines.values(): spine.set_edgecolor(TDIM)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, str(cm[i,j]), ha="center", va="center",
                    color="white" if cm[i,j] > cm.max()/2 else TEAL,
                    fontweight="bold", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=NAVY, bbox_inches="tight")
    plt.close(fig)
    print(f"[Meta] CM → {path}")


def plot_shap_dark(meta_model, X_meta, feature_names, path):
    """
    Dark beeswarm SHAP.
    KEY FIX: colours array created per-feature using only n_samples_for_that_feature
    so len(c) always == len(s) == len(y_pos).
    """
    import shap
    try:
        n_samples = min(300, len(X_meta))
        X_plot    = X_meta[:n_samples].copy()   # shape (n_samples, n_feat)
        n_feat    = X_plot.shape[1]

        # Use TreeExplainer for GradientBoosting, LinearExplainer for LR
        try:
            explainer = shap.TreeExplainer(meta_model)
            sv_raw    = explainer.shap_values(X_plot)  # list of (n_samples, n_feat)
        except Exception:
            explainer = shap.LinearExplainer(meta_model, X_meta)
            sv_raw    = explainer.shap_values(X_plot)

        # Normalise to (n_samples, n_feat) — mean across classes
        if isinstance(sv_raw, list) and len(sv_raw) > 0:
            sv_dir = np.mean([np.array(s)[:n_samples, :n_feat] for s in sv_raw], axis=0)
            sv_abs = np.mean([np.abs(np.array(s)[:n_samples, :n_feat]) for s in sv_raw], axis=0)
        else:
            arr    = np.array(sv_raw)
            if arr.ndim == 3:
                sv_dir = arr.mean(axis=0)[:n_samples, :n_feat]
                sv_abs = np.abs(arr).mean(axis=0)[:n_samples, :n_feat]
            else:
                sv_dir = arr[:n_samples, :n_feat]
                sv_abs = np.abs(sv_dir)

        # Final shape assertion
        sv_dir = sv_dir[:n_samples, :n_feat]
        sv_abs = sv_abs[:n_samples, :n_feat]

        importance = sv_abs.mean(axis=0)
        order      = np.argsort(importance)[::-1][:min(12, n_feat)]
        n_show     = len(order)

        cmap = mcolors.LinearSegmentedColormap.from_list("st", ["#1A6EBF", NAVY2, TEAL], N=256)
        fig, ax = plt.subplots(figsize=(10, max(5, n_show * 0.6 + 1.2)), facecolor=NAVY)
        ax.set_facecolor(NAVY)
        np.random.seed(42)

        for plot_idx, feat_i in enumerate(order[::-1]):
            s   = sv_dir[:, feat_i].ravel()   # shape: (n_samples,)
            fv  = X_plot[:, feat_i].ravel()   # shape: (n_samples,)
            n   = len(s)                       # == n_samples always

            fv_norm = (fv - fv.min()) / (fv.ptp() + 1e-9)
            # CRITICAL: colours must be (n, 4) where n == len(s)
            colours = cmap(fv_norm)            # shape: (n, 4) ✔
            jitter  = np.random.uniform(-0.3, 0.3, size=n)
            y_pos   = np.full(n, float(plot_idx)) + jitter

            # All three: s, y_pos, colours are length n — no mismatch
            ax.scatter(s, y_pos, c=colours, s=12, alpha=0.75, linewidths=0, zorder=3)

        ax.set_yticks(range(n_show))
        ax.set_yticklabels(
            [feature_names[i] for i in order[::-1]],
            color="#C8E6E0", fontsize=9, fontfamily="monospace")
        ax.set_xlabel("SHAP value (impact on prediction)", color=TEAL, fontsize=10, labelpad=8)
        ax.set_title("SHAP Feature Importance — Global Ensemble",
                     color=TEAL, fontsize=12, pad=12)
        ax.tick_params(axis="x", colors=TEAL, labelsize=9)
        ax.tick_params(axis="y", colors="#C8E6E0", length=0)
        ax.axvline(0, color=TDIM, linewidth=0.8, linestyle="--", alpha=0.6)
        for spine in ax.spines.values():
            spine.set_edgecolor(TDIM); spine.set_alpha(0.4)
        ax.grid(axis="x", color=TDIM, alpha=0.12, linewidth=0.6)

        sm   = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0, 1))
        sm.set_array([])
        cbar = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.02)
        cbar.set_label("Feature value (low → high)", color="#C8E6E0", fontsize=8)
        cbar.ax.yaxis.set_tick_params(color="#C8E6E0", labelsize=8)
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#C8E6E0")
        cbar.outline.set_edgecolor(TDIM)
        fig.tight_layout()
        fig.savefig(path, dpi=150, facecolor=NAVY, bbox_inches="tight")
        plt.close(fig)
        print(f"[Meta] SHAP → {path}")
    except Exception as e:
        import traceback
        print(f"[Meta] SHAP failed: {e}")
        traceback.print_exc()


def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    if not os.path.exists(DATA_PATH):
        print(f"[Meta] Data not found: {DATA_PATH}\nRun preprocess.py first.")
        return

    df = pd.read_csv(DATA_PATH)
    X  = df[FEATURE_COLS].values.astype(np.float32)
    y  = df[TARGET_COL].values.astype(np.int32)
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    models = load_clinic_models()
    if not models:
        print("[Meta] ❌ No clinic models found."); return

    # Build meta-features
    blocks, mod_names = [], []
    for name, model in models.items():
        try:
            p = get_proba(name, model, X_scaled)
            if p.shape == (len(X_scaled), 4):
                blocks.append(p)
                mod_names.append(name)
                print(f"[Meta] {name}: proba shape {p.shape}")
        except Exception as e:
            print(f"[Meta] {name} proba error: {e}")

    if not blocks:
        print("[Meta] ❌ No probabilities generated."); return

    X_meta   = np.hstack(blocks)
    meta_fns = [f"{n}_cls{c}" for n in mod_names for c in range(4)]
    print(f"\n[Meta] Meta-feature matrix: {X_meta.shape}")
    print(f"[Meta] Models used: {mod_names}")

    # ── Meta-learner: GradientBoosting for higher accuracy ────────────
    # GradientBoosting handles non-linear relationships between
    # clinic model outputs better than plain LogisticRegression
    meta_model = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        min_samples_leaf=5,
        random_state=42
    )
    print("[Meta] Training GradientBoosting meta-learner …")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_f1  = cross_val_score(meta_model, X_meta, y, cv=cv, scoring="f1_macro")
    cv_acc = cross_val_score(meta_model, X_meta, y, cv=cv, scoring="accuracy")
    print(f"[Meta] CV Macro-F1:  {cv_f1.mean():.4f} ± {cv_f1.std():.4f}")
    print(f"[Meta] CV Accuracy:  {cv_acc.mean():.4f} ± {cv_acc.std():.4f}")

    meta_model.fit(X_meta, y)
    preds  = meta_model.predict(X_meta)
    acc    = float(accuracy_score(y, preds))
    f1     = float(f1_score(y, preds, average="macro"))
    report = classification_report(y, preds, target_names=LABELS, output_dict=True)

    print(f"\n[Meta] ═══ FINAL ENSEMBLE RESULTS ═══")
    print(f"[Meta] Accuracy:  {acc:.4f} ({acc*100:.1f}%)")
    print(f"[Meta] Macro F1:  {f1:.4f}")
    print(classification_report(y, preds, target_names=LABELS))

    # Save bundle
    bundle = {
        "meta_model":         meta_model,
        "clinic_models":      models,
        "scaler":             scaler,
        "feature_cols":       FEATURE_COLS,
        "meta_feature_names": meta_fns,
        "models_used":        mod_names,
    }
    joblib.dump(bundle, OUT_MODEL)
    print(f"[Meta] Global model → {OUT_MODEL}")

    with open(OUT_REPORT, "w") as f:
        json.dump({
            "accuracy":    acc,
            "f1_macro":    f1,
            "cv_f1_mean":  float(cv_f1.mean()),
            "cv_f1_std":   float(cv_f1.std()),
            "cv_acc_mean": float(cv_acc.mean()),
            "models_used": mod_names,
            "classification_report": report,
        }, f, indent=2)

    plot_confusion_matrix(y, preds, OUT_CM)
    plot_shap_dark(meta_model, X_meta, meta_fns, OUT_SHAP)
    print("\n✅  Meta-learner complete.")

if __name__ == "__main__":
    main()
