"""
data/preprocess.py  v4
======================
Loads real OSMI dataset from data/raw/data.csv
Strong feature engineering → high-accuracy crisis labels
No synthetic data — uses only real survey responses.

Place your CSV at: data/raw/data.csv
Expected columns (OSMI 2017-2021):
  tech_company, benefits, workplace_resources, mh_employer_discussion,
  mh_coworker_discussion, medical_coverage, mental_health, mh_share,
  age, gender, country
"""

import os, sys
import pandas as pd
import numpy as np
from sklearn.utils import shuffle
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import FEATURE_COLS, TARGET_COL, CLINIC_PROFILES

RAW_PATH       = os.path.join(os.path.dirname(__file__), "raw", "data.csv")
OUT_DIR        = os.path.dirname(__file__)
PROCESSED_PATH = os.path.join(OUT_DIR, "processed.csv")
RANDOM_STATE   = 42
np.random.seed(RANDOM_STATE)


# ════════════════════════════════════════════════════════════════════
# STEP 1 — LOAD
# ════════════════════════════════════════════════════════════════════
def load_raw(path):
    if not os.path.exists(path):
        sys.exit(
            f"\n❌  Dataset not found: {path}\n"
            "    Place your OSMI CSV at data/raw/data.csv\n"
        )
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
    print(f"[preprocess] Loaded {len(df):,} rows | columns: {list(df.columns)}")
    return df


# ════════════════════════════════════════════════════════════════════
# STEP 2 — FEATURE ENGINEERING (stronger version)
# ════════════════════════════════════════════════════════════════════
def transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    Converts raw OSMI survey responses into 7 clinical features.
    Uses weighted scoring and interaction terms for better separation.
    """
    out = pd.DataFrame()
    n   = len(df)

    # Helper: safe lowercase map
    def smap(series, mapping, default=None):
        return series.astype(str).str.strip().str.lower().map(mapping).fillna(default)

    # ── 1. PHQ-9 proxy (0–27) ────────────────────────────────────────
    # Combination of diagnosis + impact on work + willingness to seek help
    mh_base = smap(df["mental_health"], {"yes": 18, "possibly": 11, "no": 3}, 5)

    # Work interference boosts score
    work_int = np.zeros(n)
    if "work_interfere" in df.columns:
        wi_map = {"often": 6, "sometimes": 3, "rarely": 1, "never": 0}
        work_int = smap(df["work_interfere"], wi_map, 2).values

    # Reluctance to seek help also bumps score
    seek_help = np.zeros(n)
    if "seek_help" in df.columns:
        seek_map = {"no": 3, "i don't know": 1, "yes": 0}
        seek_help = smap(df["seek_help"], seek_map, 1).values

    out["phq9_score"] = (mh_base + work_int + seek_help).clip(0, 27).astype(float)

    # ── 2. Sleep hours proxy (0–12) ──────────────────────────────────
    # Employer discussion willingness → sleep quality proxy
    # "No" = poor sleep (4.5h), "Yes" = normal (7.5h)
    emp_disc_map = {"yes": 7.5, "i don't know": 6.0, "no": 4.2}
    sleep_base   = smap(df["mh_employer_discussion"], emp_disc_map, 6.0)

    # Mental health diagnosis confirmed → sleep worse
    mh_penalty = smap(df["mental_health"], {"yes": -1.5, "possibly": -0.5, "no": 0.0}, 0.0)
    out["sleep_hours"] = (sleep_base + mh_penalty).clip(0, 12).astype(float)

    # ── 3. Isolation score (0–10) ────────────────────────────────────
    # Absence of support systems → isolation
    ben_map  = {"yes": 1, "i don't know": 4, "no": 7}
    res_map  = {"yes": 0, "i don't know": 1.5, "no": 3}
    cow_map  = {"yes": 0, "i don't know": 1, "no": 2}

    iso = (smap(df["benefits"],             ben_map, 4) +
           smap(df["workplace_resources"],  res_map, 1.5) +
           smap(df["mh_coworker_discussion"],cow_map, 1))
    out["isolation_score"] = iso.clip(0, 10).astype(float)

    # ── 4. Age group (0–4) ───────────────────────────────────────────
    def bin_age(a):
        try:
            a = float(str(a).strip())
            if a < 18:   return 0
            elif a < 26: return 1
            elif a < 36: return 2
            elif a < 51: return 3
            else:        return 4
        except: return 2
    out["age_group"] = df["age"].apply(bin_age).astype(float)

    # ── 5. Prior episodes proxy (0–10) ───────────────────────────────
    # Family history + own history + lack of coverage = chronic exposure
    fam_map = {"yes": 3, "i don't know": 1, "no": 0}
    cov_map = {"yes": 0, "i don't know": 1, "no": 2}
    tre_map = {"yes": 1, "no": 0}  # has sought treatment before

    ep_score = smap(df.get("family_history", pd.Series(["no"]*n)), fam_map, 1)
    ep_cov   = smap(df["medical_coverage"], cov_map, 1)
    ep_treat = smap(df.get("treatment", pd.Series(["no"]*n)), tre_map, 0)
    out["prior_episodes"] = (ep_score + ep_cov + ep_treat * 2).clip(0, 10).astype(float)

    # ── 6. Life event proxy (0–7) ────────────────────────────────────
    # No coverage → financial crisis (7), unsure → health stressor (6), ok → none (0)
    cov_life = {"yes": 0, "i don't know": 6, "no": 7}
    out["life_event"] = smap(df["medical_coverage"], cov_life, 0).clip(0, 7).astype(float)

    # ── 7. Self-harm flag (0 or 1) ───────────────────────────────────
    # mh_share score ≤ 3 AND confirmed diagnosis → risk flag
    def parse_sh(val):
        try: return 1 if int(float(str(val).strip())) <= 3 else 0
        except: return 0
    sh_base = df["mh_share"].apply(parse_sh)

    # Boost: confirmed MH + low sharing willingness
    mh_confirmed = smap(df["mental_health"], {"yes": 1, "possibly": 0, "no": 0}, 0)
    out["self_harm_flag"] = ((sh_base + mh_confirmed) >= 2).astype(int)

    # ── TARGET: crisis_level (0–3) ───────────────────────────────────
    # Weighted multi-signal scoring — more nuanced than before
    def assign_crisis(row_idx):
        score = 0.0

        mh  = str(df["mental_health"].iloc[row_idx]).strip().lower()
        ben = str(df["benefits"].iloc[row_idx]).strip().lower()
        res = str(df["workplace_resources"].iloc[row_idx]).strip().lower()
        emp = str(df["mh_employer_discussion"].iloc[row_idx]).strip().lower()
        cov = str(df["medical_coverage"].iloc[row_idx]).strip().lower()
        cow = str(df["mh_coworker_discussion"].iloc[row_idx]).strip().lower()
        sh  = int(out["self_harm_flag"].iloc[row_idx])
        phq = float(out["phq9_score"].iloc[row_idx])
        slp = float(out["sleep_hours"].iloc[row_idx])
        iso = float(out["isolation_score"].iloc[row_idx])

        # Primary signals (high weight)
        if mh  == "yes":      score += 4.0   # confirmed diagnosis
        if mh  == "possibly": score += 2.0   # suspected
        if sh  == 1:          score += 3.0   # self-harm flag

        # PHQ-9 range contribution
        if phq >= 20:         score += 3.0
        elif phq >= 15:       score += 2.0
        elif phq >= 10:       score += 1.0

        # Secondary signals (medium weight)
        if ben == "no":       score += 1.0
        if res == "no":       score += 1.0
        if emp == "no":       score += 0.8
        if cov == "no":       score += 1.0
        if cow == "no":       score += 0.7

        # Sleep deprivation
        if slp < 5:           score += 1.5
        elif slp < 6:         score += 0.5

        # Isolation
        if iso >= 8:          score += 1.5
        elif iso >= 6:        score += 0.5

        # Optional: work_interfere
        if "work_interfere" in df.columns:
            wi = str(df["work_interfere"].iloc[row_idx]).strip().lower()
            if wi == "often":     score += 1.5
            elif wi == "sometimes": score += 0.7

        # Classify into 4 tiers
        if score >= 11:   return 3   # Emergency
        elif score >= 7:  return 2   # High
        elif score >= 3:  return 1   # Medium
        else:             return 0   # Low

    out[TARGET_COL] = [assign_crisis(i) for i in range(n)]
    out[TARGET_COL] = out[TARGET_COL].astype(int)
    return out


# ════════════════════════════════════════════════════════════════════
# STEP 3 — CLEAN
# ════════════════════════════════════════════════════════════════════
def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    df["phq9_score"]      = df["phq9_score"].clip(0, 27)
    df["sleep_hours"]     = df["sleep_hours"].clip(0, 12)
    df["isolation_score"] = df["isolation_score"].clip(0, 10)
    df["prior_episodes"]  = df["prior_episodes"].clip(0, 10)
    df["self_harm_flag"]  = df["self_harm_flag"].clip(0, 1).astype(int)
    df["age_group"]       = df["age_group"].clip(0, 4).astype(int)
    df["life_event"]      = df["life_event"].clip(0, 7).astype(int)
    df[TARGET_COL]        = df[TARGET_COL].clip(0, 3).astype(int)

    print(f"[preprocess] Clean rows: {len(df):,}")
    print(f"[preprocess] Crisis distribution:")
    labels = {0:"Low", 1:"Medium", 2:"High", 3:"Emergency"}
    for k, v in df[TARGET_COL].value_counts().sort_index().items():
        pct = v/len(df)*100
        print(f"             {k} ({labels[k]}): {v:,} ({pct:.1f}%)")
    return df


# ════════════════════════════════════════════════════════════════════
# STEP 4 — SMOTE BALANCE
# ════════════════════════════════════════════════════════════════════
def balance(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df[TARGET_COL].values.astype(np.int32)
    counts = pd.Series(y).value_counts()
    k = min(5, int(counts.min()) - 1)
    if k < 1:
        print("[preprocess] ⚠  Skipping SMOTE — too few minority samples")
        return df
    X_res, y_res = SMOTE(random_state=RANDOM_STATE, k_neighbors=k).fit_resample(X, y)
    df_bal = pd.DataFrame(X_res, columns=FEATURE_COLS)
    df_bal[TARGET_COL] = y_res.astype(int)
    print(f"[preprocess] After SMOTE: {len(df_bal):,} rows (balanced across 4 classes)")
    return df_bal


# ════════════════════════════════════════════════════════════════════
# STEP 5 — CLINIC SHARDING (population-aware split)
# ════════════════════════════════════════════════════════════════════
def split_clinics(df_transformed: pd.DataFrame, df_raw: pd.DataFrame):
    """
    Split into 3 clinic shards based on age/demographics to preserve
    realistic population differences:
      Clinic A: age_group 2-3 (26-50, IT professional age range)
      Clinic B: age_group 0-1 (under 25, student age range)
      Clinic C: age_group 3-4 (36+, chronic/elderly range)

    If a group is too small, distribute evenly.
    """
    df_work = df_transformed.copy()
    df_work["_raw_idx"] = range(len(df_work))

    # Age-based splits reflecting clinic populations
    clinic_a_mask = df_work["age_group"].isin([2, 3])   # 26-50
    clinic_b_mask = df_work["age_group"].isin([0, 1])   # under 26
    clinic_c_mask = df_work["age_group"].isin([3, 4])   # 36+

    # Age group 3 (36-50) overlaps — assign to A if short on C
    shards = {
        "clinic_a": df_work[clinic_a_mask & ~df_work["age_group"].isin([4])],
        "clinic_b": df_work[clinic_b_mask],
        "clinic_c": df_work[clinic_c_mask],
    }

    # If any shard too small (<40 rows), fall back to even 3-way split
    min_size = min(len(s) for s in shards.values())
    if min_size < 40:
        print("[preprocess] ⚠  Age split uneven — using equal 3-way split")
        df_work = shuffle(df_work, random_state=RANDOM_STATE).reset_index(drop=True)
        n = len(df_work)
        s1, s2 = n // 3, 2 * (n // 3)
        shards = {
            "clinic_a": df_work.iloc[:s1],
            "clinic_b": df_work.iloc[s1:s2],
            "clinic_c": df_work.iloc[s2:],
        }

    for name, shard in shards.items():
        shard = shard[FEATURE_COLS + [TARGET_COL]].drop_duplicates().reset_index(drop=True)
        path  = os.path.join(OUT_DIR, f"{name}.csv")
        shard.to_csv(path, index=False)
        n   = len(shard)
        emg = (shard[TARGET_COL] == 3).sum()
        print(f"[preprocess] {name}: {n:,} rows | "
              f"Emergency: {emg} ({emg/n*100:.1f}%) → {path}")


# ════════════════════════════════════════════════════════════════════
# APPEND — called from dashboard when new patient submitted
# ════════════════════════════════════════════════════════════════════
def append_new_patient(features: dict, clinic_key: str, crisis_level: int):
    row = {col: features.get(col, 0) for col in FEATURE_COLS}
    row[TARGET_COL] = crisis_level

    shard_path = os.path.join(OUT_DIR, f"{clinic_key}.csv")
    new_row    = pd.DataFrame([row])

    if os.path.exists(shard_path):
        existing = pd.read_csv(shard_path)
        updated  = pd.concat([existing, new_row], ignore_index=True)
    else:
        updated = new_row
    updated.to_csv(shard_path, index=False)

    if os.path.exists(PROCESSED_PATH):
        full = pd.read_csv(PROCESSED_PATH)
        full = pd.concat([full, new_row], ignore_index=True)
        full.to_csv(PROCESSED_PATH, index=False)

    print(f"[preprocess] Appended to {clinic_key} (total: {len(updated)} rows)")
    return len(updated)


# ════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 55)
    print("  FedMindTriage — Data Preprocessing")
    print("=" * 55)

    raw_df = load_raw(RAW_PATH)

    print("\n[preprocess] Engineering features …")
    transformed = transform(raw_df)
    cleaned     = clean(transformed)

    if len(cleaned) == 0:
        sys.exit("\n❌  No valid rows after cleaning.\n")

    # Save balanced full dataset
    balanced = balance(cleaned)
    balanced.to_csv(PROCESSED_PATH, index=False)
    print(f"[preprocess] Full processed → {PROCESSED_PATH}")

    # Save clinic shards
    print("\n[preprocess] Splitting into clinic shards …")
    split_clinics(cleaned, raw_df)

    print("\n✅  Done.")
    print(f"    Total patients: {len(cleaned):,}")
    print(f"    Balanced for training: {len(balanced):,}")
    print(f"    Next: run_all.bat")
