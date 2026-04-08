"""
config.py
----------
Shared constants: clinic profiles, feature definitions, population types.
Each clinic has a distinct patient population with different risk distributions.
"""

# ── Feature columns ──────────────────────────────────────────────────
FEATURE_COLS = [
    "phq9_score", "sleep_hours", "isolation_score",
    "age_group", "prior_episodes", "life_event", "self_harm_flag",
]
TARGET_COL   = "crisis_level"
LABELS       = ["Low", "Medium", "High", "Emergency"]

# ── Age group encoding ───────────────────────────────────────────────
AGE_OPTIONS  = ["Under 18", "18-25", "26-35", "36-50", "50+"]

# ── Life event encoding ──────────────────────────────────────────────
EVENT_OPTIONS = [
    "None", "Job loss", "Bereavement", "Breakup",
    "Academic failure", "Family conflict",
    "Health diagnosis", "Financial crisis",
]

# ── Crisis level labels ──────────────────────────────────────────────
CRISIS_MAP = {
    "low": 0, "Low": 0, "LOW": 0,
    "medium": 1, "Medium": 1, "MEDIUM": 1,
    "high": 2, "High": 2, "HIGH": 2,
    "emergency": 3, "Emergency": 3, "EMERGENCY": 3,
}

# ════════════════════════════════════════════════════════════════════
# CLINIC PROFILES — distinct population per clinic
# ════════════════════════════════════════════════════════════════════
CLINIC_PROFILES = {
    "clinic_a": {
        "name":        "Clinic A",
        "city":        "Bangalore",
        "model":       "Random Forest",
        "population":  "IT professionals & software engineers",
        "description": "Urban tech workers aged 26–40. High-stress deadlines, burnout, "
                       "moderate-to-severe depression. PHQ-9 skews high (15–22). "
                       "Sleep deprivation common. Rarely self-harm but high isolation.",
        # Bias parameters — used during synthetic data generation
        "age_bias":    [1, 2, 3],          # 18-25, 26-35, 36-50 dominant
        "phq9_mean":   17,
        "phq9_std":    4,
        "sleep_mean":  5.0,
        "sleep_std":   1.2,
        "isolation_mean": 6.5,
        "self_harm_rate": 0.12,            # 12% flag self-harm
        "crisis_weights": [0.15, 0.35, 0.35, 0.15],  # Low/Med/High/Emerg distribution
        "dominant_events": [0, 1, 7],      # None, Job loss, Financial crisis
        "dominant_diagnosis": "Burnout-induced depression, anxiety disorders",
        "majority_type": "Mid-career IT professionals (26–40)",
    },
    "clinic_b": {
        "name":        "Clinic B",
        "city":        "Hyderabad",
        "model":       "XGBoost",
        "population":  "Students & young adults",
        "description": "College students and early-career adults aged 18–28. "
                       "Academic pressure, first-episode presentations, relationship stress. "
                       "PHQ-9 moderate (10–16). Sleep disrupted. Higher self-harm risk.",
        "age_bias":    [0, 1],             # Under 18, 18-25 dominant
        "phq9_mean":   13,
        "phq9_std":    4,
        "sleep_mean":  5.8,
        "sleep_std":   1.5,
        "isolation_mean": 5.5,
        "self_harm_rate": 0.28,            # 28% flag self-harm (higher in youth)
        "crisis_weights": [0.20, 0.40, 0.28, 0.12],
        "dominant_events": [4, 3, 5],      # Academic failure, Breakup, Family conflict
        "dominant_diagnosis": "First-episode depression, anxiety, relationship trauma",
        "majority_type": "Students and early-career adults (18–28)",
    },
    "clinic_c": {
        "name":        "Clinic C",
        "city":        "Pune",
        "model":       "TF Neural Net",
        "population":  "Chronic & elderly patients",
        "description": "Middle-aged and elderly patients with chronic mental health histories. "
                       "Multiple prior episodes, complex comorbidities. PHQ-9 very high (18–27). "
                       "High self-harm rate, poor sleep, deep social withdrawal.",
        "age_bias":    [3, 4],             # 36-50, 50+ dominant
        "phq9_mean":   20,
        "phq9_std":    4,
        "sleep_mean":  4.2,
        "sleep_std":   1.4,
        "isolation_mean": 7.8,
        "self_harm_rate": 0.38,
        "crisis_weights": [0.10, 0.25, 0.38, 0.27],  # High Emergency proportion
        "dominant_events": [2, 6, 1],      # Bereavement, Health diagnosis, Job loss
        "dominant_diagnosis": "Recurrent major depression, PTSD, chronic anxiety",
        "majority_type": "Middle-aged and elderly with chronic history (36–65+)",
    },
}
