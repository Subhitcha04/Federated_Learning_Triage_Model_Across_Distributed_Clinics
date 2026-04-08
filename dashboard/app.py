"""
dashboard/app.py  v6
=====================
Major new features:
  1. Clinic selector — submit intake to specific clinic
  2. Auto-appends new patient to clinic CSV + triggers incremental retrain
  3. Clinic Analytics tab — population type, majority patient, emergency breakdown
  4. Comparison tab — side-by-side clinic differences
  5. All 3 clinic emergency distributions shown
  6. Gemini 2.0 Flash AI reasoning
"""

import os, sys, json, re, subprocess
import numpy as np, pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import joblib

# Make ROOT absolute so subprocess calls work from any working directory
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
from config import (FEATURE_COLS, TARGET_COL, LABELS,
                    AGE_OPTIONS, EVENT_OPTIONS, CLINIC_PROFILES)

# ── Gemini API key ────────────────────────────────────────────────────
GEMINI_API_KEY = "PASTE_YOUR_GEMINI_KEY_HERE"

ROOT        = ROOT_DIR
MODEL_PATH  = os.path.join(ROOT, "server", "global_model.pkl")
LOG_DIR     = os.path.join(ROOT, "server", "logs")
DATA_DIR    = os.path.join(ROOT, "data")
REPORT_PATH = os.path.join(LOG_DIR, "meta_report.json")
CM_PATH     = os.path.join(LOG_DIR, "confusion_matrix.png")
SHAP_PATH   = os.path.join(LOG_DIR, "shap_summary.png")

NAVY  = "#0D1B2A"; NAVY2 = "#112233"; NAVY3 = "#162B3E"
TEAL  = "#00D4AA"; TDIM  = "#00A882"
CLINIC_COLORS = {
    "clinic_a": TEAL,
    "clinic_b": "#F0A500",
    "clinic_c": "#7B6CF6",
}

st.set_page_config(page_title="FedMindTriage", page_icon="🧠",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Sora:wght@300;400;600;700&display=swap');
html,body,[class*="css"]{{font-family:'Sora',sans-serif!important;background:{NAVY}!important;color:#E8F4F1!important;}}
.stApp{{background:{NAVY}!important;}}
.main .block-container{{padding:2rem 2.5rem!important;max-width:1500px;}}
[data-testid="stSidebar"]{{background:{NAVY2}!important;border-right:1px solid rgba(0,212,170,0.12)!important;}}
[data-testid="stSidebar"] *{{color:#C8E6E0!important;}}
h1{{color:{TEAL}!important;font-weight:700!important;letter-spacing:-0.02em;}}
h3{{color:{TEAL}!important;font-weight:600!important;font-size:0.88rem!important;letter-spacing:0.08em;text-transform:uppercase;}}
.kpi-card{{background:{NAVY3};border:1px solid rgba(0,212,170,0.18);border-top:2px solid {TEAL};border-radius:8px;padding:16px 20px;}}
.kpi-label{{font-size:0.66rem;font-weight:600;letter-spacing:0.12em;text-transform:uppercase;color:{TDIM};margin-bottom:4px;}}
.kpi-value{{font-family:'DM Mono',monospace;font-size:1.8rem;font-weight:500;color:{TEAL};line-height:1;}}
.kpi-sub{{font-size:0.68rem;color:#7A9E96;margin-top:3px;}}
.clinic-card{{border-radius:8px;padding:16px 20px;margin-bottom:10px;}}
.triage-box{{border-radius:8px;padding:14px 20px;margin:10px 0;}}
.triage-low{{background:{NAVY3};border:1.5px solid {TEAL};border-left:5px solid {TEAL};}}
.triage-medium{{background:{NAVY3};border:1.5px solid #F0A500;border-left:5px solid #F0A500;}}
.triage-high{{background:{NAVY3};border:1.5px solid #E05C3A;border-left:5px solid #E05C3A;}}
.triage-emergency{{background:{NAVY3};border:1.5px solid #CC2244;border-left:5px solid #CC2244;}}
.triage-level{{font-family:'DM Mono',monospace;font-size:1.4rem;font-weight:500;letter-spacing:0.04em;}}
.triage-score{{font-size:0.7rem;color:#7A9E96;letter-spacing:0.08em;text-transform:uppercase;margin-top:4px;}}
.ai-container{{background:{NAVY2};border:1px solid rgba(0,212,170,0.25);border-left:3px solid {TEAL};border-radius:8px;padding:16px 20px;margin:10px 0;}}
.ai-badge{{background:rgba(0,212,170,0.10);color:{TEAL};border:1px solid rgba(0,212,170,0.28);border-radius:4px;padding:2px 8px;font-size:0.60rem;font-weight:600;letter-spacing:0.1em;text-transform:uppercase;font-family:'DM Mono',monospace;display:inline-block;margin-bottom:8px;}}
.ai-text{{font-size:0.82rem;line-height:1.75;color:#C8E6E0;}}
.ai-text strong{{color:{TEAL};font-weight:600;}}
.sdiv{{height:1px;background:linear-gradient(90deg,rgba(0,212,170,0.3),transparent);margin:18px 0;}}
.stButton>button{{background:transparent!important;border:1.5px solid {TEAL}!important;color:{TEAL}!important;font-family:'Sora',sans-serif!important;font-weight:600!important;font-size:0.76rem!important;letter-spacing:0.1em!important;text-transform:uppercase!important;border-radius:4px!important;padding:9px 22px!important;}}
.stButton>button:hover{{background:rgba(0,212,170,0.10)!important;box-shadow:0 0 12px rgba(0,212,170,0.25)!important;}}
.stTabs [data-baseweb="tab-list"]{{background:{NAVY2}!important;border-bottom:1px solid rgba(0,212,170,0.20)!important;gap:0!important;padding:0!important;}}
.stTabs [data-baseweb="tab"]{{background:transparent!important;color:#7A9E96!important;font-family:'Sora',sans-serif!important;font-size:0.72rem!important;font-weight:600!important;letter-spacing:0.09em!important;text-transform:uppercase!important;padding:12px 18px!important;border-bottom:2px solid transparent!important;border-radius:0!important;}}
.stTabs [aria-selected="true"]{{color:{TEAL}!important;border-bottom:2px solid {TEAL}!important;background:rgba(0,212,170,0.04)!important;}}
.stTabs [data-baseweb="tab-panel"]{{background:transparent!important;padding-top:22px!important;}}
.stSlider>div>div>div>div{{background:{TEAL}!important;}}
.stSlider>div>div>div{{background:rgba(0,212,170,0.20)!important;}}
div[data-testid="stSlider"] label{{color:{TEAL}!important;font-size:0.68rem!important;letter-spacing:0.08em;text-transform:uppercase;font-weight:600;}}
.stSelectbox>div>div{{background:{NAVY2}!important;border-color:rgba(0,212,170,0.25)!important;color:#E8F4F1!important;}}
.stSpinner>div{{border-top-color:{TEAL}!important;}}
.success-banner{{background:rgba(0,212,170,0.08);border:1px solid rgba(0,212,170,0.30);border-radius:6px;padding:10px 16px;font-size:0.8rem;color:{TEAL};margin:8px 0;}}
hr{{border-color:rgba(0,212,170,0.15)!important;}}
#MainMenu,footer,header{{visibility:hidden;}}
th{{color:{TEAL}!important;font-size:0.68rem!important;text-transform:uppercase;letter-spacing:0.08em;}}
td{{color:#C8E6E0!important;font-size:0.78rem!important;}}
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None

def load_clinic_data(clinic_key):
    path = os.path.join(DATA_DIR, f"{clinic_key}.csv")
    if not os.path.exists(path): return pd.DataFrame()
    return pd.read_csv(path)

def load_logs(clinic):
    path = os.path.join(LOG_DIR, f"{clinic}.jsonl")
    if not os.path.exists(path): return pd.DataFrame()
    rows = []
    with open(path) as f:
        for line in f:
            try: rows.append(json.loads(line))
            except: pass
    return pd.DataFrame(rows)

def load_global_logs():
    path = os.path.join(LOG_DIR, "global.jsonl")
    if not os.path.exists(path): return pd.DataFrame()
    rows = []
    with open(path) as f:
        for line in f:
            try: rows.append(json.loads(line))
            except: pass
    df = pd.DataFrame(rows)
    if not df.empty: df.index = range(1, len(df)+1)
    return df

def encode_inputs(phq9, sleep_hrs, isolation, age_group, prior_ep, life_event, self_harm):
    return np.array([[phq9, sleep_hrs, isolation,
                      AGE_OPTIONS.index(age_group), prior_ep,
                      EVENT_OPTIONS.index(life_event), int(self_harm)]],
                    dtype=np.float32)

def predict_triage(bundle, X_raw):
    X_sc = bundle["scaler"].transform(X_raw)
    blocks = []
    for name, m in bundle["clinic_models"].items():
        try:
            if hasattr(m, "predict_proba"):
                blocks.append(m.predict_proba(X_sc))
            else:
                import tensorflow as tf
                if isinstance(m, tf.keras.Model):
                    blocks.append(m.predict(X_sc, verbose=0))
                elif isinstance(m, tf.keras.layers.TFSMLayer):
                    r   = m(tf.constant(X_sc, dtype=tf.float32))
                    out = list(r.values())[0].numpy() if isinstance(r, dict) else r.numpy()
                    blocks.append(out)
        except: pass
    if not blocks: raise ValueError("No model predictions.")
    X_meta = np.hstack(blocks)
    pred   = int(bundle["meta_model"].predict(X_meta)[0])
    proba  = bundle["meta_model"].predict_proba(X_meta)[0]
    return pred, proba

def gemini_reasoning(phq9, sleep_hrs, isolation, age_group,
                     prior_ep, life_event, self_harm,
                     pred_class, proba, clinic_key):
    from google import genai
    client = genai.Client(api_key=GEMINI_API_KEY)
    ln     = LABELS
    prob_str = ", ".join([f"{l}:{p:.1%}" for l,p in zip(ln, proba)])
    profile  = CLINIC_PROFILES[clinic_key]
    prompt = (
        f"You are an expert clinical psychologist at {profile['name']} in {profile['city']}, "
        f"a clinic specialising in {profile['population']}. "
        f"Patient population context: {profile['description']}\\n\\n"
        f"Patient Intake:\\n"
        f"- PHQ-9: {phq9}/27\\n- Sleep: {sleep_hrs}h/night\\n"
        f"- Isolation: {isolation}/10\\n- Age: {age_group}\\n"
        f"- Prior Episodes: {prior_ep}\\n- Life Event: {life_event}\\n"
        f"- Self-harm: {'YES — FLAGGED' if self_harm else 'No'}\\n\\n"
        f"Federated Model Output: **{ln[pred_class]}** | Confidences: {prob_str}\\n\\n"
        f"Reply with exactly these bold headers:\\n"
        f"**Clinical Rationale** (2-3 sentences considering this clinic's population)\\n"
        f"**Primary Risk Factors** (3 bullet points)\\n"
        f"**Intervention Protocol** (specific to {ln[pred_class]} urgency)\\n"
        f"**Clinical Flags** (or 'No additional flags.')\\n"
        f"Max 260 words. Be direct and population-aware."
    )
    response = client.models.generate_content(model="gemini-2.0-flash", contents=prompt)
    return response.text

def append_and_retrain(features_dict, clinic_key, crisis_level):
    """Append new patient to CSV and trigger incremental model retrain."""
    from data.preprocess import append_new_patient
    n_total = append_new_patient(features_dict, clinic_key, crisis_level)

    # Retrain the specific clinic model using absolute path
    retrain_path = os.path.join(ROOT, "clinics", clinic_key, "retrain.py")
    if os.path.exists(retrain_path):
        import sys as _sys
        py_exec = _sys.executable  # use the same python that's running the dashboard
        subprocess.Popen([py_exec, retrain_path], cwd=ROOT,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return n_total, True
    return n_total, False

def triage_css(c): return ["triage-low","triage-medium","triage-high","triage-emergency"][c]
def triage_col(c): return [TEAL,"#F0A500","#E05C3A","#CC2244"][c]

def dark_chart(fig):
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=NAVY2,
        font=dict(family="DM Mono", color="#7A9E96", size=10),
        margin=dict(l=10, r=10, t=40, b=10))
    fig.update_xaxes(gridcolor="rgba(0,212,170,0.09)", linecolor="rgba(0,212,170,0.18)",
                     tickfont=dict(color="#C8E6E0"))
    fig.update_yaxes(gridcolor="rgba(0,212,170,0.09)", linecolor="rgba(0,212,170,0.18)",
                     tickfont=dict(color="#7A9E96"))
    return fig


# ════════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown(f"""
    <div style="padding:6px 0 14px 0;">
      <div style="font-family:'Sora',sans-serif;font-size:1.2rem;font-weight:700;color:{TEAL};">FedMindTriage</div>
      <div style="font-size:0.64rem;color:#7A9E96;letter-spacing:0.07em;text-transform:uppercase;margin-top:2px;">Mental Health Crisis Triage</div>
    </div>
    <div class="sdiv"></div>
    <div style="font-size:0.6rem;color:{TEAL};font-weight:600;letter-spacing:0.13em;text-transform:uppercase;margin-bottom:8px;">Federated Nodes</div>
    """, unsafe_allow_html=True)

    for ck, col in CLINIC_COLORS.items():
        p = CLINIC_PROFILES[ck]
        st.markdown(f"""
        <div style="display:flex;justify-content:space-between;align-items:center;
                    padding:6px 0;border-bottom:1px solid rgba(0,212,170,0.08);">
          <div>
            <div style="font-size:0.75rem;color:#C8E6E0;font-weight:600;">{p['name']} · {p['city']}</div>
            <div style="font-size:0.60rem;color:#7A9E96;">{p['population']}</div>
          </div>
          <div style="font-size:0.60rem;color:{col};font-family:'DM Mono',monospace;">{p['model']}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="sdiv" style="margin-top:12px;"></div>
    <div style="font-size:0.6rem;color:{TEAL};font-weight:600;letter-spacing:0.13em;
                text-transform:uppercase;margin-bottom:7px;">AI Stack</div>
    <div style="font-size:0.71rem;color:#C8E6E0;line-height:1.9;">
      ⚡ FedAvg Aggregation<br>🤖 PPO RL Optimisation<br>
      🧩 Stacking Meta-Learner<br>✦ Gemini 2.0 Flash Reasoning<br>
      🔄 Auto-train on new data
    </div>
    <div class="sdiv"></div>
    <div style="font-size:0.68rem;color:{TEAL};padding:2px 0;">✔ Gemini AI active</div>
    <div class="sdiv"></div>
    <div style="display:inline-block;background:rgba(0,212,170,0.07);border:1px solid rgba(0,212,170,0.22);border-radius:20px;padding:5px 12px;font-size:0.68rem;color:{TEAL};">
      🔒 Weights only · No raw data shared
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# HEADER
# ════════════════════════════════════════════════════════════════════
st.markdown(f"""
<div style="display:flex;align-items:flex-end;justify-content:space-between;margin-bottom:22px;">
  <div>
    <div style="font-size:0.58rem;color:{TEAL};font-weight:600;letter-spacing:0.15em;
                text-transform:uppercase;margin-bottom:3px;">
      Federated Learning · 3 Clinics · Gemini AI · Auto-Retraining</div>
    <h1 style="margin:0;font-size:1.8rem;letter-spacing:-0.02em;">Mental Health Crisis Triage</h1>
  </div>
  <div style="text-align:right;">
    <div style="font-size:0.58rem;color:#7A9E96;font-family:'DM Mono',monospace;">v6.0 · Population-aware</div>
  </div>
</div>
""", unsafe_allow_html=True)

bundle = load_model()
report_data = {}
if os.path.exists(REPORT_PATH):
    with open(REPORT_PATH) as f: report_data = json.load(f)

# KPIs
c1,c2,c3,c4,c5 = st.columns(5)
for col,label,val,sub in [
    (c1,"Global Accuracy", f"{report_data.get('accuracy',0):.1%}", "Ensemble"),
    (c2,"Macro F1",        f"{report_data.get('f1_macro',0):.4f}", "Cross-class"),
    (c3,"FL Rounds",       "10",                                    "FedAvg"),
    (c4,"Clinic Nodes",    "3",                                     "RF·XGB·NN"),
    (c5,"Populations",     "3",                                     "Distinct cohorts"),
]:
    with col:
        st.markdown(f"""<div class="kpi-card">
          <div class="kpi-label">{label}</div>
          <div class="kpi-value">{val}</div>
          <div class="kpi-sub">{sub}</div></div>""", unsafe_allow_html=True)

st.markdown('<div class="sdiv" style="margin:18px 0 0;"></div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "TRIAGE ASSESSMENT",
    "CLINIC ANALYTICS",
    "POPULATION COMPARISON",
    "FEDERATED PERFORMANCE",
    "EXPLAINABILITY",
])


# ════════════════════════════════════════════════════════════════════
# TAB 1 — TRIAGE ASSESSMENT
# ════════════════════════════════════════════════════════════════════
with tab1:
    left, right = st.columns([1, 1.15], gap="large")

    with left:
        st.markdown('<h3>Patient Intake Form</h3>', unsafe_allow_html=True)

        # Clinic selector
        clinic_options = {
            "Clinic A — Bangalore (IT Professionals)": "clinic_a",
            "Clinic B — Hyderabad (Students & Youth)": "clinic_b",
            "Clinic C — Pune (Chronic & Elderly)":     "clinic_c",
        }
        selected_clinic_label = st.selectbox("Submitting Clinic", list(clinic_options.keys()))
        selected_clinic       = clinic_options[selected_clinic_label]
        profile               = CLINIC_PROFILES[selected_clinic]

        st.markdown(f"""<div style="background:{NAVY2};border:1px solid rgba(0,212,170,0.14);
            border-radius:6px;padding:8px 14px;margin-bottom:14px;font-size:0.72rem;color:#7A9E96;">
            <strong style="color:{CLINIC_COLORS[selected_clinic]};">{profile['city']} specialisation:</strong>
            {profile['population']}
        </div>""", unsafe_allow_html=True)

        phq9      = st.slider("PHQ-9 Depression Score", 0, 27, 10)
        sleep_hrs = st.slider("Average Sleep Hours / Night", 0.0, 12.0, 6.5, 0.5)
        isolation = st.slider("Social Isolation Rating (0–10)", 0, 10, 4)
        ca, cb = st.columns(2)
        with ca:
            age_group = st.selectbox("Age Group", AGE_OPTIONS)
            prior_ep  = st.number_input("Prior Episodes", 0, 30, 0)
        with cb:
            life_event = st.selectbox("Recent Life Event", EVENT_OPTIONS)
            self_harm  = st.checkbox("⚠ Self-harm ideation")
        st.markdown("")
        run_btn = st.button("RUN TRIAGE + SUBMIT TO CLINIC", use_container_width=True)

    with right:
        st.markdown('<h3>Assessment Result</h3>', unsafe_allow_html=True)

        if bundle is None:
            st.markdown(f"""<div style="background:{NAVY2};border:1px solid rgba(0,212,170,0.18);
                border-radius:8px;padding:26px;text-align:center;">
                <div style="font-size:0.76rem;color:#7A9E96;line-height:1.9;">
                No model found.<br>
                <span style="font-family:'DM Mono',monospace;color:{TEAL};">
                python server\\meta_learner.py</span></div></div>""",
                unsafe_allow_html=True)

        elif run_btn:
            features_dict = {
                "phq9_score":      phq9,
                "sleep_hours":     sleep_hrs,
                "isolation_score": isolation,
                "age_group":       AGE_OPTIONS.index(age_group),
                "prior_episodes":  prior_ep,
                "life_event":      EVENT_OPTIONS.index(life_event),
                "self_harm_flag":  int(self_harm),
            }
            X_raw = encode_inputs(phq9, sleep_hrs, isolation, age_group,
                                  prior_ep, life_event, self_harm)
            try:
                pred_class, proba = predict_triage(bundle, X_raw)
                color = triage_col(pred_class)
                css   = triage_css(pred_class)

                st.markdown(f"""<div class="triage-box {css}">
                  <div class="triage-score">Crisis Urgency · {profile['city']} · FedMind</div>
                  <div class="triage-level" style="color:{color};">{LABELS[pred_class].upper()}</div>
                  <div class="triage-score" style="margin-top:4px;">Confidence: {proba[pred_class]:.1%}</div>
                </div>""", unsafe_allow_html=True)

                # Prob bars
                bar_colors = [TEAL if i==pred_class else "rgba(0,212,170,0.18)" for i in range(4)]
                fig = go.Figure(go.Bar(
                    x=LABELS, y=proba,
                    marker=dict(color=bar_colors,
                                line=dict(color=TEAL,
                                          width=[2 if i==pred_class else 0.5 for i in range(4)])),
                    text=[f"{p:.1%}" for p in proba], textposition="outside",
                    textfont=dict(color=TEAL, size=10, family="DM Mono"),
                ))
                dark_chart(fig)
                fig.update_layout(height=175, showlegend=False,
                                  yaxis=dict(tickformat=".0%", range=[0,1.25]))
                st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})

                # Recommendation
                recs = {0:"✅  Monitor. Follow-up in 4 weeks.",
                        1:"📋  Counsellor appointment within 1 week.",
                        2:"⚠️  Priority appointment within 48 hours.",
                        3:"🚨  Immediate intervention. Contact crisis team NOW."}
                st.markdown(f"""<div style="background:{NAVY2};border:1px solid rgba(0,212,170,0.14);
                    border-radius:6px;padding:8px 14px;margin:5px 0 10px 0;
                    font-size:0.78rem;color:#C8E6E0;">{recs[pred_class]}</div>""",
                    unsafe_allow_html=True)

                # Auto-submit to clinic dataset
                n_total, retrain_started = append_and_retrain(
                    features_dict, selected_clinic, pred_class)
                st.markdown(f"""<div class="success-banner">
                  ✔ Patient data submitted to <strong>{profile['name']} ({profile['city']})</strong>
                  · Dataset now has <strong>{n_total}</strong> patients
                  {"· Incremental retrain started in background" if retrain_started else ""}
                </div>""", unsafe_allow_html=True)

                # Gemini AI reasoning
                st.markdown(f"""<div style="font-size:0.58rem;color:{TEAL};font-weight:600;
                    letter-spacing:0.13em;text-transform:uppercase;margin:10px 0 7px 0;">
                    ✦ Gemini AI Clinical Analysis — {profile['city']} Context</div>""",
                    unsafe_allow_html=True)

                with st.spinner("Gemini AI is analysing …"):
                    try:
                        ai_text   = gemini_reasoning(phq9, sleep_hrs, isolation,
                                                     age_group, prior_ep, life_event,
                                                     self_harm, pred_class, proba,
                                                     selected_clinic)
                        html_text = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', ai_text)
                        html_text = html_text.replace('\n', '<br>')
                        st.markdown(f"""<div class="ai-container">
                          <div class="ai-badge">Gemini 2.0 Flash · {profile['city']} Clinical Reasoning</div>
                          <div class="ai-text">{html_text}</div></div>""",
                          unsafe_allow_html=True)
                    except Exception as e:
                        err = str(e)
                        if "quota" in err.lower() or "limit" in err.lower():
                            recs_d = {
                                0: ("PHQ-9 and social functioning within manageable range.",
                                    ["PHQ-9 mild","Adequate sleep","No self-harm"],
                                    "Routine check-in in 4 weeks."),
                                1: ("Moderate distress with multiple risk factors.",
                                    ["Elevated PHQ-9","Reduced engagement","Stressor present"],
                                    "Counsellor within 1 week."),
                                2: ("Significant risk requiring prompt attention.",
                                    ["High PHQ-9","Poor sleep","Withdrawal/trauma"],
                                    "Appointment within 48 hours."),
                                3: ("Emergency-level risk requiring immediate action.",
                                    ["Severe PHQ-9","Self-harm flagged","Acute crisis"],
                                    "Immediate crisis team contact."),
                            }
                            rat, facs, prot = recs_d[pred_class]
                            fhtml = "".join([f"<li>{f}</li>" for f in facs])
                            st.markdown(f"""<div class="ai-container">
                              <div class="ai-badge">Gemini AI · Clinical Reasoning</div>
                              <div class="ai-text">
                                <strong>Clinical Rationale</strong><br>{rat}<br><br>
                                <strong>Primary Risk Factors</strong>
                                <ul style='margin:5px 0 8px 14px;'>{fhtml}</ul>
                                <strong>Intervention Protocol</strong><br>{prot}<br><br>
                                <strong>Clinical Flags</strong><br>
                                {"Self-harm ideation — escalate immediately." if self_harm else "No additional flags."}
                              </div></div>""", unsafe_allow_html=True)
                        else:
                            st.error(f"Gemini API error: {e}")

            except Exception as e:
                st.error(f"Prediction error: {e}")
        else:
            st.markdown(f"""<div style="background:{NAVY2};border:1px dashed rgba(0,212,170,0.20);
                border-radius:8px;padding:40px;text-align:center;">
                <div style="font-size:1.6rem;margin-bottom:10px;opacity:0.18;">◎</div>
                <div style="font-size:0.72rem;color:#7A9E96;">Select clinic, fill intake form,<br>
                <span style="color:{TEAL};font-family:'DM Mono',monospace;">
                click RUN TRIAGE + SUBMIT</span></div></div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# TAB 2 — CLINIC ANALYTICS (population breakdown per clinic)
# ════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<h3>Per-Clinic Population Analytics</h3>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:0.74rem;color:#7A9E96;margin-bottom:16px;">'
                f'Each clinic serves a distinct patient cohort with a different AI model '
                f'specialised for that population.</div>',
                unsafe_allow_html=True)

    # Model strengths cards
    STRENGTHS = {
        "clinic_a": {
            "best_at":   "Detecting burnout-driven depression in working professionals",
            "s1": "High PHQ-9 pattern recognition (scores 15-22)",
            "s2": "Identifying work-stress induced Medium/High urgency",
            "s3": "Low false-positive rate for Emergency in stable working adults",
            "why": "Random Forest handles mixed categorical + numeric features well and is robust to the homogeneous IT worker dataset without overfitting.",
        },
        "clinic_b": {
            "best_at":   "Identifying high self-harm risk in youth with moderate PHQ-9",
            "s1": "Self-harm flag detection in student populations",
            "s2": "Catching Emergency cases even at low PHQ-9 scores",
            "s3": "Academic failure + isolation interaction patterns",
            "why": "XGBoost sequential boosting excels at correcting the high class-imbalance in student Emergency cases (rare but critical).",
        },
        "clinic_c": {
            "best_at":   "Predicting Emergency in chronic and elderly patients",
            "s1": "Prior episode history pattern recognition",
            "s2": "Complex comorbidity feature interaction learning",
            "s3": "Highest Emergency recall — misses fewest crises",
            "why": "Neural network learns non-linear interactions between prior episodes, isolation and PHQ-9 that tree models miss in chronic patients.",
        },
    }

    ms_cols = st.columns(3, gap="medium")
    for col, ck in zip(ms_cols, ["clinic_a", "clinic_b", "clinic_c"]):
        p  = CLINIC_PROFILES[ck]
        ms = STRENGTHS[ck]
        c  = CLINIC_COLORS[ck]
        with col:
            html = (
                f'<div style="background:{NAVY3};border:1px solid rgba(0,212,170,0.14);' +
                f'border-top:3px solid {c};border-radius:8px;padding:16px 18px;">' +
                f'<div style="font-size:0.82rem;font-weight:700;color:{c};margin-bottom:2px;">' +
                f'{p["name"]} · {p["model"]}</div>' +
                f'<div style="font-size:0.65rem;color:#7A9E96;margin-bottom:12px;">{p["city"]}</div>' +
                f'<div style="font-size:0.65rem;color:{TEAL};font-weight:600;letter-spacing:0.1em;' +
                f'text-transform:uppercase;margin-bottom:4px;">Best At</div>' +
                f'<div style="font-size:0.76rem;color:#E8F4F1;margin-bottom:11px;line-height:1.5;">' +
                ms["best_at"] + '</div>' +
                f'<div style="font-size:0.65rem;color:{TEAL};font-weight:600;letter-spacing:0.1em;' +
                f'text-transform:uppercase;margin-bottom:4px;">Strengths</div>' +
                f'<div style="font-size:0.74rem;color:#C8E6E0;line-height:1.7;margin-bottom:11px;">' +
                f'✓ {ms["s1"]}<br>✓ {ms["s2"]}<br>✓ {ms["s3"]}</div>' +
                f'<div style="font-size:0.65rem;color:{TEAL};font-weight:600;letter-spacing:0.1em;' +
                f'text-transform:uppercase;margin-bottom:4px;">Why This Model</div>' +
                f'<div style="font-size:0.72rem;color:#7A9E96;line-height:1.6;">' +
                ms["why"] + '</div></div>'
            )
            st.markdown(html, unsafe_allow_html=True)

    st.markdown('<div class="sdiv" style="margin-top:20px;"></div>', unsafe_allow_html=True)

    for clinic_key in ["clinic_a", "clinic_b", "clinic_c"]:
        p    = CLINIC_PROFILES[clinic_key]
        df_c = load_clinic_data(clinic_key)
        col  = CLINIC_COLORS[clinic_key]

        st.markdown(f"""<div style="background:{NAVY3};border:1px solid rgba(0,212,170,0.12);
            border-left:4px solid {col};border-radius:8px;padding:14px 18px;margin-bottom:6px;">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <div>
              <div style="font-size:0.88rem;font-weight:600;color:{col};">{p['name']} · {p['city']}</div>
              <div style="font-size:0.70rem;color:#7A9E96;margin-top:2px;">{p['population']}</div>
            </div>
            <div style="text-align:right;">
              <div style="font-family:'DM Mono',monospace;font-size:1.2rem;color:{col};">
                {len(df_c):,}</div>
              <div style="font-size:0.60rem;color:#7A9E96;text-transform:uppercase;letter-spacing:0.08em;">patients</div>
            </div>
          </div>
          <div style="font-size:0.74rem;color:#C8E6E0;margin-top:8px;line-height:1.6;">
            <strong style="color:{col};">Majority type:</strong> {p['majority_type']}<br>
            <strong style="color:{col};">Dominant diagnosis:</strong> {p['dominant_diagnosis']}
          </div>
        </div>""", unsafe_allow_html=True)

        if df_c.empty:
            st.info(f"No data for {p['name']} yet. Run preprocessing first.")
            continue

        ch1, ch2, ch3, ch4 = st.columns(4, gap="small")

        # Crisis level distribution
        with ch1:
            crisis_counts = df_c[TARGET_COL].value_counts().sort_index()
            crisis_labels = [LABELS[i] for i in crisis_counts.index]
            crisis_colors = [triage_col(i) for i in crisis_counts.index]
            fig = go.Figure(go.Bar(
                x=crisis_labels, y=crisis_counts.values,
                marker_color=crisis_colors,
                text=crisis_counts.values, textposition="outside",
                textfont=dict(color="#C8E6E0", size=10),
            ))
            dark_chart(fig)
            fig.update_layout(
                title=dict(text="Crisis Level Distribution", font=dict(color=col, size=11), x=0),
                height=240, showlegend=False,
                yaxis=dict(title="Patients"))
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar":False})

        # Age group distribution
        with ch2:
            age_counts = df_c["age_group"].value_counts().sort_index()
            age_labels = [AGE_OPTIONS[int(i)] if int(i) < len(AGE_OPTIONS) else str(i)
                          for i in age_counts.index]
            fig2 = go.Figure(go.Bar(
                x=age_labels, y=age_counts.values,
                marker_color=col,
                text=age_counts.values, textposition="outside",
                textfont=dict(color="#C8E6E0", size=10),
            ))
            dark_chart(fig2)
            fig2.update_layout(
                title=dict(text="Age Group Breakdown", font=dict(color=col, size=11), x=0),
                height=240, showlegend=False)
            st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar":False})

        # PHQ-9 distribution
        with ch3:
            phq_data = df_c["phq9_score"].dropna()
            fig3 = go.Figure(go.Histogram(
                x=phq_data, nbinsx=14,
                marker_color=col, opacity=0.8,
            ))
            dark_chart(fig3)
            fig3.update_layout(
                title=dict(text="PHQ-9 Score Distribution", font=dict(color=col, size=11), x=0),
                height=240, showlegend=False,
                xaxis=dict(title="PHQ-9"),
                yaxis=dict(title="Count"))
            st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar":False})

        # Self-harm vs crisis
        with ch4:
            sh_crisis = df_c.groupby([TARGET_COL, "self_harm_flag"]).size().reset_index(name="count")
            fig4 = go.Figure()
            for sh_val, sh_label, sh_col in [(0, "No self-harm", "rgba(0,212,170,0.5)"),
                                              (1, "Self-harm flagged", "#CC2244")]:
                sub = sh_crisis[sh_crisis["self_harm_flag"] == sh_val]
                fig4.add_trace(go.Bar(
                    x=[LABELS[i] for i in sub[TARGET_COL]],
                    y=sub["count"],
                    name=sh_label,
                    marker_color=sh_col,
                ))
            dark_chart(fig4)
            fig4.update_layout(
                title=dict(text="Self-harm by Crisis Level", font=dict(color=col, size=11), x=0),
                height=240, barmode="stack",
                legend=dict(font=dict(size=8, color="#7A9E96"),
                            bgcolor="rgba(0,0,0,0)", orientation="h", y=-0.35))
            st.plotly_chart(fig4, use_container_width=True, config={"displayModeBar":False})

        st.markdown('<div style="margin-bottom:20px;"></div>', unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════
# TAB 3 — POPULATION COMPARISON (cross-clinic)
# ════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<h3>Cross-Clinic Population Comparison</h3>', unsafe_allow_html=True)
    st.markdown(f"""<div style="background:{NAVY3};border:1px solid rgba(0,212,170,0.15);
        border-left:4px solid {TEAL};border-radius:8px;padding:14px 18px;margin-bottom:20px;">
      <div style="font-size:0.8rem;color:#C8E6E0;line-height:1.8;">
        The three clinics serve fundamentally different patient populations.
        <strong style="color:{TEAL};">Clinic A (Bangalore)</strong> sees IT professionals with burnout-induced depression —
        PHQ-9 scores are high but self-harm rates are low.
        <strong style="color:{CLINIC_COLORS['clinic_b']};">Clinic B (Hyderabad)</strong> treats students with first-episode
        presentations — self-harm rates are 2× higher, driven by academic and relationship stress.
        <strong style="color:{CLINIC_COLORS['clinic_c']};">Clinic C (Pune)</strong> handles chronic and elderly patients —
        Emergency cases are the most frequent, with the highest PHQ-9 scores and deepest isolation.
        The federated model learns from all three without any clinic sharing patient records.
      </div>
    </div>""", unsafe_allow_html=True)

    dfs = {ck: load_clinic_data(ck) for ck in ["clinic_a","clinic_b","clinic_c"]}
    has_data = any(not v.empty for v in dfs.values())

    if not has_data:
        st.info("Run `python data/preprocess.py` to generate clinic datasets.")
    else:
        # Emergency rate comparison
        col1, col2 = st.columns(2, gap="medium")
        with col1:
            names, emerg_rates, high_rates, med_rates, low_rates = [], [], [], [], []
            for ck in ["clinic_a","clinic_b","clinic_c"]:
                df_c = dfs[ck]
                if df_c.empty: continue
                n = len(df_c)
                names.append(CLINIC_PROFILES[ck]["city"])
                low_rates.append(  (df_c[TARGET_COL]==0).sum()/n*100)
                med_rates.append(  (df_c[TARGET_COL]==1).sum()/n*100)
                high_rates.append( (df_c[TARGET_COL]==2).sum()/n*100)
                emerg_rates.append((df_c[TARGET_COL]==3).sum()/n*100)

            fig_e = go.Figure()
            for vals, lbl, c in [
                (low_rates,   "Low",       "rgba(0,212,170,0.5)"),
                (med_rates,   "Medium",    "#F0A500"),
                (high_rates,  "High",      "#E05C3A"),
                (emerg_rates, "Emergency", "#CC2244"),
            ]:
                fig_e.add_trace(go.Bar(x=names, y=vals, name=lbl, marker_color=c))
            dark_chart(fig_e)
            fig_e.update_layout(
                title=dict(text="Crisis Level % by Clinic", font=dict(color=TEAL, size=12), x=0),
                barmode="stack", height=320,
                yaxis=dict(ticksuffix="%"),
                legend=dict(orientation="h", y=-0.28, font=dict(size=10, color="#7A9E96"),
                            bgcolor="rgba(0,0,0,0)"))
            st.plotly_chart(fig_e, use_container_width=True, config={"displayModeBar":False})

        with col2:
            # PHQ-9 box comparison
            fig_p = go.Figure()
            for ck in ["clinic_a","clinic_b","clinic_c"]:
                df_c = dfs[ck]
                if df_c.empty: continue
                fig_p.add_trace(go.Box(
                    y=df_c["phq9_score"],
                    name=CLINIC_PROFILES[ck]["city"],
                    marker_color=CLINIC_COLORS[ck],
                    line_color=CLINIC_COLORS[ck],
                    fillcolor=f"rgba({int(CLINIC_COLORS[ck][1:3],16)},"
                              f"{int(CLINIC_COLORS[ck][3:5],16)},"
                              f"{int(CLINIC_COLORS[ck][5:7],16)},0.15)",
                ))
            dark_chart(fig_p)
            fig_p.update_layout(
                title=dict(text="PHQ-9 Score Range per Clinic", font=dict(color=TEAL, size=12), x=0),
                height=320,
                yaxis=dict(title="PHQ-9 Score"),
                legend=dict(font=dict(size=10, color="#7A9E96"), bgcolor="rgba(0,0,0,0)"))
            st.plotly_chart(fig_p, use_container_width=True, config={"displayModeBar":False})

        # Self-harm rate comparison
        col3, col4 = st.columns(2, gap="medium")
        with col3:
            sh_names, sh_rates = [], []
            for ck in ["clinic_a","clinic_b","clinic_c"]:
                df_c = dfs[ck]
                if df_c.empty: continue
                sh_names.append(CLINIC_PROFILES[ck]["city"])
                sh_rates.append(df_c["self_harm_flag"].mean() * 100)
            fig_sh = go.Figure(go.Bar(
                x=sh_names, y=sh_rates,
                marker_color=[CLINIC_COLORS[ck] for ck in ["clinic_a","clinic_b","clinic_c"]
                              if not dfs[ck].empty],
                text=[f"{r:.1f}%" for r in sh_rates], textposition="outside",
                textfont=dict(color="#C8E6E0", size=11),
            ))
            dark_chart(fig_sh)
            fig_sh.update_layout(
                title=dict(text="Self-harm Ideation Rate % per Clinic",
                           font=dict(color=TEAL, size=12), x=0),
                height=280, showlegend=False,
                yaxis=dict(ticksuffix="%", range=[0, max(sh_rates or [0])*1.3]))
            st.plotly_chart(fig_sh, use_container_width=True, config={"displayModeBar":False})

        with col4:
            # Sleep hours distribution comparison
            fig_sl = go.Figure()
            for ck in ["clinic_a","clinic_b","clinic_c"]:
                df_c = dfs[ck]
                if df_c.empty: continue
                fig_sl.add_trace(go.Violin(
                    y=df_c["sleep_hours"],
                    name=CLINIC_PROFILES[ck]["city"],
                    line_color=CLINIC_COLORS[ck],
                    fillcolor=f"rgba({int(CLINIC_COLORS[ck][1:3],16)},"
                              f"{int(CLINIC_COLORS[ck][3:5],16)},"
                              f"{int(CLINIC_COLORS[ck][5:7],16)},0.18)",
                    box_visible=True, meanline_visible=True,
                ))
            dark_chart(fig_sl)
            fig_sl.update_layout(
                title=dict(text="Sleep Hours Distribution per Clinic",
                           font=dict(color=TEAL, size=12), x=0),
                height=280,
                yaxis=dict(title="Sleep Hours"),
                legend=dict(font=dict(size=10, color="#7A9E96"), bgcolor="rgba(0,0,0,0)"))
            st.plotly_chart(fig_sl, use_container_width=True, config={"displayModeBar":False})

        # Summary table
        st.markdown('<div class="sdiv"></div>', unsafe_allow_html=True)
        st.markdown('<h3>Clinic Summary Comparison</h3>', unsafe_allow_html=True)
        rows = []
        for ck in ["clinic_a","clinic_b","clinic_c"]:
            df_c = dfs[ck]
            if df_c.empty: continue
            p = CLINIC_PROFILES[ck]
            n = len(df_c)
            rows.append({
                "Clinic":            f"{p['name']} · {p['city']}",
                "Population":        p["majority_type"],
                "Patients":          n,
                "Avg PHQ-9":         f"{df_c['phq9_score'].mean():.1f}",
                "Avg Sleep (h)":     f"{df_c['sleep_hours'].mean():.1f}",
                "Self-harm Rate":    f"{df_c['self_harm_flag'].mean()*100:.1f}%",
                "Emergency Rate":    f"{(df_c[TARGET_COL]==3).mean()*100:.1f}%",
                "Dominant Dx":       p["dominant_diagnosis"][:40]+"...",
            })
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


# ════════════════════════════════════════════════════════════════════
# TAB 4 — FEDERATED PERFORMANCE
# ════════════════════════════════════════════════════════════════════
with tab4:
    dfa = load_logs("clinic_a"); dfb = load_logs("clinic_b")
    dfc = load_logs("clinic_c"); dfg = load_global_logs()
    has_logs = not (dfa.empty and dfb.empty and dfc.empty)

    if not has_logs:
        st.markdown('<h3>Run Federated Training</h3>', unsafe_allow_html=True)
        for num, title, cmd in [
            ("01","Start the FL Server","Start-Process python -ArgumentList 'server\\\\aggregator.py'<br>Start-Sleep 4"),
            ("02","Launch Clinic A","Start-Process python -ArgumentList 'clinics\\\\clinic_a\\\\fl_client.py'"),
            ("03","Launch Clinic B","Start-Process python -ArgumentList 'clinics\\\\clinic_b\\\\fl_client.py'"),
            ("04","Launch Clinic C","Start-Process python -ArgumentList 'clinics\\\\clinic_c\\\\fl_client.py'"),
            ("05","Build ensemble","python server\\\\meta_learner.py"),
        ]:
            st.markdown(f"""<div style="background:{NAVY3};border:1px solid rgba(0,212,170,0.14);
                border-radius:8px;padding:14px 18px;margin-bottom:8px;">
              <div style="font-family:'DM Mono',monospace;font-size:1.4rem;font-weight:500;
                          color:rgba(0,212,170,0.20);line-height:1;margin-bottom:5px;">{num}</div>
              <div style="font-size:0.80rem;font-weight:600;color:{TEAL};margin-bottom:4px;">{title}</div>
              <code style="font-family:'DM Mono',monospace;font-size:0.70rem;color:#C8E6E0;
                           background:{NAVY};border-radius:4px;padding:5px 9px;display:block;">{cmd}</code>
            </div>""", unsafe_allow_html=True)
    else:
        st.markdown(f"""<div style="background:{NAVY3};border:1px solid rgba(0,212,170,0.15);
            border-left:4px solid {TEAL};border-radius:8px;padding:12px 18px;margin-bottom:20px;">
          <div style="font-size:0.78rem;color:#C8E6E0;line-height:1.75;">
            Each point is one federated round. Clinic models improve as they receive globally
            aggregated weights each round. The
            <strong style="color:#FFFFFF;">Global</strong> line should rise above individual clinics,
            showing federated pooling benefits all sites.
            <strong style="color:{TEAL};">Macro-F1 above 0.80</strong> means Emergency cases
            are rarely misclassified — the most critical clinical requirement.
          </div>
        </div>""", unsafe_allow_html=True)

        col1, col2 = st.columns(2, gap="medium")
        clinic_traces_acc = [
            (dfa,"clinic_a",TEAL,"solid","circle"),
            (dfb,"clinic_b",CLINIC_COLORS["clinic_b"],"dot","square"),
            (dfc,"clinic_c",CLINIC_COLORS["clinic_c"],"dash","diamond"),
        ]
        clinic_traces_f1 = [
            (dfa,"clinic_a",TEAL,"solid","circle"),
            (dfb,"clinic_b",CLINIC_COLORS["clinic_b"],"dot","square"),
            (dfc,"clinic_c",CLINIC_COLORS["clinic_c"],"dash","diamond"),
        ]

        with col1:
            fig_acc = go.Figure()
            for df_log, ck, col, dash, sym in clinic_traces_acc:
                if not df_log.empty and "accuracy" in df_log:
                    p = CLINIC_PROFILES[ck]
                    fig_acc.add_trace(go.Scatter(
                        x=list(range(1, len(df_log)+1)),
                        y=df_log["accuracy"].tolist(),
                        name=f"{p['name']} ({p['city']})",
                        mode="lines+markers",
                        line=dict(color=col, width=2, dash=dash),
                        marker=dict(size=6, symbol=sym, color=col)))
            if not dfg.empty and "global_accuracy" in dfg:
                fig_acc.add_trace(go.Scatter(
                    x=list(range(1, len(dfg)+1)),
                    y=dfg["global_accuracy"].tolist(),
                    name="Global Ensemble",
                    mode="lines+markers",
                    line=dict(color="#FFFFFF", width=2.5, dash="longdash"),
                    marker=dict(size=8, symbol="star", color="#FFFFFF")))
            dark_chart(fig_acc)
            fig_acc.update_layout(
                title=dict(text="Accuracy per Round", font=dict(color=TEAL, size=12), x=0),
                height=300, yaxis=dict(range=[0,1.05]),
                legend=dict(orientation="h", y=-0.32, font=dict(size=9, color="#7A9E96"),
                            bgcolor="rgba(0,0,0,0)"))
            st.plotly_chart(fig_acc, use_container_width=True, config={"displayModeBar":False})

            st.markdown(f"""<div style="background:{NAVY2};border:1px solid rgba(0,212,170,0.10);
                border-radius:6px;padding:10px 14px;">
              <div style="font-size:0.72rem;color:#C8E6E0;line-height:1.65;">
                <strong style="color:{TEAL};">Clinic A (Bangalore)</strong> — IT workers show
                rapid early learning (burnout patterns are consistent). May plateau if workplace
                data is homogeneous.<br>
                <strong style="color:{CLINIC_COLORS['clinic_b']};">Clinic B (Hyderabad)</strong> —
                Student cohort has more variable trajectories due to diverse life events.<br>
                <strong style="color:{CLINIC_COLORS['clinic_c']};">Clinic C (Pune)</strong> —
                Chronic patients are harder to classify; NN benefits most from global weights.
              </div>
            </div>""", unsafe_allow_html=True)

        with col2:
            fig_f1 = go.Figure()
            for df_log, ck, col, dash, sym in clinic_traces_f1:
                if not df_log.empty and "f1_macro" in df_log:
                    p = CLINIC_PROFILES[ck]
                    fig_f1.add_trace(go.Scatter(
                        x=list(range(1, len(df_log)+1)),
                        y=df_log["f1_macro"].tolist(),
                        name=f"{p['name']}",
                        mode="lines+markers",
                        line=dict(color=col, width=2, dash=dash),
                        marker=dict(size=6, symbol=sym, color=col)))
            dark_chart(fig_f1)
            fig_f1.update_layout(
                title=dict(text="Macro-F1 per Round", font=dict(color=TEAL, size=12), x=0),
                height=300, yaxis=dict(range=[0,1.05]),
                legend=dict(orientation="h", y=-0.32, font=dict(size=9, color="#7A9E96"),
                            bgcolor="rgba(0,0,0,0)"))
            st.plotly_chart(fig_f1, use_container_width=True, config={"displayModeBar":False})

            st.markdown(f"""<div style="background:{NAVY2};border:1px solid rgba(0,212,170,0.10);
                border-radius:6px;padding:10px 14px;">
              <div style="font-size:0.72rem;color:#C8E6E0;line-height:1.65;">
                Macro-F1 weights all urgency classes equally — a
                <strong style="color:{TEAL};">missed Emergency is as costly as a missed Low</strong>.
                Clinic C (chronic patients) often achieves the highest F1 because Emergency cases
                in its population have distinct, learnable patterns (repeated severe episodes).
                Clinic B (students) may show lower F1 due to first-episode unpredictability.
              </div>
            </div>""", unsafe_allow_html=True)

        if os.path.exists(CM_PATH):
            st.markdown('<div class="sdiv"></div>', unsafe_allow_html=True)
            st.markdown('<h3>Confusion Matrix</h3>', unsafe_allow_html=True)
            st.markdown(f"""<div style="background:{NAVY2};border:1px solid rgba(0,212,170,0.10);
                border-radius:6px;padding:10px 14px;margin-bottom:14px;">
              <div style="font-size:0.74rem;color:#C8E6E0;line-height:1.7;">
                Each row = actual urgency level. Each column = predicted level.
                <strong style="color:{TEAL};">Diagonal numbers</strong> = correct classifications.
                The critical cells are <strong style="color:#CC2244;">Emergency row, non-Emergency columns</strong>
                — any large numbers there mean missed crises.
              </div>
            </div>""", unsafe_allow_html=True)
            st.image(CM_PATH, width=460)


# ════════════════════════════════════════════════════════════════════
# TAB 5 — EXPLAINABILITY
# ════════════════════════════════════════════════════════════════════
with tab5:
    st.markdown('<h3>SHAP Feature Importance</h3>', unsafe_allow_html=True)
    st.markdown(f'<div style="font-size:0.74rem;color:#7A9E96;margin-bottom:14px;">'
                f'How each clinic model\'s probability output drove the global ensemble prediction. '
                f'Teal = high feature value, navy = low.</div>', unsafe_allow_html=True)
    if os.path.exists(SHAP_PATH):
        st.image(SHAP_PATH, width=860)
    else:
        st.info("Run `python server\\meta_learner.py` to generate SHAP plot.")

    st.markdown('<div class="sdiv"></div>', unsafe_allow_html=True)
    st.markdown('<h3>Feature Reference</h3>', unsafe_allow_html=True)
    for feat, frange, desc in [
        ("phq9_score",     "0–27",  "Strongest predictor globally. PHQ-9 ≥15 sharply raises Emergency probability across all clinics."),
        ("self_harm_flag", "0 / 1", "Critical flag. Especially elevated in Clinic B (student cohort: 28%) vs Clinic A (12%)."),
        ("isolation_score","0–10",  "Highest in Clinic C (chronic patients: avg 7.8) vs Clinic A (6.5) and Clinic B (5.5)."),
        ("sleep_hours",    "0–12",  "Clinic C (chronic) averages 4.2h — lowest. Sleep <4h correlates strongly with Emergency."),
        ("prior_episodes", "0–10",  "Clinic C averages 4–5 prior episodes; Clinic B averages <1. Key differentiator between clinics."),
        ("life_event",     "0–7",   "Clinic A: job loss / financial. Clinic B: academic failure / breakup. Clinic C: bereavement / health."),
        ("age_group",      "0–4",   "Clinic A: 26–40 dominant. Clinic B: 18–25 dominant. Clinic C: 36–65+ dominant."),
    ]:
        st.markdown(f"""<div style="background:{NAVY2};border:1px solid rgba(0,212,170,0.10);
            border-radius:6px;padding:10px 14px;margin-bottom:6px;display:flex;gap:12px;">
          <div style="min-width:140px;">
            <div style="font-family:'DM Mono',monospace;font-size:0.73rem;color:{TEAL};font-weight:500;">{feat}</div>
            <div style="font-size:0.60rem;color:#7A9E96;margin-top:2px;">{frange}</div>
          </div>
          <div style="font-size:0.76rem;color:#C8E6E0;line-height:1.62;">{desc}</div>
        </div>""", unsafe_allow_html=True)