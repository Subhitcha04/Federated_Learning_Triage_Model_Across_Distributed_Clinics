#!/usr/bin/env bash
# FedMindTriage v3 — Full Pipeline Runner (Linux / Mac / WSL)
set -e

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

TEAL="\033[38;2;0;212;170m"; BOLD="\033[1m"; RESET="\033[0m"

echo -e "\n${TEAL}${BOLD}════════════════════════════════════════${RESET}"
echo -e "${TEAL}${BOLD}  FedMindTriage v3 · Population-Aware FL ${RESET}"
echo -e "${TEAL}${BOLD}════════════════════════════════════════${RESET}\n"

# Detect python
if command -v python3 &>/dev/null; then PY="python3"
elif command -v python &>/dev/null; then PY="python"
else echo "❌ Python not found"; exit 1; fi
echo -e "   Python: $PY ($($PY --version 2>&1))\n"

# Step 1
if [ ! -f "data/processed.csv" ]; then
    echo -e "${TEAL}▶ [1/5] Preprocessing datasets …${RESET}"
    $PY data/preprocess.py
else echo -e "✔ [1/5] Processed data found"; fi

# Step 2
if [ ! -f "server/rl_schedule.json" ]; then
    echo -e "\n${TEAL}▶ [2/5] Training PPO RL agent …${RESET}"
    $PY server/rl_agent.py
else echo -e "✔ [2/5] RL schedule found"; fi

# Step 3
echo -e "\n${TEAL}▶ [3/5] Starting FL server …${RESET}"
mkdir -p server/logs
$PY server/aggregator.py &
SERVER_PID=$!
sleep 3

# Step 4
echo -e "\n${TEAL}▶ [4/5] Launching clinic clients …${RESET}"
$PY clinics/clinic_a/fl_client.py &
PID_A=$!
sleep 1
$PY clinics/clinic_b/fl_client.py &
PID_B=$!
sleep 1
$PY clinics/clinic_c/fl_client.py &
PID_C=$!

echo "   Waiting for 10 federated rounds …"
wait $PID_A $PID_B $PID_C
kill $SERVER_PID 2>/dev/null || true
echo -e "✔  All clients finished"

# Step 5
echo -e "\n${TEAL}▶ [5/5] Building meta-learner …${RESET}"
$PY server/meta_learner.py

echo -e "\n${TEAL}${BOLD}════════════════════════════════════════${RESET}"
echo -e "${TEAL}${BOLD}  ✅ Training complete!${RESET}"
echo -e "\n  Paste your Gemini key in dashboard/app.py line 16"
echo -e "  Then: ${TEAL}streamlit run dashboard/app.py${RESET}\n"
