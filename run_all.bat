@echo off
REM FedMindTriage v3 — Full Pipeline (Windows PowerShell / CMD)
echo.
echo ════════════════════════════════════════
echo   FedMindTriage v3 · Population-Aware FL
echo ════════════════════════════════════════
echo.

IF EXIST "data\processed.csv" (
    echo [1/5]  Processed data found
) ELSE (
    echo [1/5]  Preprocessing dataset ...
    python data\preprocess.py
    IF ERRORLEVEL 1 ( echo ERROR in preprocess.py & exit /b 1 )
)

IF EXIST "server\rl_schedule.json" (
    echo [2/5]  RL schedule found
) ELSE (
    echo [2/5]  Training PPO RL agent ...
    python server\rl_agent.py
    IF ERRORLEVEL 1 ( echo ERROR in rl_agent.py & exit /b 1 )
)

echo.
echo [3/5]  Starting Flower FL server ...
IF NOT EXIST "server\logs" mkdir server\logs
start "FL-Server" /min python server\aggregator.py
timeout /t 4 /nobreak >nul

echo [4/5]  Launching 3 clinic clients ...
start "Clinic-A-Bangalore" /min python clinics\clinic_a\fl_client.py
timeout /t 2 /nobreak >nul
start "Clinic-B-Hyderabad" /min python clinics\clinic_b\fl_client.py
timeout /t 2 /nobreak >nul
start "Clinic-C-Pune"      /min python clinics\clinic_c\fl_client.py

echo.
echo    Waiting for federated rounds to complete ...
echo    Press any key after all 3 clinic windows close ...
pause >nul

echo.
echo [5/5]  Building stacking meta-learner ...
python server\meta_learner.py
IF ERRORLEVEL 1 ( echo ERROR in meta_learner.py & exit /b 1 )

echo.
echo ════════════════════════════════════════
echo   Training complete!
echo.
echo   Set Gemini API key:
echo   set GEMINI_API_KEY=AIzaSy...
echo   OR paste directly in dashboard\app.py line 16
echo.
echo   Launch dashboard:
echo   streamlit run dashboard\app.py
echo ════════════════════════════════════════
