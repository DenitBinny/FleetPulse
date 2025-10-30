
FleetPulse Lite - Prototype
===========================

Files in this folder:
- simulated_fleet_telemetry.csv : simulated telemetry for 6 aircraft, 150 records each
- fleetpulse_console.py : Console app. Run: python fleetpulse_console.py simulated_fleet_telemetry.csv
- app_streamlit.py : Streamlit dashboard demo. Run: streamlit run app_streamlit.py
- README.md : this file

Quick start (local):
1. python -m venv venv
2. source venv/bin/activate  (Windows: venv\Scripts\activate)
3. pip install pandas scikit-learn streamlit matplotlib joblib
4. cd to this folder and run either:
   - Console: python fleetpulse_console.py simulated_fleet_telemetry.csv
   - Dashboard: streamlit run app_streamlit.py

Features included:
- Simulated telemetry CSV (easy to inspect)
- Console summary with per-sensor RED/YELLOW/GREEN statuses
- Simple linear regression forecasting for engine_temp (next steps)
- Streamlit dashboard with trend charts, status cards, forecast, and CSV download
- Ability to save per-aircraft reports from console app
