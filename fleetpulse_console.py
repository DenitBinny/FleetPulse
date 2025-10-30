
#!/usr/bin/env python3
import sys, os, pandas as pd, numpy as np
from sklearn.linear_model import LinearRegression

NORMAL_RANGES = {
    'engine_temp': (520, 620),
    'vibration': (0.0, 0.8),
    'fuel_flow': (900, 1300),
    'oil_pressure': (70, 110),
    'egt': (0, 0)
}

def status_for_value(sensor, val):
    low, high = NORMAL_RANGES[sensor]
    warn_margin = 0.05 * (high - low)
    if val < low - warn_margin or val > high + warn_margin:
        return 'RED'
    if val < low or val > high:
        return 'YELLOW'
    return 'GREEN'

def forecast_temp(series, steps=3):
    if len(series) < 5:
        return None
    X = np.arange(len(series)).reshape(-1,1)
    y = series.values.reshape(-1,1)
    model = LinearRegression().fit(X, y)
    future_X = np.arange(len(series), len(series)+steps).reshape(-1,1)
    preds = model.predict(future_X).flatten()
    return preds

def summarize(df):
    out = []
    for ac, g in df.groupby('aircraft_id'):
        last = g.iloc[-1]
        status = {}
        for s in ['engine_temp','vibration','fuel_flow','oil_pressure','egt']:
            status[s] = status_for_value(s, last[s])
        temp_forecast = forecast_temp(g['engine_temp'], steps=3)
        out.append({
            'aircraft_id': ac,
            'last_time': int(last['timestamp']),
            'engine_temp': float(last['engine_temp']),
            'engine_temp_status': status['engine_temp'],
            'vibration_status': status['vibration'],
            'fuel_flow_status': status['fuel_flow'],
            'oil_pressure_status': status['oil_pressure'],
            'egt_status': status['egt'],
            'temp_forecast_next_1': float(temp_forecast[0]) if temp_forecast is not None else None,
            'temp_forecast_next_3': float(temp_forecast[-1]) if temp_forecast is not None else None,
        })
    return pd.DataFrame(out)

def main():
    if len(sys.argv) < 2:
        print('Usage: python fleetpulse_console.py simulated_fleet_telemetry.csv')
        sys.exit(1)
    path = sys.argv[1]
    df = pd.read_csv(path)
    summary = summarize(df)
    print('\nFleetPulse Lite - Summary (last reading per aircraft)\n')
    print(summary.to_string(index=False))
    save = input('\nSave per-aircraft detailed report CSVs? (y/n): ').strip().lower()
    if save == 'y':
        outdir = 'fleet_reports'
        os.makedirs(outdir, exist_ok=True)
        for ac, g in df.groupby('aircraft_id'):
            g.tail(50).to_csv(os.path.join(outdir, f'{ac}_last50.csv'), index=False)
        print(f'Reports saved to {outdir}/')

if __name__ == '__main__':
    main()
