import streamlit as st
import pandas as pd
import numpy as np
from io import BytesIO
from sklearn.linear_model import LinearRegression
import plotly.express as px

# Page config
st.set_page_config(layout='wide', page_title='FleetPulse Lite Demo')

# Load data
@st.cache_data
def load_data(p):
    df = pd.read_csv(p)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    # Ensure numeric columns
    for col in ['engine_temp','egt','vibration','oil_pressure','fuel_flow']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['engine_temp','egt','vibration','oil_pressure','fuel_flow'])
    return df

df = load_data('simulated_fleet_telemetry.csv')

# Title and description
st.title('🚀 FleetPulse Lite - Demo Dashboard')
st.markdown("Monitor your fleet in real-time: engine health, vibration, fuel, oil, and EGT.")

# Sidebar filters
aircrafts = df['aircraft_id'].unique().tolist()
sel_ac = st.sidebar.selectbox('Select Aircraft', aircrafts)
window = st.sidebar.slider('Window size (last N readings)', 20, 80, 50)
sub = df[df['aircraft_id']==sel_ac].sort_values('timestamp').tail(window).reset_index(drop=True)

# Normal ranges
NORMAL_RANGES = {
    'engine_temp': (520, 620),
    'vibration': (0.0, 0.8),
    'fuel_flow': (900, 1300),
    'oil_pressure': (70, 110),
    'egt': (600, 700)
}

# Status function
def status_for_value(sensor, val):
    low, high = NORMAL_RANGES[sensor]
    warn_margin = 0.05 * (high - low)
    if val < low - warn_margin or val > high + warn_margin:
        return 'RED'
    if val < low or val > high:
        return 'YELLOW'
    return 'GREEN'

# Latest statuses
latest = sub.iloc[-1]
statuses = {s: status_for_value(s, float(latest[s])) for s in ['engine_temp','vibration','fuel_flow','oil_pressure','egt']}
score = sum(1 for v in statuses.values() if v=='GREEN') / len(statuses)

# Sensor cards
cols = st.columns(5)
sensors = ['engine_temp','vibration','fuel_flow','oil_pressure','egt']
for c, s in zip(cols, sensors):
    st_val = statuses[s]
    color = {"GREEN":"#28a745", "YELLOW":"#ffc107", "RED":"#dc3545"}[st_val]
    c.markdown(f"""
        <div style="background-color:{color}; padding:15px; border-radius:10px; text-align:center; color:white;">
            <h4>{s.replace('_',' ').title()}</h4>
            <h2>{latest[s]}</h2>
            <p>{st_val}</p>
        </div>
    """, unsafe_allow_html=True)

st.markdown(f"**Overall Health Score:** {score:.2f} (1 = all green)")

# Charts layout
left, right = st.columns([2,1])

# Left: trend charts
with left:
    # Engine Temp & EGT
    fig1_df = sub.melt(id_vars='timestamp', value_vars=['engine_temp','egt'], var_name='Sensor', value_name='Value')
    fig1 = px.line(fig1_df, x='timestamp', y='Value', color='Sensor', title='Engine Temp & EGT Trend')
    st.plotly_chart(fig1, use_container_width=True)
    
    # Vibration & Oil Pressure
    fig2_df = sub.melt(id_vars='timestamp', value_vars=['vibration','oil_pressure'], var_name='Sensor', value_name='Value')
    fig2 = px.line(fig2_df, x='timestamp', y='Value', color='Sensor', title='Vibration & Oil Pressure Trend')
    st.plotly_chart(fig2, use_container_width=True)

# Right: latest statuses
with right:
    st.subheader('Latest Statuses')
    st.table(pd.DataFrame.from_dict(statuses, orient='index', columns=['Status']))

# Engine Temp Forecast
if len(sub) >= 6:
    X = np.arange(len(sub)).reshape(-1,1)
    y = sub['engine_temp'].values.reshape(-1,1)
    model = LinearRegression().fit(X,y)
    future_X = np.arange(len(sub), len(sub)+5).reshape(-1,1)
    preds = model.predict(future_X).flatten()
    
    forecast_df = pd.DataFrame({
        'timestamp': list(sub['timestamp']) + [sub['timestamp'].iloc[-1] + pd.Timedelta(minutes=5*i) for i in range(1,6)],
        'engine_temp': list(sub['engine_temp']) + list(preds),
        'type': ['Actual']*len(sub) + ['Forecast']*5
    })
    
    fig3 = px.line(forecast_df, x='timestamp', y='engine_temp', color='type', title='Engine Temp Forecast')
    st.plotly_chart(fig3, use_container_width=True)
    st.write('Next step forecast:', float(preds[0]))

# Download CSV
st.subheader('Download Data / Save Report')
buf = BytesIO()
sub.to_csv(buf, index=False)
buf.seek(0)
st.download_button('Download Selected Aircraft CSV', data=buf, file_name=f'{sel_ac}_last{window}.csv', mime='text/csv')

st.caption('Demo version - extend with ML models, explainability, and alert pipelines.')
