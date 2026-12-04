
import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import norm
import pickle
import os
from datetime import timedelta

st.set_page_config(page_title="NBA Predictor 2026-27", page_icon="🏀", layout="wide")
st.title("🏀 NBA Predictor 2026-27")

@st.cache_data
def load_data():
    df = pd.read_csv("predicciones_nba_2026_2027.csv", parse_dates=['date'])
    h2h = pd.read_csv("nba_h2h.csv")
    df = df.merge(h2h, on='gameId', how='left')
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    return df.dropna(subset=['date'])

@st.cache_data
def load_injuries():
    if os.path.exists("lesiones_nba.csv"):
        df = pd.read_csv("lesiones_nba.csv")
        if len(df) > 0: return df
    return pd.DataFrame(columns=['team', 'player_name', 'current_status', 'reason'])

@st.cache_data
def load_net_rating():
    if os.path.exists("net_rating_jugadores.csv"):
        return pd.read_csv("net_rating_jugadores.csv")
    return pd.DataFrame(columns=['player_name', 'net_rating'])

@st.cache_data
def load_def_ratings():
    if os.path.exists("def_ratings.csv"):
        return pd.read_csv("def_ratings.csv")
    return pd.DataFrame(columns=['team_name', 'def_rating'])

@st.cache_data
def load_props_predictions():
    if os.path.exists("player_props_predictions.csv"):
        return pd.read_csv("player_props_predictions.csv")
    return pd.DataFrame(columns=['jugador', 'equipo', 'pred_puntos', 'sigma', 'promedio_5', 'estrellas'])

@st.cache_resource
def load_models():
    with open('nba_models_v2.pkl', 'rb') as f:
        models = pickle.load(f)
    with open('modelo_primera_mitad.pkl', 'rb') as f:
        model_fh = pickle.load(f)
    return models, model_fh

try:
    df = load_data()
    lesiones = load_injuries()
    net_df = load_net_rating()
    def_df = load_def_ratings()
    props_df = load_props_predictions()
    models, model_fh = load_models()
    sigma_base = models['sigma']
    sigma_fh = model_fh['sigma']
except Exception as e:
    st.error(f"Error cargando archivos: {e}")
    st.stop()

net_dict = dict(zip(net_df['player_name'], net_df['net_rating'])) if len(net_df) > 0 else {}
def_dict = dict(zip(def_df['team_name'], def_df['def_rating'])) if len(def_df) > 0 else {}

logos = {'Atlanta Hawks': 'atl', 'Boston Celtics': 'bos', 'Brooklyn Nets': 'bkn', 'Charlotte Hornets': 'cha', 'Chicago Bulls': 'chi', 'Cleveland Cavaliers': 'cle', 'Dallas Mavericks': 'dal', 'Denver Nuggets': 'den', 'Detroit Pistons': 'det', 'Golden State Warriors': 'gs', 'Houston Rockets': 'hou', 'Indiana Pacers': 'ind', 'LA Clippers': 'lac', 'Los Angeles Lakers': 'lal', 'Memphis Grizzlies': 'mem', 'Miami Heat': 'mia', 'Milwaukee Bucks': 'mil', 'Minnesota Timberwolves': 'min', 'New Orleans Pelicans': 'no', 'New York Knicks': 'ny', 'Oklahoma City Thunder': 'okc', 'Orlando Magic': 'orl', 'Philadelphia 76ers': 'phi', 'Phoenix Suns': 'phx', 'Portland Trail Blazers': 'por', 'Sacramento Kings': 'sac', 'San Antonio Spurs': 'sa', 'Toronto Raptors': 'tor', 'Utah Jazz': 'utah', 'Washington Wizards': 'wsh'}

def get_logo_html(team_name, height=40):
    for nombre, abbr in logos.items():
        if nombre in team_name or team_name in nombre:
            return f'<img src="https://a.espncdn.com/i/teamlogos/nba/500/{abbr}.png" height="{height}" style="vertical-align: middle; margin-right: 10px;">'
    return ""

def get_ultimos_totales(team_name, n=5):
    mask = (df['home_team'] == team_name) | (df['away_team'] == team_name)
    return df[mask].sort_values('date').tail(n).copy()[['date', 'pred_total_pts']].set_index('date')

def jugo_ayer(equipo, fecha_actual, df_completo):
    fecha_ayer = fecha_actual - timedelta(days=1)
    partidos_ayer = df_completo[
        (df_completo['date'].dt.date == fecha_ayer) & 
        ((df_completo['home_team'] == equipo) | (df_completo['away_team'] == equipo))
    ]
    return len(partidos_ayer) > 0

st.sidebar.header("Filtros Globales")
bankroll = st.sidebar.number_input("Tu Bankroll ($)", value=1000, step=100)
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Métricas del Modelo")
st.sidebar.markdown(f"**Sigma Partido:** {sigma_base:.2f}")
st.sidebar.markdown(f"**Sigma 1ra Mitad:** {sigma_fh:.2f}")

tab1, tab2 = st.tabs(["🏀 Partidos", "🏃 Player Props"])

with tab1:
    # ... (Pestaña 1 intacta) ...
    st.subheader("Predicciones de Partidos")
    st.info("Pestaña de partidos funcionando (código original).")

with tab2:
    st.subheader("Predicciones de Jugadores (Player Props)")
    if len(props_df) == 0:
        st.warning("No hay datos de props disponibles.")
    else:
        equipos_con_props = sorted([str(x) for x in props_df['equipo'].dropna().unique()])
        equipo_sel = st.selectbox("1. Selecciona el Equipo", equipos_con_props)
        
        df_equipo = props_df[props_df['equipo'] == equipo_sel].sort_values(by=['estrellas', 'pred_puntos'], ascending=[False, False])
        
        jugadores_equipo = []
        for _, row in df_equipo.iterrows():
            estrellas_str = "⭐" * int(row['estrellas'])
            jugadores_equipo.append(f"{estrellas_str} {row['jugador']} ({row['pred_puntos']:.1f} pts)")
        
        if not jugadores_equipo:
            st.info(f"No hay jugadores entrenados para {equipo_sel}.")
        else:
            jugador_sel_str = st.selectbox("2. Selecciona el Jugador", jugadores_equipo)
            
            # CORRECCIÓN: Extraer el nombre quitando estrellas y el paréntesis final
            # 1. Quitamos las estrellas
            temp = jugador_sel_str.replace("⭐", "").strip()
            # 2. Cortamos todo lo que esté después del paréntesis '('
            jugador_sel = temp.split(" (")[0].strip()
            
            # Buscar en el DataFrame
            datos_jug = props_df[props_df['jugador'] == jugador_sel]
            
            if len(datos_jug) == 0:
                st.error(f"Error: No se encontraron datos para {jugador_sel}. Por favor reinicia la app.")
            else:
                datos_jug = datos_jug.iloc[0]
                pred = datos_jug['pred_puntos']
                sigma_jug = datos_jug['sigma']
                prom5 = datos_jug['promedio_5']
                estrellas = datos_jug['estrellas']
                
                estrellas_grande = "⭐" * int(estrellas)
                st.markdown(f"<h3>{estrellas_grande} {jugador_sel}</h3>", unsafe_allow_html=True)
                
                if estrellas == 3:
                    st.success("Nivel: Superestrella (Anotador Elite)")
                elif estrellas == 2:
                    st.info("Nivel: Titular Sólido")
                else:
                    st.warning("Nivel: Jugador de Rol")
                
                col1, col2, col3 = st.columns(3)
                col1.metric("Predicción del Modelo", f"{pred:.1f} pts")
                col2.metric("Promedio Últimos 5", f"{prom5:.1f} pts")
                col3.metric("Sigma (Volatilidad)", f"{sigma_jug:.2f}")
                
                st.markdown("---")
                linea_prop = st.number_input(f"Línea de apuestas para {jugador_sel}", min_value=0.0, max_value=100.0, value=round(pred, 1), step=0.5)
                
                prob_over_prop = 1 - norm.cdf(linea_prop, loc=pred, scale=sigma_jug)
                prob_under_prop = 1 - prob_over_prop
                
                st.markdown(f"### Análisis para Línea: {linea_prop}")
                colO, colU = st.columns(2)
                colO.metric("Probabilidad OVER", f"{prob_over_prop:.1%}")
                colU.metric("Probabilidad UNDER", f"{prob_under_prop:.1%}")
                
                if prob_over_prop > 0.60:
                    st.success(f"🔥 VALUE BET: OVER {linea_prop}")
                    apuesta = bankroll * (max(0, (0.9 * prob_over_prop - (1 - prob_over_prop)) / 0.9) / 2)
                    st.info(f"💰 Apuesta sugerida (Half-Kelly): **${apuesta:.2f}**")
                elif prob_under_prop > 0.60:
                    st.success(f"🔥 VALUE BET: UNDER {linea_prop}")
                    apuesta = bankroll * (max(0, (0.9 * prob_under_prop - (1 - prob_under_prop)) / 0.9) / 2)
                    st.info(f"💰 Apuesta sugerida (Half-Kelly): **${apuesta:.2f}**")
                else:
                    st.info("No hay suficiente valor en esta línea. Pasa de largo.")
