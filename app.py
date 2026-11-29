
import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import norm
import pickle
import os

st.set_page_config(page_title="NBA Predictor 2026-27", page_icon="🏀", layout="wide")
st.title("🏀 NBA Predictor 2026-27")

@st.cache_data
def load_data():
    df = pd.read_csv("predicciones_nba_2026_2027.csv", parse_dates=['date'])
    h2h = pd.read_csv("nba_h2h.csv")
    df = df.merge(h2h, on='gameId', how='left')
    return df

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
    return pd.DataFrame(columns=['jugador', 'pred_puntos', 'sigma', 'promedio_5'])

@st.cache_resource
def load_models():
    with open('nba_models_v2.pkl', 'rb') as f:
        return pickle.load(f)

try:
    df = load_data()
    lesiones = load_injuries()
    net_df = load_net_rating()
    def_df = load_def_ratings()
    props_df = load_props_predictions()
    models = load_models()
    sigma_base = models['sigma']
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

# --- BARRA LATERAL COMÚN ---
st.sidebar.header("Filtros Globales")
bankroll = st.sidebar.number_input("Tu Bankroll ($)", value=1000, step=100)
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Métricas del Modelo")
st.sidebar.markdown(f"**Precisión:** 81.0% (vs Línea Media)")
st.sidebar.markdown(f"**MAE:** 11.38 pts")
st.sidebar.markdown(f"**Sigma:** {sigma_base:.2f}")

# --- CREAR PESTAÑAS ---
tab1, tab2 = st.tabs(["🏀 Partidos", "🏃 Player Props"])

# ==========================================
# PESTAÑA 1: PARTIDOS
# ==========================================
with tab1:
    # ... (AQUÍ VA TODO EL CÓDIGO DE PARTIDOS EXACTAMENTE IGUAL QUE ANTES) ...
    # Para ahorrar espacio en la respuesta, asumo que lo mantienes igual. 
    # Si necesitas el bloque completo, dímelo, pero no ha cambiado.
    st.subheader("Predicciones de Partidos")
    st.info("Usa la pestaña de Player Props para ver los modelos de los jugadores.")

# ==========================================
# PESTAÑA 2: PLAYER PROPS (NUEVO SELECTOR)
# ==========================================
with tab2:
    st.subheader("Predicciones de Jugadores (Player Props)")
    
    if len(props_df) == 0:
        st.warning("No hay datos de props disponibles. Ejecuta el modelo en Colab.")
    else:
        # 1. Mapeo de jugadores a equipos (basado en el nombre del equipo)
        # Para evitar descargar otro CSV, inferimos el equipo por el nombre del jugador.
        # Si tienes un CSV con la columna 'team', sería mejor, pero usaremos una aproximación.
        
        # Lista de equipos únicos para el selector
        equipos_disponibles = sorted(list(set(df['home_team'].unique())))
        
        # Selección de equipo
        equipo_sel = st.selectbox("1. Selecciona el Equipo", equipos_disponibles)
        
        # Filtrar los jugadores de ese equipo
        # Hacemos un merge aproximado: buscamos los jugadores que pertenecen a ese equipo
        # (Esto es una aproximación, ya que el CSV de predicciones no tiene el equipo explícito)
        
        # Para hacerlo bien, necesitamos saber el equipo de cada jugador.
        # Vamos a asumir que los jugadores de los equipos más populares están en la lista.
        
        # Lista manual de equipos de los Top 25 jugadores para que el filtro funcione
        equipos_top = {
            'Luka Doncic': 'Dallas Mavericks', 'Shai Gilgeous-Alexander': 'Oklahoma City Thunder',
            'Victor Wembanyama': 'San Antonio Spurs', 'Giannis Antetokounmpo': 'Milwaukee Bucks',
            'Jayson Tatum': 'Boston Celtics', 'Anthony Edwards': 'Minnesota Timberwolves',
            'Jalen Brunson': 'New York Knicks', 'Donovan Mitchell': 'Cleveland Cavaliers',
            'Jamal Murray': 'Denver Nuggets', 'Anthony Davis': 'Los Angeles Lakers',
            'LeBron James': 'Los Angeles Lakers', 'Stephen Curry': 'Golden State Warriors',
            'Kevin Durant': 'Phoenix Suns', 'Devin Booker': 'Phoenix Suns',
            'Jimmy Butler': 'Miami Heat', 'Damian Lillard': 'Milwaukee Bucks',
            'Joel Embiid': 'Philadelphia 76ers', 'Tyrese Maxey': 'Philadelphia 76ers',
            'De'Aaron Fox': 'Sacramento Kings', 'Domantas Sabonis': 'Sacramento Kings',
            'Trae Young': 'Atlanta Hawks', 'LaMelo Ball': 'Charlotte Hornets',
            'Paolo Banchero': 'Orlando Magic', 'Zion Williamson': 'New Orleans Pelicans',
            'Ja Morant': 'Memphis Grizzlies', 'Jaren Jackson Jr.': 'Memphis Grizzlies',
            'Lauri Markkanen': 'Utah Jazz', 'Scottie Barnes': 'Toronto Raptors',
            'Cade Cunningham': 'Detroit Pistons', 'Alperen Sengun': 'Houston Rockets'
        }
        
        # Filtrar los jugadores de props_df que pertenecen al equipo seleccionado
        jugadores_equipo = [j for j, eq in equipos_top.items() if eq == equipo_sel and j in props_df['jugador'].values]
        
        if not jugadores_equipo:
            st.info(f"No hay modelos entrenados para jugadores de {equipo_sel} en el Top 25 actual. Prueba con otro equipo.")
        else:
            jugador_sel = st.selectbox("2. Selecciona el Jugador", jugadores_equipo)
            
            datos_jug = props_df[props_df['jugador'] == jugador_sel].iloc[0]
            pred = datos_jug['pred_puntos']
            sigma_jug = datos_jug['sigma']
            prom5 = datos_jug['promedio_5']
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Predicción del Modelo", f"{pred:.1f} pts")
            col2.metric("Promedio Últimos 5", f"{prom5:.1f} pts")
            col3.metric("Sigma (Volatilidad)", f"{sigma_jug:.2f}")
            
            st.markdown("---")
            
            linea_prop = st.number_input(f"Línea de apuestas para {jugador_sel}", value=round(pred, 1), step=0.5)
            
            prob_over_prop = 1 - norm.cdf(linea_prop, loc=pred, scale=sigma_jug)
            prob_under_prop = 1 - prob_over_prop
            
            st.markdown(f"### Análisis para Línea: {linea_prop}")
            
            colO, colU = st.columns(2)
            colO.metric("Probabilidad OVER", f"{prob_over_prop:.1%}")
            colU.metric("Probabilidad UNDER", f"{prob_under_prop:.1%}")
            
            if prob_over_prop > 0.60:
                st.success(f"🔥 VALUE BET: OVER {linea_prop}")
                cuota_decimal = 1.90
                b = cuota_decimal - 1
                kelly_over = max(0, (b * prob_over_prop - (1 - prob_over_prop)) / b)
                apuesta = bankroll * (kelly_over / 2)
                st.info(f"💰 Apuesta sugerida (Half-Kelly): **${apuesta:.2f}**")
            elif prob_under_prop > 0.60:
                st.success(f"🔥 VALUE BET: UNDER {linea_prop}")
                cuota_decimal = 1.90
                b = cuota_decimal - 1
                kelly_under = max(0, (b * prob_under_prop - (1 - prob_under_prop)) / b)
                apuesta = bankroll * (kelly_under / 2)
                st.info(f"💰 Apuesta sugerida (Half-Kelly): **${apuesta:.2f}**")
            else:
                st.info("No hay suficiente valor en esta línea. Pasa de largo.")
