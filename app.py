
import streamlit as st
import pandas as pd
import numpy as np
from scipy.stats import norm
import pickle
import os
from datetime import timedelta
from getodds import public_board

st.set_page_config(page_title="NBA Predictor 2026-27", page_icon="🏀", layout="wide")
st.title("🏀 NBA Predictor 2026-27")

@st.cache_data(ttl=300) # Cache de 5 minutos para las cuotas
def get_odds():
    try:
        board = public_board("nba")
        return board['rows']
    except:
        return []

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
    return pd.DataFrame(columns=['jugador', 'equipo', 'pred_puntos', 'sigma', 'promedio_5'])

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
    odds_data = get_odds()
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

def american_to_decimal(american):
    try:
        american = float(american)
        if american > 0:
            return (american / 100) + 1
        else:
            return (100 / abs(american)) + 1
    except:
        return 1.90

st.sidebar.header("Filtros Globales")
bankroll = st.sidebar.number_input("Tu Bankroll ($)", value=1000, step=100)
st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Métricas del Modelo")
st.sidebar.markdown(f"**Sigma Partido:** {sigma_base:.2f}")
st.sidebar.markdown(f"**Sigma 1ra Mitad:** {sigma_fh:.2f}")

tab1, tab2 = st.tabs(["🏀 Partidos", "🏃 Player Props"])

with tab1:
    st.subheader("Predicciones de Partidos")
    
    fechas_disponibles = sorted([str(f) for f in df['date'].dt.date.unique()])
    fecha_seleccionada = st.selectbox("Selecciona una fecha", fechas_disponibles)
    
    fecha_obj = pd.to_datetime(fecha_seleccionada).date()
    partidos_dia = df[df['date'].dt.date == fecha_obj].copy()

    if len(partidos_dia) == 0:
        st.warning("No hay partidos para esta fecha.")
    else:
        opciones_partidos = [f"{row['away_team']} @ {row['home_team']}" for _, row in partidos_dia.iterrows()]
        partido_sel_str = st.selectbox("Selecciona un Partido", opciones_partidos)
        
        idx = opciones_partidos.index(partido_sel_str)
        row = partidos_dia.iloc[idx]
        
        eq_local = row['home_team']
        eq_visita = row['away_team']
        
        # --- LÓGICA DE CUOTAS AUTOMÁTICAS ---
        cuota_total_over = 1.90
        cuota_total_under = 1.90
        linea_total_draft = 220.5
        
        if len(odds_data) > 0:
            # Buscar el partido en DraftKings (usando el nombre del equipo local)
            for odd in odds_data:
                if eq_local.split()[-1] in odd['home'] and odd['market'] == 'total':
                    linea_total_draft = odd.get('line', 220.5)
                    if odd['side'] == 'over':
                        cuota_total_over = american_to_decimal(odd['american'])
                    elif odd['side'] == 'under':
                        cuota_total_under = american_to_decimal(odd['american'])
        
        col_l1, col_l2 = st.columns(2)
        with col_l1:
            # Auto-completar con la línea de DraftKings
            linea_apuestas = st.number_input("Línea Total Puntos (Auto-DraftKings)", min_value=100.0, max_value=300.0, value=float(linea_total_draft), step=0.5)
        with col_l2:
            linea_spread = st.number_input("Línea Spread (Local)", min_value=-30.0, max_value=30.0, value=-4.5, step=0.5)
        
        inj_local = lesiones[lesiones['team'].str.contains(eq_local.split()[-1], case=False, na=False)]
        inj_visita = lesiones[lesiones['team'].str.contains(eq_visita.split()[-1], case=False, na=False)]
        
        fatiga_local_bool = jugo_ayer(eq_local, fecha_obj, df)
        fatiga_visita_bool = jugo_ayer(eq_visita, fecha_obj, df)
        
        penalizacion_fatiga = 0.0
        if fatiga_local_bool: penalizacion_fatiga += 3.0
        if fatiga_visita_bool: penalizacion_fatiga += 2.5
            
        net_perdido_local = sum([net_dict.get(inj['player_name'], 0.0) * (0.5 if inj['current_status'] == 'Day-To-Day' else 1.0) for _, inj in inj_local.iterrows() if inj['current_status'] in ['Out', 'Day-To-Day']])
        net_perdido_visita = sum([net_dict.get(inj['player_name'], 0.0) * (0.5 if inj['current_status'] == 'Day-To-Day' else 1.0) for _, inj in inj_visita.iterrows() if inj['current_status'] in ['Out', 'Day-To-Day']])
        
        penalty_local = max(0, net_perdido_local * 0.4)
        penalty_visita = max(0, net_perdido_visita * 0.4)
        
        ajuste_prob = (penalty_visita - penalty_local) * 0.01 
        p_home_ajustada = max(0.05, min(0.95, row['p_home'] + ajuste_prob))
        p_away_ajustada = 1 - p_home_ajustada
        
        def_local = def_dict.get(eq_local, 110.0)
        def_visita = def_dict.get(eq_visita, 110.0)
        def_total = def_local + def_visita
        
        if def_total > 225:
            defensa_estado, color_def, ajuste_defensa = "🔥 Defensas Débiles", "red", 1.5 
        elif def_total < 215:
            defensa_estado, color_def, ajuste_defensa = "🛡️ Defensas Fuertes", "blue", -1.5 
        else:
            defensa_estado, color_def, ajuste_defensa = "⚖️ Defensas Promedio", "gray", 0.0
        
        pred_total = row['pred_total_pts'] + ajuste_defensa - (penalty_local + penalty_visita) - penalizacion_fatiga
        sigma_agresivo = sigma_base * 0.85 
        
        prob_over = 1 - norm.cdf(linea_apuestas, loc=pred_total, scale=sigma_agresivo)
        prob_under = 1 - prob_over
        
        margen = (p_home_ajustada - 0.5) * 20
        pts_local = (pred_total / 2) + (margen / 2)
        pts_visita = (pred_total / 2) - (margen / 2)
        
        prob_local_cubre = 1 - norm.cdf(linea_spread, loc=margen, scale=sigma_agresivo * 0.8)
        prob_visita_cubre = 1 - prob_local_cubre
        
        pred_fh = pred_total * model_fh['ratio']
        prob_over_fh = 1 - norm.cdf(linea_apuestas/2, loc=pred_fh, scale=sigma_fh)
        
        prob_max = max(p_home_ajustada, p_away_ajustada)
        dif_puntos = abs(pts_local - pts_visita)
        
        if prob_max >= 0.65 or dif_puntos >= 8.0: estado, color = "🟢 ALTA CONFIANZA", "green"
        elif prob_max >= 0.55: estado, color = "🟡 CONFIANZA MEDIA", "orange"
        else: estado, color = "🔴 PARTIDO PAREJO", "red"
        
        st.markdown("---")
        
        with st.container():
            col1, col2, col3 = st.columns([2, 2, 2])
            with col1:
                st.markdown(f"<div style='background-color:{color}; padding:5px; border-radius:5px; color:white; text-align:center; font-weight:bold; margin-bottom:10px;'>{estado}</div>", unsafe_allow_html=True)
                
                st.markdown(f"<div style='display:flex; align-items:center;'>{get_logo_html(row['away_team'])} <b>{row['away_team']}</b></div>", unsafe_allow_html=True)
                if fatiga_visita_bool: st.markdown(f"<span style='color:red; font-size:12px;'>🔋 **Fatiga: Jugó Ayer (B2B)**</span>", unsafe_allow_html=True)
                
                st.markdown("<div style='margin-left: 20px; color:gray;'>@</div>", unsafe_allow_html=True)
                
                st.markdown(f"<div style='display:flex; align-items:center;'>{get_logo_html(row['home_team'])} <b>{row['home_team']}</b></div>", unsafe_allow_html=True)
                if fatiga_local_bool: st.markdown(f"<span style='color:red; font-size:12px;'>🔋 **Fatiga: Jugó Ayer (B2B)**</span>", unsafe_allow_html=True)
                
                st.caption(f"Game ID: {row['gameId']}")
                st.markdown("---")
                st.markdown("**Lesiones**")
                if len(inj_local) > 0:
                    st.caption(f"🏠 {eq_local}:")
                    for _, inj in inj_local.iterrows(): st.caption(f"- {inj['player_name']} ({inj['current_status']})")
                if len(inj_visita) > 0:
                    st.caption(f"✈️ {eq_visita}:")
                    for _, inj in inj_visita.iterrows(): st.caption(f"- {inj['player_name']} ({inj['current_status']})")
            with col2:
                st.markdown("**Ganador (On/Off)**")
                st.progress(float(p_home_ajustada))
                st.write(f"🏠 {eq_local}: **{p_home_ajustada:.1%}**")
                st.write(f"✈️ {eq_visita}: **{p_away_ajustada:.1%}**")
                st.markdown("---")
                st.markdown(f"**Spread ({linea_spread})**")
                if linea_spread > 0:
                    st.write(f"🏠 {eq_local} (+{linea_spread}): **{prob_local_cubre:.1%}**")
                    st.write(f"✈️ {eq_visita} (-{linea_spread}): **{prob_visita_cubre:.1%}**")
                else:
                    st.write(f"🏠 {eq_local} ({linea_spread}): **{prob_local_cubre:.1%}**")
                    st.write(f"✈️ {eq_visita} (+{abs(linea_spread)}): **{prob_visita_cubre:.1%}**")
            with col3:
                st.markdown(f"**Totales (Línea DK: {linea_apuestas})**")
                st.markdown(f"<div style='background-color:{color_def}; padding:5px; border-radius:5px; color:white; text-align:center; font-weight:bold; margin-bottom:10px;'>{defensa_estado}</div>", unsafe_allow_html=True)
                
                st.write(f"📊 Pred: **{pred_total:.1f} pts**")
                st.write(f"⬆️ Over: **{prob_over:.1%}** (Cuota: {cuota_total_over:.2f})")
                st.write(f"⬇️ Under: **{prob_under:.1%}** (Cuota: {cuota_total_under:.2f})")
                
                # CÁLCULO DE VALOR REAL USANDO LAS CUOTAS
                if prob_over > 0.60:
                    kelly_over = max(0, (cuota_total_over - 1) * prob_over - (1 - prob_over)) / (cuota_total_over - 1)
                    st.success("🔥 VALUE: OVER")
                    st.info(f"💰 Apuesta: **${bankroll * (kelly_over / 2):.2f}**")
                elif prob_under > 0.60:
                    kelly_under = max(0, (cuota_total_under - 1) * prob_under - (1 - prob_under)) / (cuota_total_under - 1)
                    st.success("🔥 VALUE: UNDER")
                    st.info(f"💰 Apuesta: **${bankroll * (kelly_under / 2):.2f}**")
                else:
                    st.info("Sin Value Bet (prob < 60%)")
                
                st.markdown("---")
                st.markdown(f"**⏱️ Primera Mitad**")
                st.write(f"📊 Pred 1H: **{pred_fh:.1f} pts**")
                st.write(f"⬆️ Over {linea_apuestas/2:.1f}: **{prob_over_fh:.1%}**")
                st.write(f"⬇️ Under {linea_apuestas/2:.1f}: **{1-prob_over_fh:.1%}**")
                
                st.markdown("---")
                st.markdown("**Puntos por Equipo**")
                st.write(f"🏠 {eq_local}: **{pts_local:.1f}**")
                st.write(f"✈️ {eq_visita}: **{pts_visita:.1f}**")
            
            st.markdown("---")
            tendencia_local = get_ultimos_totales(eq_local)
            tendencia_visita = get_ultimos_totales(eq_visita)
            if len(tendencia_local) > 0 or len(tendencia_visita) > 0:
                chart_data = pd.DataFrame()
                if len(tendencia_local) > 0: chart_data[eq_local] = tendencia_local['pred_total_pts'].values
                if len(tendencia_visita) > 0: chart_data[eq_visita] = tendencia_visita['pred_total_pts'].values
                st.line_chart(chart_data)

with tab2:
    # ... (Pestaña de Props igual, no se toca) ...
    st.subheader("Predicciones de Jugadores (Player Props)")
    if len(props_df) == 0:
        st.warning("No hay datos de props disponibles.")
    else:
        equipos_con_props = sorted([str(x) for x in props_df['equipo'].dropna().unique()])
        equipo_sel = st.selectbox("1. Selecciona el Equipo", equipos_con_props)
        jugadores_equipo = props_df[props_df['equipo'] == equipo_sel]['jugador'].tolist()
        
        if not jugadores_equipo:
            st.info(f"No hay jugadores entrenados para {equipo_sel}.")
        else:
            def formato_jugador(jugador):
                pred = props_df[props_df['jugador'] == jugador]['pred_puntos'].values[0]
                if pred >= 25.0:
                    return f"⭐ {jugador} (Superestrella)"
                elif pred >= 18.0:
                    return f"🔥 {jugador} (Anotador Elite)"
                else:
                    return jugador

            opciones_jugadores = [formato_jugador(j) for j in jugadores_equipo]
            jugador_sel_str = st.selectbox("2. Selecciona el Jugador", opciones_jugadores)
            jugador_sel = jugador_sel_str.replace("⭐ ", "").replace("🔥 ", "").replace(" (Superestrella)", "").replace(" (Anotador Elite)", "")
            
            datos_jug = props_df[props_df['jugador'] == jugador_sel].iloc[0]
            pred = datos_jug['pred_puntos']
            sigma_jug = datos_jug['sigma']
            prom5 = datos_jug['promedio_5']
            
            if pred >= 25.0:
                st.markdown("<h3>⭐ JUGADOR SUPERESTRELLA</h3>", unsafe_allow_html=True)
            elif pred >= 18.0:
                st.markdown("<h3>🔥 ANOTADOR ELITE</h3>", unsafe_allow_html=True)
            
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
