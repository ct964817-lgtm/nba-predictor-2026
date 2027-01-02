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
    if 'gameId' in h2h.columns and 'gameId' in df.columns:
        df = df.merge(h2h, on='gameId', how='left')
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['home_team', 'away_team'])
    df['home_team'] = df['home_team'].astype(str)
    df['away_team'] = df['away_team'].astype(str)
    return df.dropna(subset=['date'])

@st.cache_data
def load_injuries(mtime):
    if os.path.exists("lesiones_nba.csv"):
        df = pd.read_csv("lesiones_nba.csv")
        if len(df) > 0:
            df['team'] = df['team'].astype(str)
            return df
    return pd.DataFrame(columns=['team', 'player_name', 'current_status', 'reason'])

@st.cache_data
def load_net_rating(mtime):
    if os.path.exists("net_rating_jugadores.csv"):
        return pd.read_csv("net_rating_jugadores.csv")
    return pd.DataFrame(columns=['player_name', 'net_rating'])

@st.cache_data
def load_def_ratings(mtime):
    if os.path.exists("def_ratings.csv"):
        return pd.read_csv("def_ratings.csv")
    return pd.DataFrame(columns=['team_name', 'def_rating'])

@st.cache_data
def load_props_predictions(mtime):
    if os.path.exists("player_props_predictions.csv"):
        df = pd.read_csv("player_props_predictions.csv")
        df = df.dropna(subset=['jugador', 'equipo'])
        df = df.sort_values('pred_puntos', ascending=False).drop_duplicates(subset=['jugador'], keep='first')
        return df.reset_index(drop=True)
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
    lesiones = load_injuries(os.path.getmtime("lesiones_nba.csv") if os.path.exists("lesiones_nba.csv") else 0)
    net_df = load_net_rating(os.path.getmtime("net_rating_jugadores.csv") if os.path.exists("net_rating_jugadores.csv") else 0)
    def_df = load_def_ratings(os.path.getmtime("def_ratings.csv") if os.path.exists("def_ratings.csv") else 0)
    props_df = load_props_predictions(os.path.getmtime("player_props_predictions.csv") if os.path.exists("player_props_predictions.csv") else 0)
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
    if pd.isna(team_name): return ""
    for nombre, abbr in logos.items():
        if nombre in team_name or team_name in nombre:
            return f'<img src="https://a.espncdn.com/i/teamlogos/nba/500/{abbr}.png" height="{height}" style="vertical-align: middle; margin-right: 10px;">'
    return ""

def get_ultimos_totales(team_name, n=5):
    if pd.isna(team_name): return pd.DataFrame()
    mask = (df['home_team'] == team_name) | (df['away_team'] == team_name)
    return df[mask].sort_values('date').tail(n).copy()[['date', 'pred_total_pts']].set_index('date')

def jugo_ayer(equipo, fecha_actual, df_completo):
    if pd.isna(equipo): return False
    fecha_ayer = fecha_actual - timedelta(days=1)
    partidos_ayer = df_completo[
        (df_completo['date'].dt.date == fecha_ayer) & 
        ((df_completo['home_team'] == equipo) | (df_completo['away_team'] == equipo))
    ]
    return len(partidos_ayer) > 0

def calibrar_prob(p, alpha=0.8):
    if pd.isna(p): return 0.5
    return alpha * p + (1 - alpha) * 0.5

st.sidebar.header("Filtros Globales")
bankroll = st.sidebar.number_input("Tu Bankroll ($)", value=1000, step=100, min_value=0)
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
        
        col_l1, col_l2 = st.columns(2)
        with col_l1:
            linea_apuestas = st.number_input("Línea Total Puntos (Partido)", min_value=100.0, max_value=300.0, value=220.5, step=0.5)
        with col_l2:
            linea_spread = st.number_input("Línea Spread (Local)", min_value=-30.0, max_value=30.0, value=-4.5, step=0.5)
        
        eq_local = row['home_team']
        eq_visita = row['away_team']
        
        inj_local = pd.DataFrame(columns=['player_name', 'current_status'])
        inj_visita = pd.DataFrame(columns=['player_name', 'current_status'])
        
        if not pd.isna(eq_local) and len(str(eq_local).split()) > 0:
            inj_local = lesiones[lesiones['team'].str.contains(str(eq_local).split()[-1], case=False, na=False)]
        if not pd.isna(eq_visita) and len(str(eq_visita).split()) > 0:
            inj_visita = lesiones[lesiones['team'].str.contains(str(eq_visita).split()[-1], case=False, na=False)]
        
        fatiga_local_bool = jugo_ayer(eq_local, fecha_obj, df)
        fatiga_visita_bool = jugo_ayer(eq_visita, fecha_obj, df)
        
        fatiga_local = "🔋 **Fatiga: Jugó Ayer (B2B)**" if fatiga_local_bool else ""
        fatiga_visita = "🔋 **Fatiga: Jugó Ayer (B2B)**" if fatiga_visita_bool else ""
        
        penalizacion_fatiga = 0.0
        if fatiga_local_bool: penalizacion_fatiga += 2.0
        if fatiga_visita_bool: penalizacion_fatiga += 2.0
        penalizacion_fatiga = min(5.0, penalizacion_fatiga)
            
        net_perdido_local = sum([net_dict.get(inj['player_name'], 0.0) * (0.5 if inj['current_status'] == 'Day-To-Day' else 1.0) for _, inj in inj_local.iterrows() if inj['current_status'] in ['Out', 'Day-To-Day']])
        net_perdido_visita = sum([net_dict.get(inj['player_name'], 0.0) * (0.5 if inj['current_status'] == 'Day-To-Day' else 1.0) for _, inj in inj_visita.iterrows() if inj['current_status'] in ['Out', 'Day-To-Day']])
        
        penalty_local = max(0, net_perdido_local * 0.4)
        penalty_visita = max(0, net_perdido_visita * 0.4)
        penalty_total = min(8.0, penalty_local + penalty_visita)
        
        ajuste_prob = max(-0.08, min(0.08, (penalty_visita - penalty_local) * 0.01))
        p_home_base = calibrar_prob(row['p_home'], alpha=0.8)
        p_home_ajustada = max(0.05, min(0.95, p_home_base + ajuste_prob))
        p_away_ajustada = 1 - p_home_ajustada
        
        def_local = def_dict.get(eq_local, 110.0) if not pd.isna(eq_local) else 110.0
        def_visita = def_dict.get(eq_visita, 110.0) if not pd.isna(eq_visita) else 110.0
        def_total = max(200, min(240, def_local + def_visita))
        
        if def_total > 225:
            defensa_estado, color_def, ajuste_defensa = "🔥 Defensas Débiles", "red", 1.5 
        elif def_total < 215:
            defensa_estado, color_def, ajuste_defensa = "🛡️ Defensas Fuertes", "blue", -1.5 
        else:
            defensa_estado, color_def, ajuste_defensa = "⚖️ Defensas Promedio", "gray", 0.0
        
        pred_total = row['pred_total_pts'] + ajuste_defensa - penalty_total - penalizacion_fatiga
        
        sigma_agresivo = sigma_base
        
        prob_over = 1 - norm.cdf(linea_apuestas, loc=pred_total, scale=sigma_agresivo)
        prob_under = 1 - prob_over
        
        margen = (p_home_ajustada - 0.5) * 20
        pts_local = (pred_total / 2) + (margen / 2)
        pts_visita = (pred_total / 2) - (margen / 2)
        
        prob_local_cubre = 1 - norm.cdf(linea_spread, loc=margen, scale=sigma_agresivo * 0.8)
        prob_visita_cubre = 1 - prob_local_cubre
        
        pred_fh = pred_total * model_fh.get('ratio', 0.5)
        prob_over_fh = 1 - norm.cdf(linea_apuestas * model_fh.get('ratio', 0.5), loc=pred_fh, scale=sigma_fh)
        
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
                if fatiga_visita_bool: st.markdown(f"<span style='color:red; font-size:12px;'>{fatiga_visita}</span>", unsafe_allow_html=True)
                
                st.markdown("<div style='margin-left: 20px; color:gray;'>@</div>", unsafe_allow_html=True)
                
                st.markdown(f"<div style='display:flex; align-items:center;'>{get_logo_html(row['home_team'])} <b>{row['home_team']}</b></div>", unsafe_allow_html=True)
                if fatiga_local_bool: st.markdown(f"<span style='color:red; font-size:12px;'>{fatiga_local}</span>", unsafe_allow_html=True)
                
                if pd.notna(row.get('gameId')):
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
                st.progress(float(np.clip(p_home_ajustada, 0, 1)))
                st.write(f"🏠 {eq_local}: **{p_home_ajustada:.1%}**")
                st.write(f"✈️ {eq_visita}: **{p_away_ajustada:.1%}**")
                if abs(ajuste_prob) > 0.005: st.caption(f"*(Base: {row['p_home']:.1%})*")
                st.markdown("---")
                st.markdown(f"**Spread ({linea_spread})**")
                if linea_spread > 0:
                    st.write(f"🏠 {eq_local} (+{linea_spread}): **{prob_local_cubre:.1%}**")
                    st.write(f"✈️ {eq_visita} (-{linea_spread}): **{prob_visita_cubre:.1%}**")
                else:
                    st.write(f"🏠 {eq_local} ({linea_spread}): **{prob_local_cubre:.1%}**")
                    st.write(f"✈️ {eq_visita} (+{abs(linea_spread)}): **{prob_visita_cubre:.1%}**")
            with col3:
                st.markdown(f"**Totales (Línea: {linea_apuestas})**")
                st.markdown(f"<div style='background-color:{color_def}; padding:5px; border-radius:5px; color:white; text-align:center; font-weight:bold; margin-bottom:10px;'>{defensa_estado}</div>", unsafe_allow_html=True)
                
                if penalizacion_fatiga > 0:
                    st.write(f"📊 Pred: **{pred_total:.1f} pts** *(Ajuste Fatiga: -{penalizacion_fatiga:.1f})*")
                else:
                    st.write(f"📊 Pred: **{pred_total:.1f} pts**")
                    
                st.write(f"⬆️ Over: **{prob_over:.1%}**")
                st.write(f"⬇️ Under: **{prob_under:.1%}**")
                
                if prob_over > 0.60: 
                    st.success("🔥 VALUE: OVER")
                    cuota_decimal = 1.90
                    b = cuota_decimal - 1
                    kelly_over = max(0, (b * prob_over - (1 - prob_over)) / b)
                    st.info(f"💰 Apuesta: **${bankroll * (kelly_over / 2):.2f}**")
                elif prob_under > 0.60: 
                    st.success("🔥 VALUE: UNDER")
                    cuota_decimal = 1.90
                    b = cuota_decimal - 1
                    kelly_under = max(0, (b * prob_under - (1 - prob_under)) / b)
                    st.info(f"💰 Apuesta: **${bankroll * (kelly_under / 2):.2f}**")
                else:
                    st.info("Sin Value Bet (prob < 60%)")
                
                st.markdown("---")
                st.markdown(f"**⏱️ Primera Mitad**")
                st.write(f"📊 Pred 1H: **{pred_fh:.1f} pts**")
                st.write(f"⬆️ Over {linea_apuestas * model_fh.get('ratio', 0.5):.1f}: **{prob_over_fh:.1%}**")
                st.write(f"⬇️ Under {linea_apuestas * model_fh.get('ratio', 0.5):.1f}: **{1-prob_over_fh:.1%}**")
                
                st.markdown("---")
                st.markdown("**Puntos por Equipo**")
                st.write(f"🏠 {eq_local}: **{pts_local:.1f}**")
                st.write(f"✈️ {eq_visita}: **{pts_visita:.1f}**")
            
            st.markdown("---")
            tendencia_local = get_ultimos_totales(eq_local)
            tendencia_visita = get_ultimos_totales(eq_visita)
            if len(tendencia_local) > 0 or len(tendencia_visita) > 0:
                max_len = max(len(tendencia_local), len(tendencia_visita))
                chart_data = pd.DataFrame()
                if len(tendencia_local) > 0:
                    vals = list(tendencia_local['pred_total_pts'].values)
                    chart_data[eq_local] = vals + [np.nan] * (max_len - len(vals))
                if len(tendencia_visita) > 0:
                    vals = list(tendencia_visita['pred_total_pts'].values)
                    chart_data[eq_visita] = vals + [np.nan] * (max_len - len(vals))
                st.line_chart(chart_data)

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
            estrellas = int(row['estrellas']) if pd.notna(row['estrellas']) else 0
            estrellas_str = "⭐" * estrellas
            jugadores_equipo.append(f"{estrellas_str} {row['jugador']} ({row['pred_puntos']:.1f} pts)")
        
        if not jugadores_equipo:
            st.info(f"No hay jugadores entrenados para {equipo_sel}.")
        else:
            jugador_sel_str = st.selectbox("2. Selecciona el Jugador", jugadores_equipo)
            
            temp = jugador_sel_str.replace("⭐", "").strip()
            jugador_sel = temp.split(" (")[0].strip()
            
            datos_jug = props_df[(props_df['jugador'] == jugador_sel) & (props_df['equipo'] == equipo_sel)]
            
            if len(datos_jug) == 0:
                st.error(f"Error: No se encontraron datos para {jugador_sel}. Por favor reinicia la app.")
            else:
                datos_jug = datos_jug.iloc[0]
                pred = datos_jug['pred_puntos']
                sigma_jug = datos_jug['sigma']
                prom5 = datos_jug['promedio_5']
                estrellas = int(datos_jug['estrellas']) if pd.notna(datos_jug['estrellas']) else 0
                
                estrellas_grande = "⭐" * estrellas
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
