"""
Dashboard: Vulnerabilidad de la vegetación de Chile (Luebert & Pliscoff).
Ejecutar:  streamlit run app.py     (requiere streamlit >= 1.50; ver requirements.txt)
"""
import ast
import base64
import io
from functools import lru_cache
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image  # Pillow ya viene como dependencia de Streamlit

# ----------------------------------------------------------------------------
# Rutas relativas dinámicas (funcionan desde cualquier directorio de trabajo)
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
PISOS_CSV = ROOT / "data" / "processed" / "pisos_master_clean.csv"
PUNTOS_CSV = ROOT / "data" / "processed" / "puntos_geo_clean.csv"

# Columnas exactas verificadas contra los CSV del proyecto
COL_COD, COL_NOM, COL_FORM = "Codigo_Piso", "Nombre_Piso", "Formación"
COL_UICN, COL_BIO = "Evaluación_Final", "Bioclima_lista"
COL_X, COL_Y = "PO+ICP_formula_1", "2050_85_Reducción_(%)"
COL_HIST, COL_SUP = "Pérdida_Histórica_(%)", "Superficie_total_(km2)"
COL_REM, COL_EXP = "Superficie_remanente _(km2)", "2050_85_Expansión_(%)"  # (sic) espacio en el header original

PISOS_REQ = [COL_COD, COL_NOM, COL_FORM, COL_UICN, COL_BIO, COL_X, COL_Y,
             COL_HIST, COL_SUP, COL_REM, COL_EXP]
PUNTOS_REQ = ["Nombre_comunidad", "Región", "Localidad", "lat", "lon", "Altitud_limpia",
              "Categoria", "Subcategoría", "Codigo_Piso", "origen"]

UICN_ORDER = ["LC", "VU", "EN", "CR"]
UICN_COLORS = {"LC": "#4daf4a", "VU": "#ff7f00", "EN": "#e41a1c", "CR": "#984ea3"}
UICN_LABELS = {  # selector de la barra lateral
    "LC": "LC — Preocupación Menor (Bajo riesgo actual)",
    "VU": "VU — Vulnerable",
    "EN": "EN — En Peligro",
    "CR": "CR — En Peligro Crítico",
}
UICN_SHORT = {   # leyendas de los gráficos
    "LC": "LC — Preocupación Menor",
    "VU": "VU — Vulnerable",
    "EN": "EN — En Peligro",
    "CR": "CR — En Peligro Crítico",
}
LEG = "Estado UICN"
LEG_ORDER = [UICN_SHORT[c] for c in UICN_ORDER]
LEG_COLORS = {UICN_SHORT[c]: UICN_COLORS[c] for c in UICN_ORDER}

# Caja geográfica de Chile continental + Patagonia: descarta coordenadas corruptas
LAT_RANGE, LON_RANGE = (-57.0, -17.0), (-76.0, -66.0)

# Alturas (px) por pestaña
H_SCATTER, H_CRIT_MAX, H_DATA, H_MAP = 610, 560, 570, 600
ROW_H = 44  # alto de fila en la tabla de pisos críticos

# ----------------------------------------------------------------------------
# Estética oscura fija
# ----------------------------------------------------------------------------
PLOTLY_TEMPLATE = "plotly_dark"
MAP_STYLE = "carto-darkmatter"

CSS = """
:root{--bg:#0e1218;--side:#141a22;--card:#1a212b;--border:#2b3542;--text:#e7edf4;
      --muted:#98a5b6;--accent:#34c27a;--green:#34c27a;--warn:#fb7185}

/* --- Layout compacto --- */
[data-testid="stHeader"]{background:transparent;height:2.2rem;min-height:0}
.block-container{padding-top:2.4rem!important;padding-bottom:.4rem!important;
                 padding-left:1.6rem!important;padding-right:1.6rem!important;max-width:100%}
[data-testid="stVerticalBlock"]{gap:.55rem}
[data-testid="stSidebarUserContent"]{padding-top:.8rem}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]{gap:.45rem}
footer{visibility:hidden;height:0}
div[data-baseweb="tab-panel"]{padding-top:.5rem}
div[data-baseweb="tab-list"]{gap:.2rem}
button[data-baseweb="tab"]{padding:.35rem .9rem;height:auto}
button[data-baseweb="tab"] p{font-size:.86rem;font-weight:600;color:var(--muted)}
button[data-baseweb="tab"][aria-selected="true"] p{color:var(--accent)}
div[data-baseweb="tab-highlight"]{background:var(--accent)}

/* --- Colores base --- */
.stApp{background:var(--bg);color:var(--text)}
[data-testid="stSidebar"]{background:var(--side);border-right:1px solid var(--border)}
.stApp p,.stApp label,.stApp h1,.stApp h2,.stApp h3,.stApp h4,.stApp h5,
[data-testid="stWidgetLabel"] p,[data-testid="stMarkdownContainer"]{color:var(--text)}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{color:var(--muted)}

/* --- Cabecera --- */
.app-head{display:flex;align-items:center;gap:.85rem;margin:0 0 1.15rem 0}
.app-head img{flex:none;width:46px;height:46px}
.app-title{font-size:1.6rem;font-weight:800;letter-spacing:-.01em;line-height:1.1;color:var(--text)}
.app-sub{font-size:.82rem;color:var(--muted);margin-top:.15rem}

/* --- Tarjetas KPI (st.metric) --- */
[data-testid="stMetric"]{background:var(--card);border:1px solid var(--border);
    border-left:4px solid var(--accent);border-radius:10px;padding:.5rem .85rem .45rem .85rem}
[data-testid="stMetricLabel"] p{font-size:.7rem;font-weight:600;text-transform:uppercase;
    letter-spacing:.05em;color:var(--muted)}
[data-testid="stMetricValue"],[data-testid="stMetricValue"] div{font-size:1.65rem;font-weight:700;
    line-height:1.15;color:var(--text)}
[data-testid="stMetricDelta"],[data-testid="stMetricDelta"] div{font-size:.73rem;color:var(--muted)!important}
[data-testid="stMetricDelta"] svg{display:none}
.st-key-kpi_ciegos [data-testid="stMetric"]{border-left-color:var(--warn)}
.st-key-kpi_amenaza [data-testid="stMetric"]{border-left-color:#f59e0b}

/* --- Panel de interpretación --- */
.panel{background:var(--card);border:1px solid var(--border);border-radius:10px;
       padding:.8rem 1rem;height:__HPANEL__px;overflow:auto}
.panel .ph{font-size:.72rem;font-weight:700;text-transform:uppercase;letter-spacing:.05em;
           color:var(--accent);margin:.6rem 0 .15rem 0}
.panel .ph:first-child{margin-top:0}
.panel p{font-size:.84rem;line-height:1.45;margin:0 0 .3rem 0;color:var(--text)}

/* --- Widgets --- */
[data-baseweb="select"]>div{background:var(--card);border-color:var(--border)}
[data-baseweb="select"] *{color:var(--text)}
[data-baseweb="select"] [data-baseweb="tag"],span[data-baseweb="tag"]{background-color:var(--green)!important}
[data-baseweb="select"] [data-baseweb="tag"] span,span[data-baseweb="tag"] span,
[data-baseweb="select"] [data-baseweb="tag"] svg,span[data-baseweb="tag"] svg{color:#04140a!important;fill:#04140a!important}
[data-baseweb="select"]>div:focus-within{border-color:var(--green)!important;box-shadow:0 0 0 1px var(--green)}
[data-testid="stSlider"] [role="slider"]{background-color:var(--green)!important;box-shadow:none}
[data-testid="stSliderThumbValue"]{color:var(--green)!important;font-weight:600}
[data-testid="stCheckbox"] input:checked+div,[data-testid="stRadio"] input:checked+div{border-color:var(--green)!important}
[data-baseweb="popover"] ul,[data-baseweb="popover"] [role="listbox"]{background:var(--card)}
[data-baseweb="popover"] li,[data-baseweb="popover"] li *{color:var(--text)}
[data-baseweb="popover"] li:hover{background:var(--border)}
[data-testid="stTickBarMin"],[data-testid="stTickBarMax"]{color:var(--text)}
[data-testid="stDownloadButton"] button{background:var(--card);border:1px solid var(--border);color:var(--text)}
[data-testid="stDownloadButton"] button p{color:var(--text)}
""".replace("__HPANEL__", str(H_SCATTER))

ICON_PATH = ROOT / "assets" / "favicon.png"


@lru_cache(maxsize=1)
def tree_icon() -> Image.Image:
    """Icono del proyecto (favicon + cabecera), recortado a su contenido."""
    im = Image.open(ICON_PATH).convert("RGBA")
    bbox = im.getchannel("A").getbbox()          # recorta el margen transparente
    if bbox:
        im = im.crop(bbox)
    side = max(im.size)                           # lo deja cuadrado
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(im, ((side - im.width) // 2, (side - im.height) // 2))
    return canvas.resize((256, 256), Image.LANCZOS)


@lru_cache(maxsize=1)
def tree_icon_b64() -> str:
    buf = io.BytesIO()
    tree_icon().save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def show(fig, **kw):
    """Plotly con la plantilla propia (theme=None evita que Streamlit la sobrescriba)."""
    cfg = {"displayModeBar": False}
    try:
        st.plotly_chart(fig, width="stretch", theme=None, config=cfg, **kw)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, theme=None, config=cfg, **kw)


def style_fig(fig, height: int):
    fig.update_layout(template=PLOTLY_TEMPLATE, height=height,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      margin=dict(l=8, r=8, t=28, b=8), font=dict(size=12))
    return fig


def with_legend_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Añade la columna 'Estado UICN' con el significado completo de cada sigla."""
    out = df.copy()
    out[LEG] = out[COL_UICN].astype(str).map(UICN_SHORT)
    return out


# ----------------------------------------------------------------------------
# Carga de datos y filtros (lógica sin cambios)
# ----------------------------------------------------------------------------
def check_columns(df: pd.DataFrame, required: list, name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        st.error(f"`{name}` no contiene las columnas esperadas: {missing}")
        st.stop()


def parse_list(value) -> list:
    """'['Templado Oceánico', ...]' (string) -> lista de Python."""
    try:
        out = ast.literal_eval(value) if isinstance(value, str) else []
        return out if isinstance(out, list) else []
    except (ValueError, SyntaxError):
        return []


@st.cache_data
def load_pisos() -> pd.DataFrame:
    df = pd.read_csv(PISOS_CSV)
    check_columns(df, PISOS_REQ, PISOS_CSV.name)
    df["bioclimas"] = df[COL_BIO].apply(parse_list)
    df["bioclimas_txt"] = df["bioclimas"].apply(", ".join)
    df[COL_UICN] = pd.Categorical(df[COL_UICN], categories=UICN_ORDER, ordered=True)
    return df


@st.cache_data
def load_puntos() -> pd.DataFrame:
    df = pd.read_csv(PUNTOS_CSV)
    check_columns(df, PUNTOS_REQ, PUNTOS_CSV.name)
    n0 = len(df)
    df = df.dropna(subset=["lat", "lon"])
    df = df[df["lat"].between(*LAT_RANGE) & df["lon"].between(*LON_RANGE)].copy()
    df.attrs["descartados"] = n0 - len(df)
    # Codigo_Piso puede traer varios pisos separados por coma ('P1, P7')
    df["pisos_set"] = df["Codigo_Piso"].fillna("").apply(
        lambda s: {p.strip() for p in str(s).split(",") if p.strip()})
    return df


def apply_piso_filters(df, bios, forms, uicn):
    mask = (df[COL_FORM].isin(forms)
            & df[COL_UICN].isin(uicn)
            & df["bioclimas"].apply(lambda lst: bool(set(lst) & set(bios))))
    return df[mask]


# ----------------------------------------------------------------------------
# Página
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Vulnerabilidad de la vegetación de Chile",
                   page_icon=tree_icon(), layout="wide")
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

if not (PISOS_CSV.exists() and PUNTOS_CSV.exists()):
    st.error("Faltan archivos en `data/processed/` (pisos_master_clean.csv, puntos_geo_clean.csv).")
    st.stop()

pisos, puntos = load_pisos(), load_puntos()

# --- Barra lateral: filtros ------------------------------------------------------
st.sidebar.markdown("##### :material/filter_alt: Filtros de ecosistemas")
all_bios = sorted({b for lst in pisos["bioclimas"] for b in lst})
all_forms = sorted(pisos[COL_FORM].dropna().unique())
sel_bios = st.sidebar.multiselect(
    "Bioclima", all_bios, default=all_bios,
    help="Tipo de clima dominante donde crece cada vegetación (por ejemplo, Mediterráneo o Templado). "
         "Quita los que no te interesen.")
sel_forms = st.sidebar.multiselect(
    "Formación vegetal", all_forms, default=all_forms,
    help="Gran tipo de vegetación: bosque, matorral, herbazal, desierto, etc.")
sel_uicn = st.sidebar.multiselect(
    "Estado de conservación (UICN)", UICN_ORDER, default=UICN_ORDER,
    format_func=lambda c: UICN_LABELS[c],
    help="Clasificación oficial de riesgo de desaparición de cada ecosistema, de menor (LC) a mayor "
         "gravedad (CR), según criterios de la UICN.")

st.sidebar.markdown("##### :material/tune: Umbrales de «doble amenaza»")
p75 = float(pisos[COL_Y].quantile(0.75))
thr_y = st.sidebar.slider(
    "Pérdida climática 2050 mínima (%)", 0.0, 100.0, round(p75, 1), 0.5,
    help="Porcentaje del territorio climáticamente apto que cada ecosistema perdería hacia 2050 en el "
         "escenario pesimista (RCP8.5). Por defecto, el 25 % de pisos más afectados.")
thr_x = st.sidebar.slider(
    "Protección máxima (%)", 0.0, 20.0, 1.0, 0.1,
    help="Porcentaje de la superficie del ecosistema que está dentro de parques, reservas u otras áreas "
         "protegidas. Un valor bajo significa que casi no tiene resguardo legal.")

view = apply_piso_filters(pisos, sel_bios, sel_forms, sel_uicn)
amenaza = view[(view[COL_Y] >= thr_y) & (view[COL_X] < thr_x)]
ciegos = amenaza[amenaza[COL_UICN] == "LC"]
n_riesgo = int((amenaza[COL_UICN] != "LC").sum())

# --- Cabecera + KPI -----------------------------------------------------------------
st.markdown(
    f'<div class="app-head"><img src="data:image/png;base64,{tree_icon_b64()}" alt="">'
    '<div>'
    '<div class="app-title">Vulnerabilidad de la vegetación de Chile</div>'
    '<div class="app-sub">125 pisos de vegetación (Luebert &amp; Pliscoff) · cambio climático 2050 · '
    'áreas protegidas · registros georreferenciados</div></div></div>',
    unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
with k1, st.container(key="kpi_total"):
    st.metric("Ecosistemas filtrados", f"{len(view)}",
              delta=f"{len(view) / len(pisos) * 100:.0f} % de los {len(pisos)} pisos del país",
              delta_color="off", help="Pisos de vegetación que cumplen los filtros de la barra lateral.")
with k2, st.container(key="kpi_amenaza"):
    st.metric("Pisos en doble amenaza", f"{len(amenaza)}",
              delta=f"{n_riesgo} ya clasificados VU / EN / CR", delta_color="off",
              help="Pisos con alta pérdida climática proyectada y muy poca superficie protegida "
                   "(según los umbrales de la barra lateral).")
with k3, st.container(key="kpi_ciegos"):
    st.metric("Puntos ciegos", f"{len(ciegos)}",
              delta="LC hoy, sin alerta oficial", delta_color="off",
              help="Pisos catalogados como Preocupación Menor (LC) que, sin embargo, están en la zona de "
                   "doble amenaza: el clima futuro los pondría en riesgo y casi no tienen protección.")
with k4, st.container(key="kpi_mediana"):
    med_v, med_all = view[COL_Y].median(), pisos[COL_Y].median()
    st.metric("Contracción climática 2050 (mediana)",
              f"{med_v:.0f} %" if pd.notna(med_v) else "—",
              delta=f"Mediana nacional: {med_all:.0f} %", delta_color="off",
              help="Mitad de los pisos filtrados pierde más de este porcentaje de su área climática "
                   "apta (escenario RCP8.5).")

# --- Pestañas --------------------------------------------------------------------------
tab_gap, tab_crit, tab_map, tab_data = st.tabs([
    ":material/scatter_plot: Brecha Climática vs. Protección",
    ":material/crisis_alert: Pisos Críticos (Doble Amenaza)",
    ":material/map: Mapa de Comunidades Singulares",
    ":material/table_view: Explorador de Datos",
])

# 1) Dispersión + panel de interpretación
with tab_gap:
    c_fig, c_txt = st.columns([3.3, 1])
    with c_fig:
        if view.empty:
            st.warning("Los filtros no dejan ningún piso.")
        else:
            fig = px.scatter(
                with_legend_labels(view), x=COL_X, y=COL_Y, color=LEG,
                category_orders={LEG: LEG_ORDER}, color_discrete_map=LEG_COLORS,
                hover_name=COL_NOM,
                hover_data={COL_COD: True, COL_FORM: True, "bioclimas_txt": True,
                            COL_HIST: ":.1f", COL_EXP: ":.1f", COL_SUP: ":,.0f",
                            COL_X: ":.2f", COL_Y: ":.1f"},
                labels={COL_X: "Superficie protegida, PO+ICP (%)",
                        COL_Y: "Pérdida climática 2050, RCP8.5 (%)",
                        "bioclimas_txt": "Bioclima(s)"},
                opacity=0.9, template=PLOTLY_TEMPLATE)
            fig.update_traces(marker=dict(size=11, line=dict(width=0.5, color="white")))
            # Cuadrante de doble amenaza, bien visible
            fig.add_shape(type="rect", x0=-3, x1=thr_x, y0=thr_y, y1=105, xref="x", yref="y",
                          fillcolor="rgba(231, 76, 60, 0.22)",
                          line=dict(color="rgba(255, 170, 150, 0.85)", width=1.2, dash="dot"),
                          layer="below")
            fig.add_hline(y=thr_y, line_dash="dash", line_color="gray")
            fig.add_vline(x=thr_x, line_dash="dash", line_color="gray")
            fig.add_annotation(x=thr_x, y=104, xref="x", yref="y", text="  DOBLE AMENAZA",
                               showarrow=False, xanchor="left", yanchor="top",
                               font=dict(size=11, color="#ffb4a8"))
            style_fig(fig, H_SCATTER)
            fig.update_xaxes(range=[-3, 103])
            fig.update_yaxes(range=[-3, 105])
            fig.update_layout(legend=dict(orientation="h", y=1.07, x=0, title=None))
            show(fig)
    with c_txt:
        st.markdown(
            f'<div class="panel">'
            f'<div class="ph">Cómo leerlo</div>'
            f'<p>Cada punto es un piso de vegetación. Más <b>arriba</b> = más área climática apta '
            f'perdida hacia 2050. Más a la <b>derecha</b> = más superficie protegida.</p>'
            f'<div class="ph">Zona sombreada</div>'
            f'<p>Mucha pérdida y casi sin protección: <b>{len(amenaza)}</b> pisos en esta vista, '
            f'de los cuales <b>{len(ciegos)}</b> aún figuran como LC (puntos ciegos).</p>'
            f'<div class="ph">A tener en cuenta</div>'
            f'<p>La pérdida mide <b>clima</b> proyectado, no destrucción actual del hábitat. '
            f'Pasa el cursor por un punto para ver el piso.</p></div>',
            unsafe_allow_html=True)

# 2) Pisos críticos: tabla + Top 10
with tab_crit:
    if amenaza.empty:
        st.info("Con los filtros y umbrales actuales no hay pisos en doble amenaza.")
    else:
        c_tab, c_bar = st.columns([1.15, 1])
        ranked = amenaza.sort_values(COL_Y, ascending=False)
        h_crit = min(H_CRIT_MAX, ROW_H * (len(ranked) + 1) + 3)  # sin filas vacías
        with c_tab:
            tbl = ranked[[COL_COD, COL_NOM, COL_UICN, COL_Y, COL_X, COL_HIST]].copy()
            tbl[COL_UICN] = tbl[COL_UICN].astype(str)
            tbl.columns = ["Código", "Piso de vegetación", "UICN", "Pérdida clim. 2050 (%)",
                           "Protección (%)", "Pérdida histórica (%)"]
            try:
                st.dataframe(tbl.round(1), hide_index=True, height=h_crit, row_height=ROW_H)
            except TypeError:  # versiones sin row_height
                st.dataframe(tbl.round(1), hide_index=True, height=h_crit)
        with c_bar:
            top = with_legend_labels(ranked.head(10))
            top["etiqueta"] = top[COL_COD] + " · " + top[COL_NOM].str.slice(0, 26) + "…"
            bar = px.bar(
                top, x=COL_Y, y="etiqueta", orientation="h", color=LEG,
                category_orders={LEG: LEG_ORDER}, color_discrete_map=LEG_COLORS,
                text=top[COL_Y].round(0).astype(int).astype(str) + " %",
                hover_name=COL_NOM,
                hover_data={COL_COD: True, COL_X: ":.2f", "etiqueta": False, COL_Y: ":.1f"},
                labels={COL_Y: "Pérdida climática 2050 (%)", "etiqueta": ""},
                template=PLOTLY_TEMPLATE)
            style_fig(bar, h_crit)
            bar.update_yaxes(autorange="reversed")
            bar.update_xaxes(range=[0, 108])
            bar.update_traces(textposition="outside", cliponaxis=False)
            bar.update_layout(title=dict(text="Top 10 por pérdida climática", x=0, font=dict(size=13)),
                              margin=dict(l=8, r=8, t=34, b=8),
                              legend=dict(orientation="h", y=-0.14, x=0, title=None))
            show(bar)

# 3) Mapa
with tab_map:
    m1, m2, m3 = st.columns([1.6, 2.4, 1.6])
    color_by = m1.radio("Colorear por", ["Categoria", "origen", "Subcategoría"], horizontal=True,
                        help="Elige cómo diferenciar los registros: por categoría ecológica, por "
                             "fuente del dato o por subcategoría.")
    cats = sorted(puntos["Categoria"].dropna().unique())
    sel_cats = m2.multiselect("Categoría del registro", cats, default=cats,
                              help="Intrazonal: comunidad dentro de su zona climática habitual. "
                                   "Extrazonal: fuera de ella. Otra unidad: otras formaciones singulares.")
    only_filtered = m3.checkbox("Solo pisos filtrados", value=False,
                                help="Muestra únicamente registros asociados a los pisos que pasan los "
                                     "filtros laterales (excluye registros sin piso asignado).")
    pts = puntos[puntos["Categoria"].isin(sel_cats)]
    if only_filtered:
        keep = set(view[COL_COD])
        pts = pts[pts["pisos_set"].apply(lambda s: bool(s & keep))]
    st.caption(f"{len(pts):,} registros · {puntos.attrs.get('descartados', 0)} descartados por coordenadas "
               "ausentes o erróneas · el muestreo se concentra en el centro-sur: los vacíos no implican ausencia.")
    if pts.empty:
        st.warning("Sin registros para esta combinación de filtros.")
    else:
        kwargs = dict(
            lat="lat", lon="lon", color=color_by, hover_name="Nombre_comunidad",
            hover_data={"Región": True, "Localidad": True, "Altitud_limpia": ":.0f",
                        "Subcategoría": True, "Codigo_Piso": True, "origen": True,
                        "lat": ":.3f", "lon": ":.3f"},
            zoom=2.6, center=dict(lat=-37, lon=-71), opacity=0.75, template=PLOTLY_TEMPLATE,
            color_discrete_sequence=px.colors.qualitative.Bold)
        if hasattr(px, "scatter_map"):          # plotly >= 5.24
            mfig = px.scatter_map(pts, **kwargs)
            mfig.update_layout(map_style=MAP_STYLE)
        else:                                   # plotly más antiguo
            mfig = px.scatter_mapbox(pts, **kwargs)
            mfig.update_layout(mapbox_style=MAP_STYLE)
        mfig.update_traces(marker=dict(size=6))
        style_fig(mfig, H_MAP)
        mfig.update_layout(margin=dict(l=0, r=0, t=0, b=0),
                           legend=dict(orientation="h", y=1.0, x=0, title=None,
                                       bgcolor="rgba(0,0,0,0.35)"))
        show(mfig)

# 4) Explorador
with tab_data:
    cols = [COL_COD, COL_NOM, COL_FORM, "bioclimas_txt", COL_UICN, COL_HIST, COL_Y, COL_EXP, COL_X, COL_SUP]
    full = view[cols].copy()
    full[COL_UICN] = full[COL_UICN].astype(str)
    st.dataframe(full.round(2), hide_index=True, height=H_DATA)
    st.download_button("Descargar selección (CSV)", full.to_csv(index=False).encode("utf-8"),
                       file_name="pisos_filtrados.csv", mime="text/csv",
                       icon=":material/download:",
                       help="Descarga en CSV los pisos que pasan los filtros actuales.")