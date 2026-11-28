"""
Fase 2 - EDA y Diagnóstico de Brechas de Conservación
Pisos de vegetación de Chile (Luebert & Pliscoff)
Entradas: pisos_master_clean.csv (N=125), puntos_geo_clean.csv
Salidas: reports/figures/*.png (300 dpi) + resumen impreso
"""
import re
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent
IN_DIR = BASE / "data" / "processed"       # salidas de Fase 1 (ETL)
FIGS = BASE / "reports" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 300, "font.size": 9})

COL_CLIMA = "2050_85_Reducción_(%)"
COL_PROT = "PO+ICP_formula_1"


# --------------------------------------------------------------------------
# CARGA
# --------------------------------------------------------------------------
def load_clean():
    master = pd.read_csv(IN_DIR / "pisos_master_clean.csv")
    puntos = pd.read_csv(IN_DIR / "puntos_geo_clean.csv")
    return master, puntos


# --------------------------------------------------------------------------
# 1. DOBLE AMENAZA: clima (2050_85) x protección (PO+ICP_formula_1)
# --------------------------------------------------------------------------
def analisis_doble_amenaza(master):
    df = master.copy()
    df[COL_CLIMA] = pd.to_numeric(df[COL_CLIMA], errors="coerce")
    df[COL_PROT] = pd.to_numeric(df[COL_PROT], errors="coerce")
    df = df.dropna(subset=[COL_CLIMA, COL_PROT])

    p_clima = df[COL_CLIMA].quantile(0.75)   # alta pérdida = top 25%
    p_prot = df[COL_PROT].quantile(0.25)     # baja protección = bottom 25%

    df["alta_perdida"] = df[COL_CLIMA] >= p_clima
    df["baja_proteccion"] = df[COL_PROT] <= p_prot
    df["doble_amenaza"] = df["alta_perdida"] & df["baja_proteccion"]

    criticos = df[df["doble_amenaza"] & df["Evaluación_Final"].isin(["LC", "VU"])].copy()
    criticos = criticos.sort_values(COL_CLIMA, ascending=False)

    # --- Figura 1: cuadrantes ---
    fig, ax = plt.subplots(figsize=(7, 6))
    palette = {"LC": "#4daf4a", "VU": "#ff7f00", "EN": "#e41a1c", "CR": "#984ea3"}
    colors = df["Evaluación_Final"].map(palette).fillna("#999999")
    ax.scatter(df[COL_PROT], df[COL_CLIMA], c=colors, alpha=0.75, s=45, edgecolor="white", linewidth=0.4)
    ax.axvline(p_prot, ls="--", c="gray", lw=1)
    ax.axhline(p_clima, ls="--", c="gray", lw=1)
    ax.set_xlabel("Proporción protegida (PO+ICP formula 1)")
    ax.set_ylabel("Pérdida proyectada 2050 RCP8.5 (%)")
    ax.set_title("Brecha Climática vs. Protección — Pisos de Vegetación")
    for _, r in criticos.head(8).iterrows():
        ax.annotate(r["Codigo_Piso"], (r[COL_PROT], r[COL_CLIMA]), fontsize=6, alpha=0.8)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c, label=l, markersize=7)
               for l, c in palette.items()]
    ax.legend(handles=handles, title="UICN", fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGS / "01_doble_amenaza_cuadrantes.png")
    plt.close(fig)

    return criticos[["Codigo_Piso", "Nombre_Piso", "Evaluación_Final", COL_CLIMA, COL_PROT]], \
           {"umbral_perdida_p75": round(p_clima, 2), "umbral_proteccion_p25": round(p_prot, 4),
            "n_doble_amenaza_total": int(df["doble_amenaza"].sum()),
            "n_criticos_lc_vu": len(criticos)}


# --------------------------------------------------------------------------
# 2. DISTRIBUCIÓN POR BIOCLIMA / FORMACIÓN
# --------------------------------------------------------------------------
def analisis_bioclima_formacion(master):
    bio_cols = [c for c in master.columns if c.startswith("bioclima_")]
    df = master.copy()

    # Explota: cada piso puede tener >1 bioclima -> una fila por combinación piso-bioclima
    melted = df.melt(
        id_vars=["Codigo_Piso", "Pérdida_Histórica_(%)", "Pérdida_proyectada_50_años_(%)"],
        value_vars=bio_cols, var_name="bioclima", value_name="presente"
    )
    melted["presente"] = melted["presente"].astype(str).isin(["True", "1", "1.0"])
    melted = melted[melted["presente"]].copy()
    melted["bioclima"] = melted["bioclima"].str.replace("bioclima_", "", regex=False)

    rank_bioclima = (
        melted.groupby("bioclima")[["Pérdida_Histórica_(%)", "Pérdida_proyectada_50_años_(%)"]]
        .median().round(2).sort_values("Pérdida_proyectada_50_años_(%)", ascending=False)
    )

    rank_formacion = (
        df.groupby("Formación")[["Pérdida_Histórica_(%)", "Pérdida_proyectada_50_años_(%)"]]
        .agg(["median", "count"])
    )
    rank_formacion.columns = ["_".join(c) for c in rank_formacion.columns]
    rank_formacion = rank_formacion.sort_values("Pérdida_proyectada_50_años_(%)_median", ascending=False)

    # --- Figura 2: boxplot pérdida proyectada por macro-bioclima (agrupando sub-tipos) ---
    melted["macro_bioclima"] = melted["bioclima"].str.split().str[0]  # Mediterráneo/Templado/Tropical/Boreal
    order = (melted.groupby("macro_bioclima")["Pérdida_proyectada_50_años_(%)"]
             .median().sort_values(ascending=False).index)

    fig, ax = plt.subplots(figsize=(7, 5))
    data_box = [melted.loc[melted["macro_bioclima"] == g, "Pérdida_proyectada_50_años_(%)"].dropna() for g in order]
    ax.boxplot(data_box, tick_labels=list(order), showmeans=True)
    ax.set_ylabel("Pérdida proyectada a 50 años (%)")
    ax.set_title("Pérdida Proyectada por Macro-Bioclima")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(FIGS / "02_boxplot_bioclima.png")
    plt.close(fig)

    return rank_bioclima, rank_formacion


# --------------------------------------------------------------------------
# 3. EXTRACCIÓN TAXONÓMICA (regex sobre Nombre_Piso)
# --------------------------------------------------------------------------
GENUS_PATTERN = re.compile(r"\b([A-Z][a-záéíóúñ]+)\s+[a-záéíóúñ]+")
STOPWORDS = {"De", "La", "El", "Los", "Las", "Del", "Con", "Sin", "En", "Y"}
# Términos de formación/fisonomía vegetal que aparecen como primera palabra de Nombre_Piso
# (se capitalizan por estar al inicio de oración, NO son géneros botánicos)
FORMACIONES = {"Bosque", "Matorral", "Herbazal", "Turbera", "Estepa", "Estepas",
               "Desierto", "Dunas", "Pradera", "Vega", "Humedal"}


def extraer_generos(nombre):
    nombre = str(nombre)
    primera_palabra = nombre.split()[0] if nombre.split() else ""
    generos = set()
    for m in GENUS_PATTERN.finditer(nombre):
        g = m.group(1)
        # descarta stopwords, la palabra inicial de la frase y términos de formación conocidos
        if g in STOPWORDS or g in FORMACIONES or g == primera_palabra and m.start() == 0:
            continue
        if len(g) > 2:
            generos.add(g)
    return sorted(generos)


def analisis_taxonomico(master):
    df = master.copy()
    df["generos"] = df["Nombre_Piso"].apply(extraer_generos)
    exploded = df.explode("generos").dropna(subset=["generos"])

    top_generos = exploded["generos"].value_counts().head(15)

    vuln_genero = (
        exploded.groupby("generos")
        .agg(n_pisos=("Codigo_Piso", "nunique"),
             perdida_hist_media=("Pérdida_Histórica_(%)", "mean"),
             perdida_proy_media=("Pérdida_proyectada_50_años_(%)", "mean"))
        .query("n_pisos >= 3")
        .sort_values("perdida_proy_media", ascending=False)
        .round(2)
    )
    return top_generos, vuln_genero


# --------------------------------------------------------------------------
# 4. EXPLORACIÓN GEOESPACIAL
# --------------------------------------------------------------------------
def analisis_geoespacial(puntos):
    df = puntos.dropna(subset=["lat"]).copy()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for origen, sub in df.groupby("origen"):
        axes[0].hist(sub["lat"], bins=25, alpha=0.6, label=origen)
    axes[0].set_xlabel("Latitud (°S, negativo)")
    axes[0].set_ylabel("N° registros")
    axes[0].set_title("Distribución Latitudinal")
    axes[0].legend(fontsize=7)

    alt = df.dropna(subset=["Altitud_limpia"])
    for origen, sub in alt.groupby("origen"):
        if len(sub) > 0:
            axes[1].hist(sub["Altitud_limpia"], bins=20, alpha=0.6, label=origen)
    axes[1].set_xlabel("Altitud (m)")
    axes[1].set_title("Distribución Altitudinal")
    axes[1].legend(fontsize=7)

    fig.tight_layout()
    fig.savefig(FIGS / "03_distribucion_geoespacial.png")
    plt.close(fig)

    stats = {
        "lat_mediana": round(df["lat"].median(), 2),
        "lat_min": round(df["lat"].min(), 2),
        "lat_max": round(df["lat"].max(), 2),
        "altitud_mediana_m": round(alt["Altitud_limpia"].median(), 1) if len(alt) else None,
        "n_con_altitud": len(alt),
        "n_sin_altitud": len(df) - len(alt),
    }
    return stats


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    master, puntos = load_clean()

    criticos, meta_amenaza = analisis_doble_amenaza(master)
    rank_bioclima, rank_formacion = analisis_bioclima_formacion(master)
    top_generos, vuln_genero = analisis_taxonomico(master)
    geo_stats = analisis_geoespacial(puntos)

    print("=== 1. DOBLE AMENAZA (clima alto + baja protección, LC/VU) ===")
    print(meta_amenaza)
    print(criticos.head(10).to_string(index=False))

    print("\n=== 2. TOP 5 BIOCLIMAS POR PÉRDIDA PROYECTADA (mediana) ===")
    print(rank_bioclima.head(5))

    print("\n=== TOP 5 FORMACIONES POR PÉRDIDA PROYECTADA (mediana) ===")
    print(rank_formacion.head(5))

    print("\n=== 3. TOP 10 GÉNEROS BOTÁNICOS MÁS FRECUENTES ===")
    print(top_generos.head(10))
    print("\n=== GÉNEROS (n>=3 pisos) MÁS VULNERABLES (pérdida proyectada media) ===")
    print(vuln_genero.head(8))

    print("\n=== 4. ESTADÍSTICAS GEOESPACIALES ===")
    print(geo_stats)

    print(f"\nFiguras guardadas en: {FIGS}")


if __name__ == "__main__":
    main()