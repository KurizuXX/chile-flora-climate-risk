"""
ETL Pipeline - Pisos de Vegetación Chile (Luebert & Pliscoff)
Fase 1: Limpieza, normalización e integridad.
Salidas: pisos_master_clean.csv (N=125) y puntos_geo_clean.csv (registros puntuales)
"""
import pandas as pd
import numpy as np
import re

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW = f"{BASE_DIR / 'data' / 'raw'}/"
OUT = f"{BASE_DIR / 'data' / 'processed'}/"

# --------------------------------------------------------------------------
# 1. CARGA + NORMALIZACIÓN DE CLAVES
# --------------------------------------------------------------------------
def load_raw():
    d = {
        "cambio":   pd.read_csv(f"{RAW}cambio_climatico.csv"),
        "estado":   pd.read_csv(f"{RAW}estado_conservacion.csv"),
        "otras":    pd.read_csv(f"{RAW}otras_unidades_vegetacin.csv"),
        "extra":    pd.read_csv(f"{RAW}extra_intrazonal.csv"),
        "repr":     pd.read_csv(f"{RAW}representatividad.csv"),
        "bioclima": pd.read_csv(f"{RAW}pisos_bioclimas.csv"),
    }
    # Normaliza nombre de clave a 'Codigo_Piso' en todas partes
    d["estado"] = d["estado"].rename(columns={"Código_Piso": "Codigo_Piso"})
    d["bioclima"] = d["bioclima"].rename(columns={"Codigo": "Codigo_Piso"})
    return d


# --------------------------------------------------------------------------
# 2. REPRESENTATIVIDAD: drop filas resumen + ha -> km2
# --------------------------------------------------------------------------
def clean_representatividad(df):
    df = df.copy()
    # (1) elimina filas resumen (Codigo_Piso nulo) -> deben ser exactamente 4
    n_before = len(df)
    df = df[df["Codigo_Piso"].notna() & (df["Codigo_Piso"].str.strip() != "")]
    n_dropped = n_before - len(df)
    assert n_dropped == 4, f"Se esperaban 4 filas resumen eliminadas, se eliminaron {n_dropped}"

    # (2) castea a numérico todas las columnas de superficie y PO_formula, divide /100 las de superficie
    surf_cols = [c for c in df.columns if "Superficie" in c]
    formula_cols = [c for c in df.columns if "formula" in c]
    for c in surf_cols + formula_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df[surf_cols] = df[surf_cols] / 100.0

    df["Codigo_Piso"] = df["Codigo_Piso"].str.strip()
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# 3. PISOS_BIOCLIMAS: 184 -> 125 (agregación sin pérdida, opción A: lista + onehot)
# --------------------------------------------------------------------------
def consolidate_bioclimas(df):
    df = df.copy()
    df["Codigo_Piso"] = df["Codigo_Piso"].str.strip()

    agg = (
        df.groupby("Codigo_Piso")
          .agg(Bioclima_lista=("Bioclima", lambda s: sorted(set(s.dropna()))),
               n_bioclimas=("Bioclima", lambda s: s.dropna().nunique()))
          .reset_index()
    )
    # One-hot adicional (no destructivo, vive junto a la lista)
    onehot = (
        pd.get_dummies(df[["Codigo_Piso", "Bioclima"]].dropna(), columns=["Bioclima"], prefix="bioclima")
          .groupby("Codigo_Piso").max().reset_index()
    )
    agg = agg.merge(onehot, on="Codigo_Piso", how="left")

    assert agg["Codigo_Piso"].nunique() == len(agg), "Duplicados tras agregación de bioclimas"
    return agg


# --------------------------------------------------------------------------
# 4. EXTRA_INTRAZONAL: s.d.->NaN, Altitud rango->promedio, Codigo_Piso N:M
# --------------------------------------------------------------------------
def _altitud_to_float(val):
    if pd.isna(val):
        return np.nan
    val = str(val).strip()
    if val.lower() in ("s.d.", "nan", ""):
        return np.nan
    m = re.match(r"^(\d+(\.\d+)?)\s*-\s*(\d+(\.\d+)?)$", val)
    if m:
        lo, hi = float(m.group(1)), float(m.group(3))
        return (lo + hi) / 2
    try:
        return float(val)
    except ValueError:
        return np.nan  # texto residual no numérico (ej. descripciones de lugar)


def clean_extra_intrazonal(df):
    df = df.copy()
    df = df.replace("s.d.", np.nan)
    df["Altitud_limpia"] = df["Altitud"].apply(_altitud_to_float)
    df["Latdec"] = pd.to_numeric(df["Latdec"], errors="coerce")
    df["Longdec"] = pd.to_numeric(df["Longdec"], errors="coerce")

    # Tabla puente N:M para Codigo_Piso multi-valor ("P13, P15" -> dos filas puente)
    bridge = df[["ID", "Codigo_Piso"]].dropna().copy()
    bridge["Codigo_Piso"] = bridge["Codigo_Piso"].str.split(",")
    bridge = bridge.explode("Codigo_Piso")
    bridge["Codigo_Piso"] = bridge["Codigo_Piso"].str.strip()

    return df, bridge


# --------------------------------------------------------------------------
# 5. OTRAS_UNIDADES_VEGETACION: punto decimal sobrante en latdec
# --------------------------------------------------------------------------
def clean_otras(df):
    df = df.copy()
    df["latdec"] = (
        df["latdec"].astype(str).str.strip()
        .str.replace(r"\.$", "", regex=True)   # quita punto final sobrante
        .pipe(pd.to_numeric, errors="coerce")
    )
    df["londec"] = pd.to_numeric(df["londec"], errors="coerce")
    return df


# --------------------------------------------------------------------------
# 6. ENSAMBLAJE TABLA MAESTRA (N=125) + TABLA DE PUNTOS
# --------------------------------------------------------------------------
def build_master(d):
    cambio = d["cambio"].copy()
    cambio["Codigo_Piso"] = cambio["Codigo_Piso"].str.strip()
    estado = d["estado"].copy()
    estado["Codigo_Piso"] = estado["Codigo_Piso"].str.strip()
    repr_clean = clean_representatividad(d["repr"])
    bioclima_agg = consolidate_bioclimas(d["bioclima"])

    master = (
        estado
        .merge(cambio.drop(columns=["Nombre_Piso"]), on="Codigo_Piso", how="left")
        .merge(repr_clean.drop(columns=["Nombre_Piso"]), on="Codigo_Piso", how="left",
               suffixes=("", "_repr"))
        .merge(bioclima_agg, on="Codigo_Piso", how="left")
    )
    return master


def build_puntos_geo(d):
    extra_clean, bridge = clean_extra_intrazonal(d["extra"])
    otras_clean = clean_otras(d["otras"])

    extra_clean["origen"] = "extra_intrazonal"
    otras_clean["origen"] = "otras_unidades"

    # Esquema común mínimo para unificar como "puntos geográficos"
    extra_std = extra_clean.rename(columns={"Latdec": "lat", "Longdec": "lon"})[
        ["ID", "Nombre_comunidad", "Región", "Localidad", "lat", "lon",
         "Altitud_limpia", "Categoria", "Subcategoría", "Codigo_Piso", "origen"]
    ]
    otras_std = otras_clean.rename(
        columns={"Otras unidades de vegetación (cartografía puntual)": "Nombre_comunidad",
                 "Region": "Región", "latdec": "lat", "londec": "lon"}
    )
    otras_std["ID"] = np.nan
    otras_std["Altitud_limpia"] = np.nan
    otras_std["Categoria"] = "Otra unidad"
    otras_std["Subcategoría"] = np.nan
    otras_std["Codigo_Piso"] = np.nan
    otras_std = otras_std[["ID", "Nombre_comunidad", "Región", "Localidad", "lat", "lon",
                            "Altitud_limpia", "Categoria", "Subcategoría", "Codigo_Piso", "origen"]]

    puntos = pd.concat([extra_std, otras_std], ignore_index=True)
    return puntos, bridge


# --------------------------------------------------------------------------
# 7. VALIDACIÓN DE INTEGRIDAD
# --------------------------------------------------------------------------
def validate(master, repr_clean, estado, puntos):
    assert master["Codigo_Piso"].nunique() == 125, \
        f"Tabla maestra no tiene 125 pisos únicos: {master['Codigo_Piso'].nunique()}"
    assert len(master) == 125, f"Tabla maestra tiene {len(master)} filas, se esperaban 125"

    # Consistencia ha->km2: comparar superficie_total de repr (ya /100) vs estado_conservacion
    chk = repr_clean.merge(
        estado[["Codigo_Piso", "Superficie_total_(km2)"]], on="Codigo_Piso", suffixes=("_repr", "_estado")
    )
    diff = (chk["Superficie_total_(km2)_repr"] - chk["Superficie_total_(km2)_estado"]).abs()
    rel_diff = diff / chk["Superficie_total_(km2)_estado"].replace(0, np.nan)
    assert (rel_diff.fillna(0) < 0.02).mean() > 0.95, \
        "Más del 5% de los pisos difiere >2% entre representatividad(ha->km2) y estado_conservacion"

    # Coordenadas dentro de un bounding box laxo para Chile continental + insular cercano
    coords = puntos.dropna(subset=["lat", "lon"])
    bad = coords[~coords["lat"].between(-56, -17) | ~coords["lon"].between(-76, -66)]
    assert len(bad) / max(len(coords), 1) < 0.02, \
        f"Demasiadas coordenadas fuera de rango Chile continental: {len(bad)} de {len(coords)}"

    return {
        "n_pisos_master": int(master["Codigo_Piso"].nunique()),
        "n_cols_master": master.shape[1],
        "n_puntos_geo": len(puntos),
        "n_nulos_lat_lon": int(puntos[["lat", "lon"]].isna().any(axis=1).sum()),
        "coords_fuera_rango": len(bad),
        "diff_superficie_media_pct": round(rel_diff.fillna(0).mean() * 100, 3),
    }


# --------------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------------
def main():
    d = load_raw()
    repr_clean = clean_representatividad(d["repr"])
    master = build_master(d)
    puntos, bridge = build_puntos_geo(d)

    report = validate(master, repr_clean, d["estado"].assign(
        Codigo_Piso=d["estado"]["Codigo_Piso"].str.strip()), puntos)

    master.to_csv(f"{OUT}pisos_master_clean.csv", index=False)
    puntos.to_csv(f"{OUT}puntos_geo_clean.csv", index=False)
    bridge.to_csv(f"{OUT}bridge_extra_piso.csv", index=False)

    print("=== RESUMEN DE VALIDACIÓN (Fase 1 ETL) ===")
    for k, v in report.items():
        print(f"{k}: {v}")
    print(f"shape master: {master.shape} | shape puntos_geo: {puntos.shape} | shape bridge: {bridge.shape}")
    print(f"nulos clave Codigo_Piso en master: {master['Codigo_Piso'].isna().sum()}")


if __name__ == "__main__":
    main()