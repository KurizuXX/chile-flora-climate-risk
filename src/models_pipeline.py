"""
Fase 3 - Modelado predictivo, agrupamiento y análisis espacial/taxonómico.
Pisos de vegetación de Chile (Luebert & Pliscoff).

Uso:  python src/models_pipeline.py [--lines A B C]
Lee:  data/processed/{pisos_master_clean,puntos_geo_clean}.csv
Guarda: reports/figures/*.png, reports/*.csv
"""
from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (ConfusionMatrixDisplay, adjusted_rand_score,
                             average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import (RepeatedStratifiedKFold, StratifiedGroupKFold,
                                     StratifiedKFold, cross_val_predict, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / "data" / "processed"
FIG = BASE / "reports" / "figures"
REP = BASE / "reports"
FIG.mkdir(parents=True, exist_ok=True)
SEED = 42


# ======================================================================
# Utilidades comunes
# ======================================================================
def load_master() -> pd.DataFrame:
    m = pd.read_csv(DATA / "pisos_master_clean.csv")
    assert m.shape[0] == 125 and m["Codigo_Piso"].is_unique, "Master debe tener N=125 únicos"
    return m


def header(txt: str) -> None:
    print(f"\n{'=' * 70}\n{txt}\n{'=' * 70}")


# ======================================================================
# LÍNEA A - Clasificación de riesgo UICN
# ======================================================================
# Leakage: la etiqueta se DERIVA de estas columnas -> siempre fuera.
LEAK_ALWAYS = ["Evaluación_Final", "Criterio_UICN_A2b", "Criterio_UICN_A3"]
# Insumos directos de los criterios A2b (pérdida histórica) y A3 (proyectada).
LEAK_LOSS = ["Pérdida_Histórica_(%)", "Pérdida_proyectada_50_años_(%)"]
CLIM = ["2050_26_Reducción_(%)", "2050_85_Reducción_(%)",
        "2050_26_Expansión_(%)", "2050_85_Expansión_(%)"]
PROT = ["PO+ICP_formula_1", "PO_formula_1"]


def build_X_A(m: pd.DataFrame, scenario: str) -> pd.DataFrame:
    """Transformaciones sin estado (log) -> seguras fuera del CV."""
    X = pd.DataFrame(index=m.index)
    X["log_sup_total"] = np.log1p(m["Superficie_total_(km2)"])
    X["log_sup_modelada"] = np.log1p(m["Superficie_modelada_(km2)"])
    for c in CLIM + PROT + ["n_bioclimas"]:
        X[c] = m[c]
    bio = [c for c in m.columns if c.startswith("bioclima_")]
    X[bio] = m[bio].astype(int)
    X["Formación"] = m["Formación"]
    if scenario == "S1_diagnostico":
        X[LEAK_LOSS] = m[LEAK_LOSS]
    return X


def make_pipe(clf, X: pd.DataFrame) -> Pipeline:
    """Imputación/escalado/one-hot DENTRO del pipeline -> se ajustan solo con el train de cada fold."""
    cat = ["Formación"]
    num = [c for c in X.columns if c not in cat]
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist",
                              min_frequency=5, sparse_output=False), cat),
    ])
    return Pipeline([("pre", pre), ("clf", clf)])


def models_A(X):
    inner = StratifiedKFold(3, shuffle=True, random_state=SEED)
    lr = LogisticRegressionCV(Cs=np.logspace(-2, 1, 8), cv=inner, scoring="average_precision",
                              class_weight="balanced", max_iter=5000)      # L2 por defecto; C anidado
    rf = RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=3,
                                max_features="sqrt", class_weight="balanced_subsample",
                                random_state=SEED, n_jobs=-1)               # sin tuning -> sin sobreajuste al CV
    return {"LogReg_L2": make_pipe(lr, X), "RandomForest_d3": make_pipe(rf, X)}


def eval_repeated_cv(model, X, y, n_splits=5, n_repeats=3):
    """Predicciones OOF por repetición; métricas sobre las 125 OOF (más estables que por fold con ~3 positivos)."""
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=SEED)
    oof = np.zeros((n_repeats, len(y)))
    for i, (tr, te) in enumerate(cv.split(X, y)):
        m = clone(model).fit(X.iloc[tr], y[tr])
        oof[i // n_splits, te] = m.predict_proba(X.iloc[te])[:, 1]
    rows = []
    for p in oof:
        pred = (p >= 0.5).astype(int)
        rows.append(dict(roc_auc=roc_auc_score(y, p), pr_auc=average_precision_score(y, p),
                         bal_acc=balanced_accuracy_score(y, pred), recall=recall_score(y, pred),
                         precision=precision_score(y, pred, zero_division=0), f1=f1_score(y, pred)))
    return pd.DataFrame(rows), oof.mean(0)


def cv_perm_importance(model, X, y, splits, scoring="roc_auc", n_repeats=10):
    """Permutación calculada SOLO sobre el fold de test (no sobre lo visto en entrenamiento)."""
    imp = []
    for tr, te in splits:
        m = clone(model).fit(X.iloc[tr], y[tr])
        r = permutation_importance(m, X.iloc[te], y[te], scoring=scoring,
                                   n_repeats=n_repeats, random_state=SEED)
        imp.append(r.importances_mean)
    return pd.Series(np.mean(imp, 0), index=X.columns).sort_values(ascending=False)


def run_line_a(m: pd.DataFrame) -> None:
    header("LÍNEA A - Clasificación LC vs. En riesgo (VU/EN/CR)")
    y = (m["Evaluación_Final"] != "LC").astype(int).values
    print(f"N={len(y)} | en riesgo={y.sum()} ({y.mean():.1%}) | baseline PR-AUC = prevalencia = {y.mean():.3f}")

    results, cms, imps = [], {}, {}
    for scen in ["S1_diagnostico", "S2_preventivo"]:
        X = build_X_A(m, scen)
        print(f"\n--- {scen}: {X.shape[1]} features ---")
        best_name, best_pr = None, -1
        for name, model in models_A(X).items():
            met, oof_mean = eval_repeated_cv(model, X, y)
            mu, sd = met.mean(), met.std()
            print(f"{name:16s} " + " | ".join(f"{k}={mu[k]:.3f}±{sd[k]:.3f}" for k in met.columns))
            results.append({"scenario": scen, "model": name, **{f"{k}_mean": mu[k] for k in met.columns},
                            **{f"{k}_sd": sd[k] for k in met.columns}})
            cms[(scen, name)] = confusion_matrix(y, (oof_mean >= 0.5).astype(int))
            print(f"  matriz de confusión OOF (filas=real LC/Riesgo, cols=pred):\n{cms[(scen, name)]}")
            if mu["pr_auc"] > best_pr:
                best_name, best_pr = name, mu["pr_auc"]

        # Importancia por permutación del mejor modelo (PR-AUC) en el escenario
        best = models_A(X)[best_name]
        splits = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
        imp = cv_perm_importance(best, X, y, splits)
        imps[scen] = (best_name, imp.head(8))
        print(f"\nTop-8 importancia por permutación (caída ROC-AUC) - {best_name}:\n{imp.head(8).round(3).to_string()}")

        # Dirección del efecto (coeficientes estandarizados de la regresión logística, ajuste completo)
        lr_full = models_A(X)["LogReg_L2"].fit(X, y)
        names = lr_full.named_steps["pre"].get_feature_names_out()
        coef = pd.Series(lr_full.named_steps["clf"].coef_[0], index=names).sort_values()
        print("Coeficientes LR (std.) más negativos / positivos (dirección del riesgo):")
        print(pd.concat([coef.head(3), coef.tail(3)]).round(2).to_string())

    pd.DataFrame(results).to_csv(REP / "metrics_lineA.csv", index=False)

    # Figuras
    fig, axs = plt.subplots(2, 2, figsize=(8, 7))
    for ax, ((scen, name), cm) in zip(axs.ravel(), cms.items()):
        ConfusionMatrixDisplay(cm, display_labels=["LC", "Riesgo"]).plot(ax=ax, colorbar=False)
        ax.set_title(f"{scen}\n{name}", fontsize=9)
    fig.tight_layout(); fig.savefig(FIG / "lineA_confusion.png", dpi=140); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (scen, (name, imp)) in zip(axs, imps.items()):
        imp[::-1].plot.barh(ax=ax); ax.set_title(f"{scen} ({name})", fontsize=9)
        ax.set_xlabel("Caída de ROC-AUC al permutar")
    fig.tight_layout(); fig.savefig(FIG / "lineA_permutation.png", dpi=140); plt.close(fig)


# ======================================================================
# LÍNEA B - Tipología de vulnerabilidad (clustering)
# ======================================================================
def run_line_b(m: pd.DataFrame) -> None:
    header("LÍNEA B - Tipología de vulnerabilidad (K-Means + validación)")
    F = pd.DataFrame({
        "amenaza_climatica": m["2050_85_Reducción_(%)"],      # RCP8.5: reducción de área idónea
        "perdida_historica": m["Pérdida_Histórica_(%)"],
        "desproteccion": 100 - m["PO+ICP_formula_1"],          # invertido: las 3 ejes "crecen" con la amenaza
    })
    Z = StandardScaler().fit_transform(F)

    ks = range(2, 9)
    inertia, sil_km, sil_ward = [], [], []
    for k in ks:
        km = KMeans(k, n_init=20, random_state=SEED).fit(Z)
        inertia.append(km.inertia_); sil_km.append(silhouette_score(Z, km.labels_))
        sil_ward.append(silhouette_score(Z, AgglomerativeClustering(k, linkage="ward").fit_predict(Z)))
    tab = pd.DataFrame({"k": list(ks), "inertia": inertia, "sil_kmeans": sil_km, "sil_ward": sil_ward}).round(3)
    print(tab.to_string(index=False))

    # Regla: k=2 suele separar "amenazados vs resto" (poco útil como tipología) -> se elige entre 3..8
    k = int(tab[tab.k >= 3].sort_values("sil_kmeans", ascending=False).iloc[0]["k"])
    km = KMeans(k, n_init=50, random_state=SEED).fit(Z)

    # Estabilidad: ARI entre partición de referencia y KMeans ajustado en submuestras 80%
    rng, ari = np.random.default_rng(SEED), []
    for _ in range(50):
        idx = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
        lab = KMeans(k, n_init=10, random_state=int(rng.integers(1e6))).fit(Z[idx]).predict(Z)
        ari.append(adjusted_rand_score(km.labels_, lab))
    print(f"\nk elegido = {k} | silhouette={silhouette_score(Z, km.labels_):.3f} | "
          f"estabilidad ARI (50 submuestras 80%) = {np.mean(ari):.3f}±{np.std(ari):.3f}")

    # Reetiquetar clústeres por amenaza compuesta creciente (0 = menos amenazado)
    order = pd.Series(Z.mean(1)).groupby(km.labels_).mean().sort_values().index
    remap = {old: new for new, old in enumerate(order)}
    lab = pd.Series(km.labels_).map(remap).values

    prof = F.assign(cluster=lab, en_riesgo_UICN=(m["Evaluación_Final"] != "LC").astype(int).values,
                    sup_total_km2=m["Superficie_total_(km2)"].values).groupby("cluster").agg(
        n=("cluster", "size"), clim=("amenaza_climatica", "mean"), hist=("perdida_historica", "mean"),
        desprot=("desproteccion", "mean"), pct_riesgo_UICN=("en_riesgo_UICN", "mean"),
        sup_mediana=("sup_total_km2", "median")).round(1)
    prof["pct_riesgo_UICN"] = (prof["pct_riesgo_UICN"] * 100).round(0)
    prof["formaciones_top"] = [", ".join(m.loc[lab == c, "Formación"].value_counts().head(2).index) for c in prof.index]
    print("\nPerfil por clúster (UICN usado solo a posteriori, NO en el clustering):")
    print(prof.to_string())

    out = m[["Codigo_Piso", "Nombre_Piso"]].assign(cluster_vulnerabilidad=lab)
    out.to_csv(DATA / "pisos_clusters.csv", index=False)

    # Figuras
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
    axs[0].plot(list(ks), inertia, "o-"); axs[0].set(title="Codo (inercia)", xlabel="k")
    axs[1].plot(list(ks), sil_km, "o-", label="K-Means"); axs[1].plot(list(ks), sil_ward, "s--", label="Ward")
    axs[1].axvline(k, color="grey", ls=":"); axs[1].set(title="Silhouette", xlabel="k"); axs[1].legend()
    pca = PCA(2).fit(Z); P = pca.transform(Z)
    sc = axs[2].scatter(P[:, 0], P[:, 1], c=lab, cmap="viridis", s=25)
    axs[2].set(title=f"PCA ({pca.explained_variance_ratio_.sum():.0%} var.) - k={k}", xlabel="PC1", ylabel="PC2")
    axs[2].legend(*sc.legend_elements(), title="clúster", fontsize=8)
    fig.tight_layout(); fig.savefig(FIG / "lineB_clusters.png", dpi=140); plt.close(fig)


# ======================================================================
# LÍNEA C - Geoespacial / taxonómico sobre puntos
# ======================================================================
def load_points() -> pd.DataFrame:
    p = pd.read_csv(DATA / "puntos_geo_clean.csv")
    n0 = len(p)
    p = p[p["origen"] == "extra_intrazonal"]            # 'otras_unidades' no tiene Subcategoría ni altitud
    p = p.dropna(subset=["lat", "lon"])
    p = p[p.lat.between(-56, -17) & p.lon.between(-110, -66)]   # elimina coordenadas fuera de Chile
    p = p.drop_duplicates(subset=["Nombre_comunidad", "lat", "lon"])
    p["alt"] = p["Altitud_limpia"].clip(lower=0)         # alturas negativas = ruido de medición costera
    p["alt_missing"] = p["alt"].isna().astype(int)
    p["nombre"] = p["Nombre_comunidad"].fillna("").str.lower()
    print(f"Puntos: {n0} -> {len(p)} tras filtros | alt faltante: {p['alt'].isna().mean():.1%}")
    return p.reset_index(drop=True)


def spatial_groups(p: pd.DataFrame, n_blocks: int = 40) -> np.ndarray:
    """Bloques espaciales (K-Means sobre coordenadas en km): solo usa lat/lon, no la etiqueta."""
    xy = np.c_[p.lat * 111, p.lon * 111 * np.cos(np.radians(p.lat))]
    return KMeans(n_blocks, n_init=10, random_state=SEED).fit_predict(xy)


def models_C():
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample",
                                random_state=SEED, n_jobs=-1)
    hgb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                         l2_regularization=1.0, class_weight="balanced", random_state=SEED)
    imp = lambda: SimpleImputer(strategy="median")
    return {"RandomForest": Pipeline([("imp", imp()), ("clf", rf)]),
            "HistGradBoost": Pipeline([("imp", imp()), ("clf", hgb)])}


def run_line_c(p: pd.DataFrame) -> None:
    header("LÍNEA C - Intrazonal vs Extrazonal desde lat/lon/altitud")
    y = (p["Categoria"] == "Extrazonal").astype(int).values
    groups = spatial_groups(p)
    print(f"Clase positiva Extrazonal: {y.mean():.1%} (baseline PR-AUC) | bloques espaciales: {len(set(groups))}")
    cv_rand = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(p, y))
    cv_spat = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(p, y, groups))
    scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "bal_acc": "balanced_accuracy"}
    X = p[["lat", "lon", "alt"]]

    rows, best = [], (None, -1)
    for name, model in models_C().items():
        for cv_name, cv in [("aleatorio", cv_rand), ("espacial", cv_spat)]:
            r = cross_validate(model, X, y, cv=cv, scoring=scoring)
            s = {k: (r[f"test_{k}"].mean(), r[f"test_{k}"].std()) for k in scoring}
            rows.append({"model": name, "cv": cv_name, **{f"{k}": f"{v[0]:.3f}±{v[1]:.3f}" for k, v in s.items()}})
            if cv_name == "espacial" and s["pr_auc"][0] > best[1]:
                best = (name, s["pr_auc"][0])
    res = pd.DataFrame(rows); print(res.to_string(index=False)); res.to_csv(REP / "metrics_lineC.csv", index=False)

    name = best[0]; model = models_C()[name]
    print(f"\nMejor modelo (CV espacial, PR-AUC): {name}")
    cm = confusion_matrix(y, cross_val_predict(model, X, y, cv=cv_spat))
    print(f"Matriz de confusión OOF espacial (filas real Intra/Extra):\n{cm}")
    print("Importancia por permutación (CV espacial):\n",
          cv_perm_importance(model, X, y, cv_spat).round(3).to_string())

    # Ablación: ¿el indicador 'altitud faltante' (artefacto de colecta) infla el desempeño?
    Xa = p[["lat", "lon", "alt", "alt_missing"]]
    ra = cross_validate(model, Xa, y, cv=cv_spat, scoring=scoring)
    print(f"Ablación +alt_missing (CV espacial): ROC-AUC={ra['test_roc_auc'].mean():.3f} "
          f"PR-AUC={ra['test_pr_auc'].mean():.3f}")

    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    ConfusionMatrixDisplay(cm, display_labels=["Intra", "Extra"]).plot(ax=ax, colorbar=False)
    ax.set_title(f"{name} - CV espacial", fontsize=9); fig.tight_layout()
    fig.savefig(FIG / "lineC_confusion.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(4, 7))
    ax.scatter(p.lon, p.lat, c=y, cmap="coolwarm", s=6, alpha=0.6)
    ax.set(xlabel="lon", ylabel="lat", title="Extrazonal (rojo) vs Intrazonal (azul)")
    fig.tight_layout(); fig.savefig(FIG / "lineC_map.png", dpi=140); plt.close(fig)

    run_text_extension(p)


def run_text_extension(p: pd.DataFrame) -> None:
    """Subcategoría (multiclase) con TF-IDF del nombre vs. geografía vs. ambos, bajo CV espacial."""
    header("LÍNEA C (ext.) - Subcategoría: geo vs TF-IDF vs geo+TF-IDF")
    q = p[p["Subcategoría"].notna()]
    keep = q["Subcategoría"].value_counts().loc[lambda s: s >= 20].index
    q = q[q["Subcategoría"].isin(keep)].reset_index(drop=True)
    y = q["Subcategoría"].values
    cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(q, y, spatial_groups(q, 30)))
    print(f"N={len(q)} | clases={len(keep)} | baseline acc (mayoritaria)={pd.Series(y).value_counts(normalize=True).iloc[0]:.3f}")

    geo = ("geo", Pipeline([("imp", SimpleImputer(strategy="median")),
                            ("kb", KBinsDiscretizer(n_bins=8, encode="onehot", strategy="quantile"))]),
           ["lat", "lon", "alt"])
    txt = ("txt", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, strip_accents="unicode"), "nombre")
    sets = {"geo": [geo], "texto": [txt], "geo+texto": [geo, txt]}
    out = []
    for nm, tr in sets.items():
        pipe = Pipeline([("ct", ColumnTransformer(tr)),
                         ("clf", LogisticRegression(C=2.0, class_weight="balanced", max_iter=3000))])
        r = cross_validate(pipe, q, y, cv=cv, scoring={"macro_f1": "f1_macro", "acc": "accuracy"})
        out.append({"features": nm, "macro_f1": f"{r['test_macro_f1'].mean():.3f}±{r['test_macro_f1'].std():.3f}",
                    "accuracy": f"{r['test_acc'].mean():.3f}±{r['test_acc'].std():.3f}"})
    res = pd.DataFrame(out); print(res.to_string(index=False)); res.to_csv(REP / "metrics_lineC_text.csv", index=False)


# ======================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lines", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    a = ap.parse_args()
    if "A" in a.lines or "B" in a.lines:
        m = load_master()
        if "A" in a.lines: run_line_a(m)
        if "B" in a.lines: run_line_b(m)
    if "C" in a.lines:
        run_line_c(load_points())


if __name__ == "__main__":
    main()