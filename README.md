# Chile Bioclimate & Vegetation Vulnerability Analysis

Análisis de ciencia de datos, ecología computacional y Machine Learning aplicado a la sinopsis bioclimática y vegetacional de Chile (marco de Luebert & Pliscoff). El proyecto integra información de **125 pisos vegetacionales** y **1,496 registros georreferenciados** de comunidades azonales/intrazonales para evaluar el impacto proyectado del cambio climático al año 2050 y detectar brechas críticas de conservación.

## Objetivos del Proyecto

1. **Auditoría e Ingeniería de Datos (ETL):** Normalizar e integrar 6 fuentes tabulares y geoespaciales, corrigiendo inconsistencias de unidades (hectáreas vs. $\text{km}^2$), relaciones muchos-a-muchos en bioclimas y registros puntuales sucios.
2. **Análisis de Brechas de Conservación (EDA):** Cruzar la pérdida histórica de superficie, la contracción proyectada bajo escenarios de cambio climático (**RCP 2.6** y **RCP 8.5**) y la cobertura actual en áreas protegidas (SNASPE, BNP, ICP) para identificar ecosistemas en "doble amenaza".
3. **Modelado Predictivo e Interpretabilidad (ML):** Entrenar modelos supervisados y de agrupamiento (*clustering*) con validación cruzada estratificada e interpretación mediante **SHAP values** para entender qué variables bioclimáticas y territoriales impulsan el riesgo UICN (`LC`, `VU`, `EN`).
4. **Distribución Espacial y Taxonomía (NLP / Geoespacial):** Analizar la distribución altitudinal y latitudinal de comunidades relictas e intrazonales y extraer patrones de vulnerabilidad por género botánico dominante.

## Estructura del Repositorio

```text
├── data/
│   ├── raw/                  # Datasets originales (inmutables)
│   └── processed/            # Tablas maestras y puntuales limpias (salida del ETL)
├── notebooks/                # Análisis exploratorio, visualización y experimentos ML
├── src/                      # Scripts modulares de limpieza, validación y features
├── reports/figures/          # Visualizaciones y mapas exportados
├── requirements.txt          # Dependencias del entorno Python
└── README.md