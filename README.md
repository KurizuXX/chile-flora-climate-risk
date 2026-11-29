# Chile Bioclimate & Vegetation Vulnerability Analysis

**Dashboard interactivo:** [https://chile-flora-vulnerability.streamlit.app/](https://chile-flora-vulnerability.streamlit.app/) &nbsp;·&nbsp; [![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://chile-flora-vulnerability.streamlit.app/)

Análisis de la vulnerabilidad de los **125 pisos de vegetación de Chile** (sistema Luebert & Pliscoff) combinando estado de conservación UICN, proyecciones de nicho climático a 2050 (RCP2.6 / RCP8.5), cobertura de áreas protegidas y ~1.300 registros georreferenciados de vegetación intrazonal/extrazonal.

**Preguntas que responde el proyecto**

1. ¿Qué pisos combinan alta pérdida climática proyectada con protección casi nula ("doble amenaza")?
2. ¿Qué variables distinguen a los pisos amenazados (VU/EN/CR) de los de preocupación menor (LC), y se puede anticipar el riesgo *antes* de que la pérdida de hábitat ocurra?
3. ¿Qué perfiles de vulnerabilidad existen entre los pisos?
4. ¿Se puede predecir si un registro es extrazonal o intrazonal a partir de su ubicación, y qué tan honesta es esa estimación al validar espacialmente?

---

## Estructura.

```
├── app.py                      # Dashboard Streamlit
├── data/processed/             # pisos_master_clean.csv (N=125) · puntos_geo_clean.csv
├── reports/figures/            # figuras de este README
├── etl_pipeline.py             # Fase 1: limpieza y unión de las 6 fuentes
├── eda_analysis.py             # Fase 2: análisis exploratorio
├── models_pipeline.py          # Fase 3: modelos supervisados y clustering
└── requirements.txt
```

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Datos y limpieza (resumen)

| Fuente | Filas | Tratamiento clave |
|---|---|---|
| `estado_conservacion`, `cambio_climatico`, `representatividad`, `pisos_bioclimas` | 125 pisos | Clave unificada `Codigo_Piso` (P1–P125). `representatividad`: se eliminan 4 filas resumen y las superficies se dividen por 100 (venían en ha con header km²). `pisos_bioclimas` (184 filas, relación 1:N) se pasa a lista + dummies para conservar N=125. |
| `extra_intrazonal` | 1.433 | `'s.d.'`→NaN; `Altitud` con rangos→promedio; `Codigo_Piso` multivaluado (`'P1, P7'`). |
| `otras_unidades_vegetacion` | 63 | Punto decimal sobrante en `latdec` eliminado. |

Salida: `pisos_master_clean.csv` (125 × 63 + clústeres) y `puntos_geo_clean.csv` (1.496 registros; 1.304 con coordenadas válidas).

> **Nota de calidad:** un registro tiene `lat == lon == -36.95` (copia de latitud en longitud) y queda fuera de Chile; el dashboard y el análisis espacial lo descartan con una caja geográfica.

---

## 1. Doble amenaza: alta pérdida climática + protección casi nula

![Cuadrantes de doble amenaza](reports/figures/01_doble_amenaza_cuadrantes.png)

Cada punto es un piso. Eje X: % de la superficie remanente en áreas protegidas (PO+ICP, fórmula 1). Eje Y: reducción de nicho climático a 2050 bajo RCP8.5. Las líneas marcan **protección < 1 %** y **reducción ≥ 82,3 %** (percentil 75). El cuadrante superior izquierdo contiene **10 pisos**:

| Estado UICN | Pisos |
|---|---|
| **CR** (5) | P45, P49, P53, P55, P56 — bosques caducifolios/esclerófilos mediterráneos y templado-costeros (*Nothofagus*, *Persea lingue*, *Quillaja*) |
| **EN** (1) / **VU** (1) | P35 (bosque espinoso de *Acacia caven*) / P44 (esclerofilo andino) |
| **LC** (3) — *amenaza latente* | P16 (matorral desértico tropical interior), P102 y P103 (matorrales bajos tropicales andinos): reducción 97–99 % con protección ≈ 0 % |

**Lectura ecológica.** Siete de los diez ya están catalogados en riesgo: el cambio climático **agrava** una amenaza existente en la zona mediterránea y templada costera, donde el suelo ya fue transformado. Los tres LC son el hallazgo preventivo: hoy no figuran como amenazados porque su pérdida *histórica* es baja, pero el modelo climático proyecta que casi todo su nicho desaparece sin red de protección. Además, los pisos en riesgo tienen una protección mediana de **0,7 %** frente a **10,3 %** en los LC.

*Terminología:* "reducción" es pérdida de área climáticamente idónea (modelo de nicho), no pérdida de hábitat por uso de suelo; son conceptos distintos y complementarios.

## 2. Dónde se concentra la pérdida: bioclima

![Pérdida proyectada por macro-bioclima](reports/figures/02_boxplot_bioclima.png)

Las medianas son ≈ 0 % en los cuatro macro-bioclimas: **la mayoría de los pisos no ha perdido superficie relevante**. El riesgo está en una cola de valores extremos, concentrada en **Mediterráneo** (media ≈ 17 %, varios pisos en 100 %) y **Templado** (media ≈ 7 %). Boreal y Tropical prácticamente no registran pérdida proyectada por uso de suelo. Es decir, la crisis de conservación es un fenómeno de **Chile central y centro-sur**, donde coinciden población, agricultura, plantaciones forestales y menor superficie protegida. Por la fuerte asimetría, la media engaña: se reporta junto con la mediana.

## 3. Modelos supervisados: ¿se puede predecir el riesgo UICN?

Tarea binaria **LC (n=106) vs. Riesgo (VU+EN+CR, n=19)**, desbalance 15 %. Se usó validación cruzada estratificada (no un único train/test, que con 19 positivos sería inestable) y se priorizaron ROC-AUC, PR-AUC y *recall* de la clase de riesgo por encima de la exactitud. Se compararon regresión logística L2 y Random Forest de profundidad 3 (modelos simples; con N=125 el deep learning tabular sobreajustaría).

Se definieron dos escenarios con propósito distinto:

- **S1 – diagnóstico:** incluye `Pérdida_Histórica_(%)` y `Pérdida_proyectada_50_años_(%)`.
- **S2 – preventivo:** las excluye y usa solo protección, bioclima, formación y clima futuro.

| Escenario | Modelo | ROC-AUC | PR-AUC | Recall | Precisión | F1 |
|---|---|---|---|---|---|---|
| S1 | LogReg L2 | 0,9997 | 0,998 | 1,00 | 0,92 | 0,958 |
| S1 | RandomForest d3 | 0,998 | 0,986 | 0,95 | 0,95 | 0,947 |
| S2 | LogReg L2 | 0,975 | 0,902 | 0,93 | 0,74 | 0,823 |
| S2 | RandomForest d3 | 0,947 | 0,921 | 0,88 | 0,91 | 0,893 |

*(media de los folds; las matrices de abajo suman las predicciones fuera de muestra de los 125 pisos, por eso difieren ligeramente.)*

![Matrices de confusión S1/S2](reports/figures/lineA_confusion.png)

**Cómo leerlo.** S1 es casi perfecto **porque es casi circular**: las clasificaciones UICN A2b/A3 se construyen precisamente a partir de esas pérdidas, de modo que el modelo reproduce la regla de la evaluación. Sirve como control de consistencia, no como evidencia predictiva. **S2 es el resultado científicamente relevante:** sin ver la pérdida de hábitat, el modelo aún recupera 17 de 19 pisos en riesgo (ROC-AUC 0,95–0,98). La regresión logística maximiza el *recall* a costa de más falsos positivos (precisión 0,74); el Random Forest equilibra mejor (F1 0,89). Para priorización de conservación, un falso positivo (revisar un piso sano) es más barato que un falso negativo, por lo que ambos son defendibles según el costo que se asuma.

### Importancia de variables

![Importancia por permutación](reports/figures/lineA_permutation.png)

> Se usó **importancia por permutación** (caída de ROC-AUC al barajar una variable), no SHAP. Es modelo-agnóstica y robusta con N pequeño; SHAP es una extensión natural si se busca explicación por piso.

- **S1:** domina `Pérdida_Histórica_(%)` (≈ 0,043), seguida de `Pérdida_proyectada_50_años_(%)` (≈ 0,027). Confirma la circularidad descrita.
- **S2:** las tres variables principales son `PO+ICP_formula_1`, `PO_formula_1` (protección) y `2050_85_Expansión_(%)` (≈ 0,020–0,022 cada una), luego `Formación` y `2050_85_Reducción_(%)`. Ecológicamente: **los pisos amenazados son los que están poco protegidos y tienen poco margen climático para expandirse**. Las dos variables de protección están muy correlacionadas (PO+ICP incluye a PO), por lo que su importancia individual está repartida y deben leerse como una sola señal.
- Las caídas absolutas son pequeñas (~0,02 de AUC): ninguna variable por sí sola explica el riesgo, y con 19 positivos los rankings intermedios son inestables.

## 4. Perfiles de vulnerabilidad (clustering no supervisado)

![Selección de k y PCA](reports/figures/lineB_clusters.png)

K-Means con k=4 maximiza la silhouette (0,429; Ward 0,404) y coincide con el "codo" de la inercia; el PCA (80 % de la varianza) muestra el clúster 3 claramente separado y los demás parcialmente solapados. Una silhouette ≈ 0,43 indica **estructura moderada**, no grupos nítidos.

| Clúster | n | Pérd. histórica | Reducción RCP8.5 | Expansión RCP8.5 | Protección PO+ICP | UICN |
|---|---|---|---|---|---|---|
| 0 · *Protegidos* | 26 | 1,9 % | 64 % | 52 % | **61,5 %** | 26 LC |
| 1 · *Refugios en expansión* | 31 | 4,6 % | **34 %** | **112 %** | 8,8 % | 31 LC |
| 2 · *Amenaza latente* | 46 | 2,8 % | **77 %** | 73 % | 10,1 % | 46 LC |
| 3 · *Crisis actual* | 22 | **61,9 %** | 73 % | 85 % | **1,4 %** | 12 CR · 2 EN · 5 VU · 3 LC |

*(medias calculadas sobre `pisos_master_clean.csv` + `pisos_clusters.csv`.)*

**Lectura.** El clúster 3 contiene los 19 pisos en riesgo: el clustering "redescubre" la clasificación UICN, impulsado por la pérdida histórica. Lo informativo está **dentro de los LC**: el clúster 2 (46 pisos, 37 % del total) combina alta reducción climática con baja protección, y es la principal cartera de pisos a vigilar. Los 3 LC del clúster 3 (P40, P41, P73; pérdida histórica 36–44 %) son candidatos a reevaluación UICN. El clúster 0 muestra que la protección alta es compatible con reducción climática alta, o sea que protección y vulnerabilidad climática son ejes independientes.

## 5. Distribución espacial de los registros intrazonales/extrazonales

![Distribución latitudinal y altitudinal](reports/figures/03_distribucion_geoespacial.png)

Los registros se concentran entre ~32° y 43°S (pico > 200 registros en torno a 40°S), con un vacío cerca de 45–47°S y un repunte en el extremo norte. La altitud es fuertemente asimétrica: ~400 registros bajo 250 m (humedales, vegetación costera y riparia) y un segundo máximo cerca de 4.000 m (vegas y bofedales altoandinos). Esto refleja **dónde se ha muestreado**, no solo dónde existe la vegetación (ver Limitaciones).

![Mapa extrazonal vs intrazonal](reports/figures/lineC_map.png)

Los registros extrazonales (rojo) aparecen mezclados con los intrazonales en el centro-sur y se hacen relativamente más frecuentes hacia Patagonia y la costa; el norte es casi exclusivamente intrazonal (azul).

### Clasificación extrazonal vs. intrazonal: validación aleatoria vs. espacial

| Modelo | CV | ROC-AUC | PR-AUC | Bal. acc. |
|---|---|---|---|---|
| Random Forest | aleatoria | 0,893 ± 0,031 | 0,759 ± 0,044 | 0,813 |
| Random Forest | **espacial** | **0,775 ± 0,078** | **0,501 ± 0,146** | 0,653 |
| HistGradBoost | aleatoria | 0,883 ± 0,030 | 0,738 ± 0,042 | 0,801 |
| HistGradBoost | **espacial** | **0,738 ± 0,093** | **0,460 ± 0,123** | 0,659 |

![Matriz de confusión con CV espacial](reports/figures/lineC_confusion.png)

La validación aleatoria **sobrestima** el desempeño: puntos vecinos comparten condiciones y quedan repartidos entre train y test (autocorrelación espacial), de modo que el modelo "memoriza el vecindario". Al validar por bloques espaciales el ROC-AUC cae de 0,89 a 0,78 y el PR-AUC de 0,76 a 0,50. En la matriz espacial, los intrazonales se recuperan bien (692/855 = 81 %), pero solo **138 de 283 extrazonales (49 %)** y con precisión 46 %: el modelo detecta peor justamente la clase minoritaria y de interés. Es el número a citar, no el de la CV aleatoria.

Una tarea multiclase complementaria muestra que las **variables de texto superan a las geográficas** (macro-F1 0,61 vs 0,25) y que añadir geografía al texto *no mejora* (0,55): las coordenadas, por sí solas, aportan poca señal discriminante.

---

## Limitaciones metodológicas y trabajo futuro

**Tamaño muestral y desbalance.** N=125 pisos con solo 19 en riesgo: las métricas tienen alta varianza (p. ej. un solo piso mal clasificado mueve el recall ≈ 5 puntos) y los rankings de importancia intermedios no son estables. Trabajo futuro: repetir la CV con múltiples semillas y reportar intervalos por bootstrap.

**Circularidad del escenario diagnóstico.** S1 incluye insumos de los criterios UICN; sus métricas casi perfectas no son evidencia de capacidad predictiva. Solo S2 debe usarse para argumentar anticipación de riesgo.

**Pisos no son independientes.** Pisos adyacentes o de la misma formación comparten clima y trayectoria histórica; la CV estratificada simple no lo controla. Futuro: validación agrupada por formación.

**Sesgo de muestreo en puntos intrazonales/extrazonales.** Los registros provienen de literatura y colecciones, concentrados en zonas accesibles del centro-sur y en cotas bajas. Los vacíos (p. ej. ~45–47°S, interior andino) no implican ausencia. Esto contamina tanto la clasificación como cualquier mapa de densidad; requiere corrección de sesgo (muestreo ponderado, *spatial thinning* o modelos de solo presencia con *bias layer*).

**Calidad de coordenadas y altitud.** ~13 % de los registros no tiene coordenadas y ~46 % no tiene altitud; hay coordenadas heterogéneas en origen y al menos un error evidente. La altitud faltante no se imputó para no introducir estructura artificial. Futuro: extraer altitud desde un DEM (SRTM/ALOS) a partir de lat/lon.

**Variables climáticas y de cambio.** Las proyecciones de nicho provienen de un único conjunto de modelos y horizonte (2050); no incorporan incertidumbre entre GCMs ni dispersión de especies. La "reducción" es de idoneidad climática, no de cobertura real.

**Variables ausentes.** No se incluyen suelo, topografía de alta resolución, régimen de incendios, presión de uso de suelo ni conectividad. Futuro: variables edáficas (SoilGrids), pendiente/exposición, índices de aridez, huella humana y distancia a áreas protegidas.

**Protección como cantidad, no como calidad.** Se mide el % de superficie en PO+ICP, no la efectividad de manejo ni la representatividad ecológica dentro del piso.

**Siguientes pasos:** (i) SHAP para explicaciones por piso; (ii) modelos con efectos espaciales explícitos (CAR/GP) en vez de bloques; (iii) priorización multiobjetivo (p. ej. Marxan/prioritizr) usando las clases de "amenaza latente"; (iv) despliegue del dashboard con datos actualizables.

---

## Dashboard

**Versión en línea:** [https://chile-flora-vulnerability.streamlit.app/](https://chile-flora-vulnerability.streamlit.app/)

Para ejecutarlo localmente, `streamlit run app.py` abre un panel con: filtros por **Bioclima**, **Formación** y **Categoría UICN**; el gráfico interactivo de brecha climática vs. protección (umbrales ajustables, tooltip por piso con formación, bioclima, pérdida histórica, expansión y superficie); y un mapa de los registros georreferenciados coloreados por categoría, origen o subcategoría.

## Referencias de datos

Sistema de pisos de vegetación: Luebert & Pliscoff. Evaluación de estado de conservación: criterios UICN A2b/A3 (categorías LC, VU, EN, CR).
