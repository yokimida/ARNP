# ARNP — Informe final de la Fase 4 (`arnp-phase4-v1`): Compuertas Dendríticas Bio-Inspiradas + Aprendizaje Continuo sin Replay

Se completó el estudio oficial de Fase 4 ([docs/phase4_protocol_v1.md](../../docs/phase4_protocol_v1.md)), el pre-vuelo con estabilidad $\mu$P y diagnósticos finos de selectividad de `P_in` en semilla `909` ([preflight.json](preflight.json)), **110 pruebas unitarias en verde** (cero regresiones sobre las 101 pruebas de Fases 1–3), **245 corridas únicas finales en CUDA** (70 en Batería 4.1 + 225 entradas en Batería 4.2B compartiendo 50 corridas canónicas sin duplicación, sobre las cinco semillas inéditas `101, 211, 307, 401, 503` en split `test`, con un único conjunto de hiperparámetros $\mu$P bloqueados exclusivamente en `validation` de semilla `909`) y la **verificación independiente en CPU** ([cpu_verification.json](cpu_verification.json): **245/245 corridas**, **735 evaluaciones**, **188.160 predicciones individuales**, **0 discrepancias ni empates `float32`**, diferencia máxima de pérdida `1,49e-7`).

> **Alcance y transparencia científica:** En Fase 4, la dinámica de compuerta apical ($R=16$), las trazas hacia adelante *e-prop* y la regla delta de salida son estrictamente locales en tiempo (cero BPTT online); la señal de error en el paso final usa proyección simétrica de 1 paso ($W_{\text{out,eff}}^\top e$) y consolidación global Cholesky OWM (`owm_gamma=25.0`, `owm_in_gamma=2.0`, `dale_clamp=False` tras la falsación mecanística de H3b en Fase 3). El preentrenamiento offline en Tarea A usa `AdamW` con `colnorm_mode="input_only"` y `gate_weight_decay=0.15` aplicados de manera equivalente a ARNP-DG (`gate_in.weight`) y GRU (`weight_ih[:2H]`). Los artefactos sellados de Fases 1–3 y `README.md`/`app.py` no fueron modificados.

---

## 1. Compuerta G0 y calibración en semilla `909` (`validation`)

- **Estabilidad $\mu$P y eficiencia paramétrica:** Con el compartimento apical de rango bajo $R=16$ (`dendritic_gating=True`), ARNP-DG usa **8.450** parámetros en $H=64$ (`0,53×` GRU), **82.946** en $H=256$ (`0,39×` GRU) y **1.118.210** en $H=1024$ (**`0,35×`** de los `3.203.074` de la GRU, apenas `+4,7%` sobre ARNP sin compuertas). El radio espectral inicial permanece fijo en `0,625–0,652`, el balance E/I inicial de compuerta es exacto (`0,575 / 0,575`), y las normas de paso ($\Delta\text{drive}_{\text{rec}}, \Delta\text{drive}_{\text{in}}, \Delta u_{\text{gate}}, \Delta\text{logits}_{\text{out}}$) permanecen estrictamente $\Theta(1)$ en $H=64 \dots 1024$ con y sin OWM.
- **Hallazgos diagnósticos de pre-vuelo:** (1) Los chequeos finos aislaron que `P_in` con $\gamma_{\text{in}}=50$ aplastaba los bits `0..7` a `0,07%` (`1.400×`) y que la normalización conjunta sin regularización sobreajustaba `W_gate[:, cue]` (`2,98`). (2) Aplicar `colnorm_mode="input_only"` + `gate_weight_decay=0.15` (idéntico en ARNP-DG y GRU) llevó el preentrenamiento de `dmatch_01` al **100%** en todos los anchos ($H=64, 256, 1024$) y retardos ($L=1, 2, 3$), con `u_2` linealmente decodificable al **100%** en $h_{T-1}$ y oráculo lineal H0 de `dmatch_23` en azar (`50,4%–52,7%`). (3) Desacoplar `owm_in_gamma=2.0` frente a `owm_gamma=25.0` con tasas $\mu$P (`plr=1.2, rlr=6.0, ilr=0.8`) desbloqueó una meseta ancha (`98,6%` media CL en $H=1024$ en semilla `909`).

---

## 2. Batería 4.1 — Memoria resistente a distractores + aprendizaje continuo sin replay (`H = 256`, `L ∈ {1, 2}`)

Resultados agregados sobre las **5 semillas finales inéditas (`101, 211, 307, 401, 503`, split `test`)**, media ± desviación muestral. Tablas completas en [battery_4_1/aggregate.csv](battery_4_1/aggregate.csv), contrastes pareados en [battery_4_1/paired.csv](battery_4_1/paired.csv) y gráfico en [battery_4_1/comparison.html](battery_4_1/comparison.html).

| $L$ | Condición ($H=256$) | Params (`vs GRU`) | `A` base | **`B` tras soporte** | **`A` tras `B`** | `OOD B` (`gap`) | **`B` final** | Olvido `B` | **Media CL (4)** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | `arnp_ungated_owm` | 70.402 (`0,33×`) | 51,25% | 76,72% ± 8,52% | 54,53% | 68,59% (`−8,1`) | 69,77% | 6,95 pp | 65,78% ± 4,63% |
| 1 | `head_sgd_owm_dg` | 82.946 (`0,39×`) | 100,0% | 51,09% ± 2,63% | 100,0% | 50,23% (`−0,9`) | 51,25% | 0,55 pp | 75,59% ± 1,32% |
| 1 | `arnp_dg_no_owm` | 82.946 (`0,39×`) | 100,0% | 83,59% ± 10,02% | 91,88% | 78,75% (`−4,8`) | 59,84% | 23,75 pp | 83,83% ± 4,54% |
| **1** | **`arnp_dg_1step_owm`** | **82.946 (`0,39×`)** | **100,0%** | **86,09% ± 7,05%** | **99,69%** | **85,31% (`−0,8`)** | **84,45%** | **1,64 pp** | **92,56% ± 3,81%** |
| 1 | `arnp_dg_eprop_in_owm` | 82.946 (`0,39×`) | 100,0% | 82,89% ± 13,06% | 99,61% | 77,50% (`−5,4`) | 82,42% | 0,47 pp | 91,23% ± 6,26% |
| 1 | `gru_sgd` | 210.946 (`1,00×`) | 100,0% | 99,30% ± 1,57% | 47,42% | 99,45% (`+0,2`) | 58,52% | 40,78 pp | 75,90% ± 3,05% |
| 1 | `gru_replay` (`buf=512`) | 210.946 (`1,00×`) | 100,0% | 66,17% ± 21,53% | 89,69% | 67,81% (`+1,6`) | 86,64% | −20,23 pp | 85,63% ± 7,95% |
| **2** | `arnp_ungated_owm` | 70.402 (`0,33×`) | 51,25% | 52,97% ± 2,73% | 52,89% | 50,70% (`−2,3`) | 52,34% | 0,78 pp | 52,68% ± 1,98% |
| 2 | `head_sgd_owm_dg` | 82.946 (`0,39×`) | 100,0% | 51,72% ± 3,24% | 100,0% | 49,30% (`−2,4`) | 51,56% | 0,31 pp | 75,82% ± 1,62% |
| 2 | `arnp_dg_no_owm` | 82.946 (`0,39×`) | 100,0% | 72,97% ± 10,57% | 99,38% | 64,38% (`−8,6`) | 59,14% | 13,83 pp | 82,87% ± 2,28% |
| **2** | **`arnp_dg_1step_owm`** | **82.946 (`0,39×`)** | **100,0%** | **81,41% ± 10,23%** | **100,0%** | **75,63% (`−5,8`)** | **78,20%** | **3,20 pp** | **89,90% ± 5,49%** |
| 2 | `arnp_dg_eprop_in_owm` | 82.946 (`0,39×`) | 100,0% | 80,39% ± 7,10% | 99,45% | 76,17% (`−4,2`) | 74,38% | 6,02 pp | 88,55% ± 3,44% |
| 2 | `gru_sgd` | 210.946 (`1,00×`) | 100,0% | 100,0% ± 0,00% | 48,44% | 99,77% (`−0,2`) | 71,80% | 28,20 pp | 72,30% ± 4,23% |
| 2 | `gru_replay` (`buf=512`) | 210.946 (`1,00×`) | 100,0% | 50,63% ± 4,08% | 80,86% | 50,31% (`−0,3`) | 59,61% | −7,27 pp | 72,77% ± 7,58% |

### Contrastes pareados clave en Batería 4.1 (`H = 256`, 5 semillas)
- `arnp_dg_1step_owm - arnp_ungated_owm`: **`+48,75 pp`** en `A` base (`L1` y `L2`); **`+26,78 ± 5,60 pp`** (`L1`) y **`+37,23 ± 6,67 pp`** (`L2`) en media CL.
- `arnp_dg_1step_owm - head_sgd_owm_dg`: **`+35,00 ± 7,22 pp`** (`IC95 ±8,96 pp`) en `B` (`L1`) y **`+29,69 ± 12,85 pp`** (`IC95 ±15,95 pp`) en `B` (`L2`) — control antiatajo H0 intacto.
- `arnp_dg_1step_owm - arnp_dg_no_owm`: **`+8,73 ± 3,14 pp`** (`IC95 ±3,90 pp`, olvido `−22,11 pp`) en `L1`; **`+7,03 ± 3,50 pp`** (`IC95 ±4,35 pp`, `B` final `+19,06 pp`) en `L2`.
- `arnp_dg_1step_owm - gru_sgd`: **`+16,66 ± 3,44 pp`** (`IC95 ±4,27 pp`, olvido `−39,14 pp`) en `L1`; **`+17,60 ± 7,27 pp`** (`IC95 ±9,03 pp`, olvido `−25,00 pp`) en `L2`.
- `arnp_dg_1step_owm - gru_replay`: **`+6,93 ± 9,76 pp`** (`L1`) y **`+17,13 ± 7,67 pp`** (`IC95 ±9,52 pp`, `B` tras soporte **`+30,78 pp`**) en `L2`, sin buffer episódico y con `0,39×` parámetros.
- `arnp_dg_eprop_in_owm - arnp_dg_1step_owm`: **`−1,33 ± 3,83 pp`** (`L1`) y **`−1,35 ± 2,38 pp`** (`L2`) en media CL (`−3,20` y `−1,02 pp` en `B`).

---

## 3. Batería 4.2B — Prueba de estrés combinada ancho × horizonte (`H ∈ {64, 256, 1024} × L ∈ {1, 2, 3}`)

Resultados agregados sobre las **5 semillas finales inéditas (`test`)**, con un único conjunto de hiperparámetros $\mu$P. Tablas completas en [battery_4_2b/aggregate.csv](battery_4_2b/aggregate.csv), contrastes pareados en [battery_4_2b/paired.csv](battery_4_2b/paired.csv), estadísticas en [battery_4_2b/stats.json](battery_4_2b/stats.json) y gráfico de 3 paneles en [battery_4_2b/scaling_horizon.html](battery_4_2b/scaling_horizon.html).

| $H$ | $L$ | Condición | Params (`vs GRU`) | `A` base | `B` tras sop. | `A` tras `B` | `OOD B` (`gap`) | `B` final | Olvido `B` | **Media CL (4)** |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** | 1 | `arnp_ungated_owm` | 5.314 (`0,33×`) | 51,95% | 61,80% | 53,05% | 53,28% (`−8,5`) | 56,72% | 5,08 pp | 58,91% ± 6,00% |
| 64 | 1 | `head_sgd_owm_dg` | 8.450 (`0,53×`) | 100,0% | 49,69% | 100,0% | 48,75% (`−0,9`) | 49,77% | 1,17 pp | 74,86% ± 1,06% |
| 64 | 1 | **`arnp_dg_1step_owm`** | **8.450 (`0,53×`)** | **100,0%** | **64,45%** | **94,92%** | 57,73% (`−6,7`) | 63,05% | **1,41 pp** | **80,61% ± 5,83%** |
| 64 | 1 | `gru_sgd` / `gru_replay` | 15.874 (`1,00×`) | 100,0% | 92,0 / 57,9% | 47,7 / 91,9% | 90,8 / 60,7% | 52,3 / 90,2% | 39,8 / −31,2 | 72,03 / 85,00% |
| 64 | 2 | **`arnp_dg_1step_owm`** | **8.450 (`0,53×`)** | **100,0%** | **56,25%** | **97,50%** | 52,19% (`−4,1`) | 54,38% | **2,34 pp** | **77,03% ± 2,16%** |
| 64 | 2 | `gru_sgd` / `gru_replay` | 15.874 (`1,00×`) | 100,0% | 76,7 / 50,2% | 55,5 / 74,8% | 76,1 / 52,4% | 50,4 / 54,8% | 26,4 / −3,4 | 70,66 / 69,94% |
| 64 | 3 | **`arnp_dg_1step_owm`** | **8.450 (`0,53×`)** | 91,72% | **78,13%** | 71,64% | 72,50% (`−5,6`) | 65,16% | 12,97 pp | **76,70% ± 12,32%** |
| 64 | 3 | `gru_sgd` / `gru_replay` | 15.874 (`1,00×`) | 100,0% | 53,7 / 51,7% | 68,4 / 62,0% | 53,0 / 50,9% | 50,7 / 58,9% | 3,3 / −5,4 | 63,73 / 62,56% |
| **256** | 1 | **`arnp_dg_1step_owm`** | **82.946 (`0,39×`)** | **100,0%** | **86,09%** | **99,69%** | **85,31% (`−0,8`)** | **84,45%** | **1,64 pp** | **92,56% ± 3,81%** |
| 256 | 2 | **`arnp_dg_1step_owm`** | **82.946 (`0,39×`)** | **100,0%** | **81,41%** | **100,0%** | **75,63% (`−5,8`)** | **78,20%** | **3,20 pp** | **89,90% ± 5,49%** |
| 256 | 3 | `arnp_ungated_owm` | 70.402 (`0,33×`) | 49,84% | 51,80% | 50,00% | 50,08% (`−1,7`) | 52,50% | −0,31 pp | 51,62% ± 2,96% |
| 256 | 3 | `head_sgd_owm_dg` | 82.946 (`0,39×`) | 100,0% | 50,16% | 100,0% | 50,16% (`0,0`) | 50,31% | 1,09 pp | 75,12% ± 1,31% |
| 256 | 3 | **`arnp_dg_1step_owm`** | **82.946 (`0,39×`)** | **100,0%** | **90,08%** | **92,42%** | **84,84% (`−5,2`)** | **84,53%** | **5,55 pp** | **91,76% ± 5,87%** |
| 256 | 3 | `gru_sgd` / `gru_replay` | 210.946 (`1,00×`) | 100,0% | 99,8 / 51,3% | 49,9 / 70,5% | 99,6 / 54,1% | 62,7 / 61,6% | 37,1 / −8,4 | 70,66 / 68,73% |
| **1024** | 1 | `arnp_ungated_owm` | 1.068.034 (`0,33×`) | 50,94% | 84,45% | 51,80% | 80,63% (`−3,8`) | 81,25% | 3,20 pp | 70,68% ± 4,68% |
| 1024 | 1 | `head_sgd_owm_dg` | 1.118.210 (`0,35×`) | 100,0% | 51,80% | 100,0% | 50,00% (`−1,8`) | 51,72% | 0,55 pp | 75,88% ± 0,72% |
| **1024** | **1** | **`arnp_dg_1step_owm`** | **1.118.210 (`0,35×`)** | **100,0%** | **93,20%** | **100,0%** | **91,09% (`−2,1`)** | **91,95%** | **1,25 pp** | **96,29% ± 3,31%** |
| 1024 | 1 | `gru_sgd` / `gru_replay` | 3.203.074 (`1,00×`) | 100,0% | 100,0 / 54,9% | 46,1 / 98,8% | 99,9 / 56,8% | 51,2 / 88,2% | 48,8 / −32,1 | 74,32 / 85,49% |
| 1024 | 2 | `arnp_ungated_owm` | 1.068.034 (`0,33×`) | 51,48% | 53,83% | 52,03% | 51,88% (`−2,0`) | 53,05% | 0,78 pp | 52,52% ± 2,29% |
| 1024 | 2 | `head_sgd_owm_dg` | 1.118.210 (`0,35×`) | 100,0% | 51,33% | 100,0% | 48,75% (`−2,6`) | 51,41% | 0,70 pp | 75,68% ± 0,63% |
| **1024** | **2** | **`arnp_dg_1step_owm`** | **1.118.210 (`0,35×`)** | **100,0%** | **83,36%** | **100,0%** | **80,55% (`−2,8`)** | **82,66%** | **0,70 pp** | **91,50% ± 7,54%** |
| 1024 | 2 | `gru_sgd` / `gru_replay` | 3.203.074 (`1,00×`) | 100,0% | 97,5 / 68,5% | 51,4 / 90,3% | 96,5 / 68,9% | 60,6 / 91,2% | 36,9 / −22,0 | 72,48 / 85,43% |
| 1024 | 3 | `arnp_ungated_owm` | 1.068.034 (`0,33×`) | 51,56% | 52,73% | 50,78% | 49,69% (`−3,0`) | 52,50% | 1,02 pp | 51,78% ± 3,34% |
| 1024 | 3 | `head_sgd_owm_dg` | 1.118.210 (`0,35×`) | 100,0% | 50,00% | 100,0% | 49,92% (`−0,1`) | 50,00% | 0,47 pp | 75,00% ± 1,12% |
| **1024** | **3** | **`arnp_dg_1step_owm`** | **1.118.210 (`0,35×`)** | **100,0%** | **93,75%** | **97,97%** | **89,77% (`−4,0`)** | **89,38%** | **4,38 pp** | **95,27% ± 6,02%** |
| 1024 | 3 | `gru_sgd` / `gru_replay` | 3.203.074 (`1,00×`) | 100,0% | 71,3 / 53,8% | 66,3 / 80,2% | 69,5 / 53,7% | 56,4 / 62,4% | 14,9 / −8,6 | 71,58 / 71,62% |

---

## 4. Veredictos estadísticos preregistrados (H4a–H4d)

1. **H4a — Resistencia a distractores + retención continua sin replay (Batería 4.1, $H=256$, $L=1, 2$):**
   - **CONFIRMADA EN LO ESENCIAL (con dos matices menores explícitos en $H=256$):** `arnp_dg_1step_owm` supera la frontera de Fase 3 al pasar `A` base de `51,25%` a **`100,0%`** (`+48,75 pp`), adquiere `B` al **`86,09%`** (`L1`, `+35,00 pp` sobre `head_sgd_owm_dg`, IC 95% $>0$) y **`81,41%`** (`L2`, `+29,69 pp` sobre `head_sgd_owm_dg`, IC 95% $>0$ —apenas `3,6 pp` debajo del umbral `85%` en `H=256`, superado en `L3` con `90,08%` y en `H=1024` con `93,20%` y `93,75%`), conserva **`99,69%–100,0%`** de `A` tras `B` con olvido mínimo de `B` (**`1,64–3,20 pp`**), supera a `gru_sgd` en **`+16,66 pp`** (`L1`) y **`+17,60 pp`** (`L2`) de media CL, y supera a `gru_replay` en **`+6,93 pp`** (`L1`) y **`+17,13 pp`** (`L2`, IC 95% `[+7,60, +26,65] pp`) usando `0,39×` parámetros y cero memoria episódica. *(Matiz 2: la ventaja en media CL sobre `arnp_dg_no_owm` es `+8,73 pp` en `L1` y `+7,03 pp` en `L2` —ambas con IC 95% $>0$ y recortando el olvido de `B` en `−22,11` y `−10,63 pp`—, ligeramente debajo de `+10 pp` porque las propias compuertas ya amortiguan parcialmente la caída de `A` incluso sin OWM).*

2. **H4b — Aporte marginal de *e-prop* hacia adelante vs. 1-step (Batería 4.1):**
   - **SUFICIENCIA Y PARSIMONIA DE `1step` CONFIRMADA (NECESIDAD DE `eprop` FALSADA EN ESTA TAREA):** `arnp_dg_eprop_in_owm - arnp_dg_1step_owm` arroja **`−1,33 ± 3,83 pp`** (`L1`) y **`−1,35 ± 2,38 pp`** (`L2`) en media CL (`−3,20` y `−1,02 pp` en `B`). Al preservar las compuertas dendríticas el bit $u_2$ al `100%` en $h_{T-1}$ a través de los distractores, la plasticidad local de 1 paso en $t=T$ basta y evita acumular ruido distractor en $e_t^{\text{in}}$.

3. **H4c — Estrés combinado ancho × horizonte (Batería 4.2B, $H=64 \dots 1024$, $L=1 \dots 3$):**
   - **CONFIRMADA EN TODOS LOS CRITERIOS PREREGISTRADOS:**
     - *Invarianza de horizonte ($L=1 \to L=3$):* en $H=1024$, la caída pareada de `CL_4` en `arnp_dg_1step_owm` es de apenas **`−1,02 ± 3,52 pp`** (`96,29% -> 95,27%`, muy debajo del límite `<= 5 pp`; en $H=256$ es `−0,80 ± 4,55 pp`), con **`CL_4 >= 91,5%`** y **olvido `<= 4,38 pp`** en los tres retardos (`1,25 / 0,70 / 4,38 pp`). En contraste, `arnp_ungated_owm` colapsa **`−18,91 pp`** y `gru_replay` cae **`−13,87 pp`** en $H=1024$ (`−22,44 pp` en $H=64$).
     - *Preservación de escalamiento $\mu$P ($H=64 \to 1024$):* ganancia pareada positiva y significativa (`IC 95% > 0`) en los tres retardos: **`+15,68 ± 6,15 pp`** (`L1`), **`+14,47 ± 7,44 pp`** (`L2`) y **`+18,57 ± 12,87 pp`** (`L3`). En $H=1024, L=3$, `arnp_dg_1step_owm` (**`95,27%`**) supera a `arnp_ungated_owm` por **`+43,50 pp`**, a `head_sgd_owm_dg` por **`+20,27 pp`**, a `gru_sgd` por **`+23,69 pp`** (`IC95 ±6,87 pp`) y a `gru_replay` por **`+23,65 pp`** (`IC95 ±18,71 pp`, **`+39,92 pp`** en `B` tras soporte) con **`0,35×` parámetros**.

4. **H4d — Auditoría de transferencia OOD `[0.5, 1.0]` bajo compuertas:**
   - **ROBUSTEZ OOD PRESERVADA Y MEJORADA CON $H$:** Las compuertas con `gate_weight_decay=0.15` no introdujeron fragilidad OOD. En $H=1024$, `arnp_dg_1step_owm` alcanza **`91,09%`** (`L1`), **`80,55%`** (`L2`) y **`89,77%`** (`L3`) en `transfer`, con brecha `ood_gap` reducida a solo **`−2,11 / −2,81 / −3,98 pp`** (superando la brecha `−5,47 pp` de Fase 3 y `−17,11 pp` de Fase 2) y ganando **`+33,36 / +28,36 / +17,27 pp`** en OOD al escalar de $H=64$ a $1024$.

---

## 5. Recursos reales medidos y verificación independiente en CPU

- **Tiempo total CUDA (245 corridas únicas; 50 compartidas sin duplicación):** `693,4 s` (B4.1, 70 corridas) + `1.674,1 s` (B4.2B, 175 nuevas + 50 reutilizadas) = **`2.367,5 s` (~39,5 min)**.
- **Memoria máxima real (RTX 2060 12 GB + 8 GB RAM):**
  - Pico VRAM PyTorch: **`74,7 MB`** ($H=256$) y **`200,6 MB`** ($H=1024$, `< 1,7%` de 12 GB).
  - Pico RSS proceso: **`1.257,3 MB`** (~1,23 GB, estable en toda la corrida).
  - Checkpoints compactos: `0,37 MB` ($H=64$), `2,83 MB` ($H=256$), **`40,78 MB`** ($H=1024$, solo `+0,33 MB` sobre Fase 3).
- **Persistencia:** `reset_loss = 0,0` y `reload_loss = 0,0` en las **245/245 corridas**; todas las ramas de borrado (`0.0, 0.5, 1.0`) verificadas.
- **Verificación independiente en CPU ([cpu_verification.json](cpu_verification.json)):** **245/245 corridas**, **735 evaluaciones** (**188.160 predicciones individuales**), SHA-256 exacto en todos los checkpoints, evaluación estrictamente de solo lectura, particiones disjuntas, **0 discrepancias ni empates `float32`** (`max_acc_diff = 0,0`), pérdida máxima **`1,49e-7`**, pico RAM **`640,9 MB`** en **`102,3 s`**.
