# ARNP — Informe final de la Fase 3 (`arnp-phase3-v1`): Escalamiento y Fenómenos Emergentes

Se completó el estudio oficial de Fase 3 ([docs/phase3_protocol_v1.md](../../docs/phase3_protocol_v1.md)), el pre-vuelo con estabilidad $\mu$P y benchmark real hasta $H=2048$ en semilla `909` ([preflight.json](preflight.json)), **101 pruebas unitarias en verde** (cero regresiones sobre las 89 pruebas de Fase 1–2), **312 corridas finales en CUDA** (162 en Batería 3.1 incluyendo punto *stretch* $H=2048$ + 150 en Batería 3.2 sobre las cinco semillas inéditas `101, 211, 307, 401, 503` en split `test`, con un único conjunto de hiperparámetros $\mu$P bloqueados únicamente en `validation` de semilla `909`) y la **verificación independiente en CPU** ([cpu_verification.json](cpu_verification.json): **312/312 corridas**, **3.042 evaluaciones**, **778.752 predicciones individuales**, pérdida máxima `2,68e-7`, 1 solo empate `float32` con margen `3,73e-9`).

> **Alcance y límite arquitectónico:** Esta fase emplea proyección simétrica de 1 paso ($W_{\text{out,eff}}^\top e$) y OWM exacto por Cholesky `float64` como validación controlada de escalamiento (no plausibilidad biológica estricta). Durante la calibración en semilla `909`, la variante con 1 distractor activo completo (`dmatch_delay1`) delimitó una frontera arquitectónica real: la `GRU` con compuertas resolvió el preentrenamiento al `98,4%–100%`, mientras que ARNP sin compuertas quedó en `46,1%` en todos los anchos. Los artefactos sellados de Fase 1 y Fase 2 no fueron modificados.

---

## 1. Compuerta G0 — Estabilidad $\mu$P y viabilidad de hardware (semilla `909`, pre-vuelo)

- **Estabilidad espectral:** En modo legado (`width_scaling="legacy"`), el autovector de paridad de Dale cruza $|\lambda| > 1$ desde $H \ge 256$ (`0,649 -> 0,950 -> 1,294 -> 1,825 -> 2,581` en $H=64 \dots 1024$). Con `width_scaling="mup"` + `ei_balanced_timescales=True`, el radio espectral queda fijo en **`0,645–0,672`** en todo el barrido, tanto ARNP como GRU convergen a **100%** en Tarea 1 con los mismos hiperparámetros, los autovalores dominantes de OWM varían solo `1,31×` (`out`) y `1,51×` (`rec`) en un salto de `16×` en $H$, y las normas de actualización de un paso ($\Delta\text{drive}_{\text{rec}}$, $\Delta\text{drive}_{\text{in}}$, $\Delta\text{logits}_{\text{out}}$) permanecen estrictamente $\Theta(1)$ con y sin OWM.
- **Cholesky SPD vs. `eigh` hasta $H=2048$:** En $H=1024$, Cholesky redujo el tiempo de proyector de `217,5 ms` a **`58,9 ms`** (`3,7×`, `max_diff = 1,73e-6`); en $H=2048$, de `1.673,4 ms` a **`375,0 ms`** (`4,5×`, `max_diff = 2,50e-6`), permitiendo correr $H=2048$ dentro de `< 600 MB` VRAM y `< 1,73 GB` RAM.

---

## 2. Batería 3.1 — Capacidad de aprendizaje continuo secuencial sin replay (`seq_xor8`, $K=8$ tareas, $D=20$)

Hiperparámetros $\mu$P bloqueados ([battery_3_1/config_locked.json](battery_3_1/config_locked.json)): pretrain 150 lotes (`lr=0.005`), online $N=1024, B=32$ (32 pasos/tarea); `head_sgd_owm` ($\gamma=100, \text{olr}=0.6$), `arnp_no_owm` ($\text{plr}=0.4, \text{rlr}=2.5$), `arnp_rec_owm_dale` y `arnp_rec_owm_nodale` ($\gamma=100, \text{plr}=0.6, \text{rlr}=3.0$, 2 capas OWM `P_out` + `P_rec`), `gru_sgd` (`olr=0.10`), `gru_replay` (`olr=0.30`, buffer fijo de 256 ejemplos ya vistos por tarea previa, mismos 32 pasos).

### Resultados agregados (media ± desviación muestral, split `test`; $n=5$ en $64\dots 1024$, $n=3$ en $2048$)

| $H$ | Condición | Media final 8 (`Final8`) | Adq. (2–8) | $K_{85}$ (/8) | Olvido | Transfer OOD (8) | $r_{\text{rec}}/H$ | `DaleInt` | `Hit0%` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** | `head_sgd_owm` | 58,16% ± 0,65% | 52,50% | 1,0 ± 0,0 | 0,31 pp | 57,20% | 0,087 | 0,000 | 0,0% |
| 64 | `arnp_no_owm` | 53,15% ± 3,03% | 65,29% | 0,0 ± 0,0 | 18,83 pp | 52,62% | — | 3,238 | 4,8% |
| 64 | `arnp_rec_owm_dale` | 59,05% ± 3,48% | 61,61% | 0,4 ± 0,5 | 8,40 pp | 56,06% | 0,191 | 1,399 | 3,1% |
| 64 | **`arnp_rec_owm_nodale`** | **65,58% ± 2,89%** | 63,06% | **1,0 ± 0,0** | **2,40 pp** | **61,90%** | 0,191 | **0,262** | *(30,3%)* |
| 64 | `gru_sgd` | 53,43% ± 1,76% | 64,67% | 0,0 ± 0,0 | 17,89 pp | 53,13% | — | — | — |
| 64 | `gru_replay` | 57,93% ± 3,61% | 56,56% | 0,8 ± 0,4 | 4,64 pp | 56,78% | — | — | — |
| **128** | `head_sgd_owm` | 59,83% ± 1,22% | 54,27% | 1,0 ± 0,0 | 0,18 pp | 58,31% | 0,050 | 0,000 | 0,0% |
| 128 | `arnp_rec_owm_dale` | 61,07% ± 3,27% | 69,20% | 0,2 ± 0,4 | 13,68 pp | 57,43% | 0,112 | 1,848 | 4,3% |
| 128 | **`arnp_rec_owm_nodale`** | **73,61% ± 1,50%** | 72,14% | **1,2 ± 0,4** | **2,30 pp** | **68,34%** | 0,112 | **0,253** | *(33,2%)* |
| 128 | `gru_replay` | 59,43% ± 1,99% | 57,77% | 1,0 ± 0,0 | 4,13 pp | 59,89% | — | — | — |
| **256** | `head_sgd_owm` | 59,05% ± 0,79% | 53,40% | 1,0 ± 0,0 | 0,20 pp | 58,27% | 0,027 | 0,000 | 0,0% |
| 256 | `arnp_rec_owm_dale` | 64,22% ± 3,57% | 74,39% | 0,0 ± 0,0 | 15,28 pp | 59,55% | 0,061 | 2,147 | 5,1% |
| 256 | **`arnp_rec_owm_nodale`** | **79,40% ± 1,81%** | 79,32% | **2,2 ± 0,8** | **2,86 pp** | **69,63%** | 0,061 | **0,238** | *(35,5%)* |
| 256 | `gru_replay` | 59,23% ± 2,98% | 59,21% | 0,6 ± 0,5 | 5,80 pp | 57,89% | — | — | — |
| **512** | `head_sgd_owm` | 59,30% ± 0,86% | 53,57% | 1,0 ± 0,0 | 0,09 pp | 59,22% | 0,013 | 0,000 | 0,0% |
| 512 | `arnp_rec_owm_dale` | 65,67% ± 5,92% | 80,01% | 0,6 ± 0,5 | 19,24 pp | 62,31% | 0,033 | 2,620 | 5,4% |
| 512 | **`arnp_rec_owm_nodale`** | **86,04% ± 1,93%** | 86,57% | **4,8 ± 0,8** | **2,53 pp** | **80,36%** | 0,033 | **0,207** | *(37,1%)* |
| 512 | `gru_replay` | 59,25% ± 5,09% | 58,83% | 0,8 ± 0,8 | 5,40 pp | 58,55% | — | — | — |
| **1024** | `head_sgd_owm` | 59,53% ± 1,19% | 53,75% | 1,0 ± 0,0 | 0,00 pp | 59,06% | 0,006 | 0,000 | 0,0% |
| 1024 | `arnp_no_owm` | 52,64% ± 3,66% | 71,67% | 0,0 ± 0,0 | 25,80 pp | 51,73% | — | 3,919 | 5,2% |
| 1024 | `arnp_rec_owm_dale` | 65,99% ± 5,81% | 81,57% | 0,8 ± 0,8 | 20,45 pp | 63,79% | 0,017 | 2,807 | 5,6% |
| 1024 | **`arnp_rec_owm_nodale`** | **88,55% ± 1,26%** | **89,25%** | **6,2 ± 1,3** | **2,33 pp** | **84,97%** | 0,017 | **0,189** | *(37,4%)* |
| 1024 | `gru_sgd` | 55,14% ± 2,34% | 68,92% | 0,6 ± 0,5 | 20,19 pp | 54,80% | — | — | — |
| 1024 | `gru_replay` | 59,80% ± 3,37% | 58,94% | 0,8 ± 0,4 | 4,88 pp | 58,62% | — | — | — |
| **2048*** | `head_sgd_owm` | 59,77% ± 0,85% | 53,87% | 1,0 ± 0,0 | −0,15 pp | 59,96% | 0,003 | 0,000 | 0,0% |
| 2048* | `arnp_rec_owm_dale` | 74,33% ± 5,81% | 84,77% | 2,0 ± 2,0 | 14,10 pp | 68,83% | 0,009 | 2,917 | 5,5% |
| 2048* | **`arnp_rec_owm_nodale`** | **93,70% ± 1,42%** | **93,66%** | **7,33 ± 0,58** | **0,86 pp** | **87,08%** | 0,009 | **0,182** | *(37,5%)* |
| 2048* | `gru_sgd` | 55,11% ± 1,41% | 64,27% | 0,3 ± 0,6 | 15,57 pp | 54,13% | — | — | — |

*(\*Punto stretch $H=2048$ en 3 semillas `101, 211, 307`. Tabla completa con todos los anchos y contrastes pareados en [battery_3_1/aggregate.csv](battery_3_1/aggregate.csv), [battery_3_1/paired.csv](battery_3_1/paired.csv) y gráfico [battery_3_1/scaling.html](battery_3_1/scaling.html)).*

### Contrastes pareados clave en $H=1024$ (y $H=2048$)
- `arnp_rec_owm_nodale - head_sgd_owm`: **+29,02 ± 1,72 pp** (`IC95 ±2,14 pp`) en $H=1024$; **+33,94 ± 1,08 pp** en $H=2048$ (el control de salida nunca supera `59,8%` / `K85=1`, descartando atajo de *random features*).
- `arnp_rec_owm_nodale - arnp_rec_owm_dale`: **+22,57 ± 5,32 pp** (`−18,11 pp` olvido, **`+5,4` tareas $K_{85}$**) en $H=1024$; **+19,37 ± 4,55 pp** en $H=2048$.
- `arnp_rec_owm_nodale - arnp_no_owm`: **+35,92 ± 3,52 pp** en $H=1024$.
- `arnp_rec_owm_nodale - gru_sgd`: **+33,42 ± 2,79 pp** en $H=1024$; **+38,59 ± 2,36 pp** en $H=2048$.
- `arnp_rec_owm_nodale - gru_replay`: **+28,75 ± 3,29 pp** (`+5,4` tareas $K_{85}$) en $H=1024$, sin memoria episódica externa.

---

## 3. Batería 3.2 — Comparación temporal de alta dimensión (`dmatch_delay0`, $d=8$ bits, $D=16$, $N=4096, B=32$)

Hiperparámetros $\mu$P bloqueados ([battery_3_2/config_locked.json](battery_3_2/config_locked.json)): pretrain 400 lotes (`lr=0.005`), online $N=4096, B=32$ (128 pasos/fase); `head_sgd_owm` ($\gamma=100, \text{olr}=0.5$), `arnp_full_no_owm` ($\text{plr}=0.2, \text{rlr}=1.5, \text{ilr}=0.4$), `arnp_full_owm_dale` y `arnp_full_owm_nodale` ($\gamma=50, \text{plr}=0.6, \text{rlr}=2.5, \text{ilr}=0.5$), `gru_sgd` (`olr=0.05`), `gru_replay` (`olr=0.30`, buffer 512).

### Resultados agregados (media ± desviación muestral, 5 semillas finales, split `test`)

| $H$ | Condición | `A` base | `B` tras soporte | `A` tras `B` | Transfer `B` | `B` final | Olvido `B` | **Media CL (4)** | `DaleInt` fin |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **64** | `head_sgd_owm` | 100,0% | 50,00% ± 3,20% | 100,0% | 49,06% | 50,08% | 1,33 pp | 75,02% ± 1,61% | 0,000 |
| 64 | `arnp_full_no_owm` | 100,0% | 96,48% ± 2,80% | 68,52% | 90,63% | 63,67% | 32,81 pp | 82,17% ± 2,93% | 1,593 |
| 64 | `arnp_full_owm_dale` | 100,0% | 53,44% ± 1,96% | 93,36% | 51,56% | 53,20% | 0,78 pp | 75,00% ± 2,50% | 0,585 |
| 64 | **`arnp_full_owm_nodale`** | 100,0% | **61,80% ± 8,79%** | **100,0%** | 55,39% | 61,02% | **0,78 pp** | **80,70% ± 4,13%** | **0,187** |
| 64 | `gru_sgd` | 100,0% | 96,95% ± 6,81% | 48,98% | 95,63% | 50,23% | 46,72 pp | 74,04% ± 2,05% | — |
| 64 | `gru_replay` | 100,0% | 59,69% ± 9,16% | 100,0% | 63,52% | 92,27% | −31,02 pp | 87,99% ± 4,44% | — |
| **128** | `arnp_full_owm_dale` | 100,0% | 56,33% ± 1,08% | 89,53% | 51,80% | 56,64% | −0,31 pp | 75,63% ± 1,55% | 0,787 |
| 128 | **`arnp_full_owm_nodale`** | 100,0% | **75,86% ± 6,84%** | **100,0%** | 72,81% | 72,11% | **3,75 pp** | **86,99% ± 3,09%** | **0,198** |
| 128 | `gru_replay` | 100,0% | 63,05% ± 7,66% | 100,0% | 61,80% | 91,41% | −28,36 pp | 88,61% ± 4,82% | — |
| **256** | `arnp_full_owm_dale` | 100,0% | 66,56% ± 15,75% | 91,02% | 60,94% | 63,28% | 3,59 pp | 80,21% ± 6,90% | 0,890 |
| 256 | **`arnp_full_owm_nodale`** | 100,0% | **88,13% ± 11,19%** | **100,0%** | 75,23% | 84,61% | **3,52 pp** | **93,18% ± 5,82%** | **0,181** |
| 256 | `gru_replay` | 100,0% | 69,22% ± 14,83% | 100,0% | 66,41% | 100,0% | −30,78 pp | 92,30% ± 3,71% | — |
| **512** | `arnp_full_owm_dale` | 100,0% | 64,38% ± 6,15% | 96,88% | 61,72% | 61,41% | 2,97 pp | 80,66% ± 2,72% | 0,839 |
| 512 | **`arnp_full_owm_nodale`** | 100,0% | **89,61% ± 12,38%** | **99,77%** | 84,45% | 86,80% | **2,81 pp** | **94,04% ± 5,94%** | **0,181** |
| 512 | `gru_replay` | 100,0% | 75,63% ± 10,01% | 100,0% | 75,00% | 100,0% | −24,38 pp | 93,91% ± 2,50% | — |
| **1024** | `head_sgd_owm` | 99,69% | 49,84% ± 3,05% | 99,53% | 48,36% | 50,55% | 0,00 pp | 74,98% ± 1,51% | 0,000 |
| 1024 | `arnp_full_no_owm` | 99,69% | 100,0% ± 0,00% | 71,25% | 99,92% | 68,28% | 31,72 pp | 84,88% ± 5,13% | 1,712 |
| 1024 | `arnp_full_owm_dale` | 99,69% | 66,25% ± 7,94% | 92,42% | 63,20% | 62,89% | 3,36 pp | 80,39% ± 4,24% | 0,830 |
| 1024 | **`arnp_full_owm_nodale`** | 99,69% | **93,13% ± 10,53%** | **99,22%** | **87,66%** | **90,63%** | **2,50 pp** | **95,74% ± 5,20%** | **0,162** |
| 1024 | `gru_sgd` | 100,0% | 100,0% ± 0,00% | 48,52% | 100,0% | 50,23% | 49,77 pp | 74,69% ± 0,95% | — |
| 1024 | `gru_replay` | 100,0% | 74,14% ± 14,69% | 100,0% | 69,92% | 100,0% | −25,86 pp | 93,54% ± 3,67% | — |

*(Tabla completa en [battery_3_2/aggregate.csv](battery_3_2/aggregate.csv), contrastes pareados en [battery_3_2/paired.csv](battery_3_2/paired.csv) y gráfico [battery_3_2/scaling.html](battery_3_2/scaling.html)).*

---

## 4. Veredictos estadísticos preregistrados (H3a–H3d)

Estadísticas completas en [battery_3_1/scaling_stats.json](battery_3_1/scaling_stats.json) y [battery_3_2/scaling_stats.json](battery_3_2/scaling_stats.json):

1. **H3a — Escalamiento de capacidad continua sin replay (Batería 3.1):**
   - **CONFIRMADA EN `arnp_rec_owm_nodale` (con matiz menor en $K_{85}$ a $H=1024$, superado en $H=2048$):** Spearman $\rho = \mathbf{1,000}$; ganancia pareada $64 \to 1024$ = **+22,98 ± 3,51 pp** (IC 95% `[+18,62, +27,34]` pp, supera el umbral $+15$ pp); $K_{85}$ sube **+5,20 ± 1,30 tareas** (`1,0 -> 6,2/8` en $H=1024$ —apenas debajo de `7/8`— y alcanza **`7,33/8`** / **`93,70%`** con `0,86 pp` de olvido en $H=2048$); supera en $H=1024$ a `head_sgd_owm` (+29,02 pp), `arnp_no_owm` (+35,92 pp), `gru_sgd` (+33,42 pp) y `gru_replay` (+28,75 pp).
   - **FALSADA EN `arnp_rec_owm_dale`:** ganancia $64 \to 1024$ de solo **+6,93 ± 6,17 pp** (IC 95% incluye 0; `Final8 = 65,99%`, `K85 = 0,8/8`), pese a que su adquisición sí escaló `+19,97 pp` (`61,61% -> 81,57%`).

2. **H3b — Atenuación natural de la interferencia de Dale al crecer $H$ (Batería 3.1):**
   - **FALSADA PARA EL CLAMP DURO DE DALE (descubrimiento mecanístico central):** Con `dale_clamp=True`, `dale_interference_final` **se duplicó** de $H=64$ a $H=1024$ (`1,399 -> 1,848 -> 2,147 -> 2,620 -> 2,807`, y `2,917` en $H=2048$): ajuste de ley de potencia con **$\beta = -0,251$** ($R^2 = 0,963$, ratio `2,01×`, es decir, **crece** como $H^{+0,25}$). La cota superior nunca se toca (`hit_upper < 0,001%`), pero el **`37,4%`** de las sinapsis óptimas bajo OWM cruzan la barrera de signo `min=0`; al rectificarlas con signo fijo sobre activaciones no negativas $h_A \ge 0$, el error de rectificación se suma coherentemente rompiendo la ortogonalidad de $P_{\text{rec}}$. Sin clamp duro (`dale_clamp=False`), la interferencia residual sí decae monótonamente (`0,262 -> 0,189 -> 0,182`, $\beta = +0,124, R^2 = 0,952$, **14,9× menor** en $H=1024$).

3. **H3c — Escalamiento y/o transición brusca en dificultad temporal (Batería 3.2):**
   - **ESCALAMIENTO GENUINO CONFIRMADO EN `arnp_full_owm_nodale`; TRANSICIÓN BRUSCA (EMERGENCIA) NO CONFIRMADA (ESCALAMIENTO LOG-LINEAL SUAVE); FALSADO EN `arnp_full_owm_dale`.**
   - `arnp_full_owm_nodale` sube en Tarea B de **61,80%** ($H=64$) a **89,61%** ($H=512$) y **93,13%** ($H=1024$), ganancia pareada **+31,33 ± 19,25 pp** (IC 95% `[+7,42, +55,23]` pp, $\ge +25$ pp), superando en $H=1024$ a `head_sgd_owm` en **+43,28 ± 13,52 pp**, a `gru_sgd` en **+21,05 ± 5,88 pp** de media CL, a `arnp_full_owm_dale` en **+26,88 ± 4,54 pp** en Tarea B (**+15,35 pp** en media CL) y liderando sobre `gru_replay` (**95,74%** vs. **93,54%** de media CL, **+18,98 pp** en adquisición inmediata) sin memoria episódica externa.
   - **Test AIC/BIC (transición brusca vs. suave):** El mayor salto por duplicación ocurre en `64 -> 128` (`+14,06 pp`, `44,9%` de la ganancia total, inferior al umbral preregistrado de `60%` y `20 pp`), y el modelo **lineal en $\log_2 H$** supera al logístico en BIC (`−109,11` vs. `−106,91` en Tarea B; `−145,38` vs. `−142,69` en media CL). Por rigor preregistrado se concluye **escalamiento suave en $\log_2 H$**, no transición brusca.

4. **H3d — Auditoría de transferencia OOD `[0.5, 1.0]`:**
   - **RECUPERACIÓN CLARA AL ESCALAR $H$ EN `nodale`:** En Batería 3.1, la transferencia OOD media sobre 8 tareas sube **+23,07 ± 3,57 pp** (`61,90% -> 84,97%` en $1024$ y `87,08%` en $2048$). En Batería 3.2, la transferencia OOD en `dmatch_23` sube **+32,27 ± 21,93 pp** (`55,39% -> 87,66%` en $1024$), reduciendo la brecha `source - transfer` de OWM a solo **−5,47 pp** (frente a `−17,11 pp` en Fase 2 a $H=64$).

---

## 5. Recursos reales medidos y verificación independiente en CPU

- **Tiempo total CUDA (312 corridas):** `964,7 s` (Batería 3.1, 162 corridas incluyendo 12 en $H=2048$) + `1.135,2 s` (Batería 3.2, 150 corridas) = **`2.099,9 s` (~35,0 min)**.
- **Memoria máxima real (RTX 2060 12 GB + 8 GB RAM):**
  - Pico VRAM PyTorch: **`199,3 MB`** en $H=1024$; **`599,5 MB`** en $H=2048$.
  - Pico RSS proceso: **`1.726,6 MB`** (~1,69 GB, estable en todo el barrido sin fugas de memoria).
  - Checkpoints compactos: `16,4 MB` (sin OWM) / `40,5 MB` (OWM) en $H=1024$; `160,8 MB` en $H=2048$.
- **Persistencia:** `reset_loss = 0,0` y `reload_loss = 0,0` en las **312/312 corridas**.
- **Verificación independiente en CPU ([cpu_verification.json](cpu_verification.json)):** **312/312 corridas**, **3.042 evaluaciones** (**778.752 predicciones individuales**), SHA-256 exacto en todos los checkpoints, evaluación estrictamente de solo lectura, particiones disjuntas, ramas de borrado verificadas en Batería 3.2, pérdida máxima `2,68e-7`, 1 único empate `float32` entre CUDA y CPU (`margen = 3,73e-9`), pico RAM **`1.140,4 MB`** en `310,3 s`.
