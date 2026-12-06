# ARNP — Informe final de la Fase 2 (`arnp-phase2-v1`)

Se completó la implementación de Fase 2 ([docs/phase2_protocol_v1.md](../../docs/phase2_protocol_v1.md)), el pre-vuelo en semilla 909 ([preflight.json](preflight.json)), **89 pruebas unitarias en verde**, **70 corridas finales en CUDA** (30 en Batería 2.1 + 40 en Batería 2.2 sobre las cinco semillas inéditas `101, 211, 307, 401, 503` con hiperparámetros bloqueados únicamente en validación sobre semilla `909`) y la **verificación independiente en CPU** ([cpu_verification.json](cpu_verification.json): 70/70 corridas, 1.260 evaluaciones y todas las ramas de borrado reproducidas exactamente con tolerancia de pérdida `< 1e-5`).

> **Alcance:** Esta fase valida de forma controlada la **proyección simétrica de 1 paso** ($W_{\text{out,eff}}^\top e$, sin BPTT multi-paso) y la **consolidación ortogonal OWM normalizada por tarea** (`65×65` en salida con bias, `64×64` en recurrencia, `13×13` en entrada con bias) antes de abordar variantes más estrictamente biológicas en fases posteriores. Los artefactos sellados de Fase 1 (`runs/phase1v2-*` y `reports/phase1_study/`) no fueron modificados.

---

## Batería 2.1 — Olvido en tarea estática de Fase 1 (`bit0 -> bit1 -> bit0`, $N=64, B=1$)

Hiperparámetros bloqueados en semilla 909 ([battery_2_1/tuning.json](battery_2_1/tuning.json)): `arnp_no_owm`/`head_sgd` (`plr=0.48`, `rlr=0.12`), `arnp_owm`/`head_sgd_owm` (`gamma=200`, `plr=2.0`, `rlr=0.12`), `gru60_sgd` (`olr=0.03`), `gru60_replay` (`olr=0.03`, buffer fijo de 256 ejemplos vistos en `pretrain` / 43 vistos en `support`, mismos 64 pasos).

### Resultados agregados (media ± desviación muestral, 5 semillas finales, split `test`)

| Condición | `bit0` base | `bit1` tras soporte | `bit0` tras `bit1` | Transfer `bit1` | `bit1` final | `bit0` final | Olvido `bit1` | Media CL (4 puntos) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `head_sgd` | 100,00% | 99,92% ± 0,17% | 47,11% ± 3,45% | 95,70% ± 6,69% | 55,55% ± 1,80% | 100,00% | 44,37% ± 1,80% | 75,64% ± 0,69% |
| `arnp_no_owm` | 100,00% | 100,00% ± 0,00% | 47,89% ± 3,24% | 95,78% ± 5,80% | 57,03% ± 2,86% | 100,00% | 42,97% ± 2,86% | 76,23% ± 1,26% |
| `gru60_sgd` | 100,00% | 100,00% ± 0,00% | 46,95% ± 3,30% | 100,00% ± 0,00% | 51,33% ± 3,12% | 100,00% | 48,67% ± 3,12% | 74,57% ± 0,87% |
| `gru60_replay` | 100,00% | 75,62% ± 16,32% | 82,27% ± 11,90% | 73,67% ± 14,61% | 63,98% ± 8,21% | 100,00% | 11,64% ± 21,93% | 80,47% ± 1,81% |
| `head_sgd_owm` | 100,00% | 94,22% ± 8,26% | **100,00% ± 0,00%** | 77,42% ± 7,00% | **94,14% ± 8,30%** | 100,00% | **0,08% ± 0,17%** | 97,09% ± 4,14% |
| **`arnp_owm`** | 100,00% | **96,80% ± 6,10%** | **100,00% ± 0,00%** | 77,97% ± 9,52% | **96,64% ± 6,25%** | 100,00% | **0,16% ± 0,21%** | **98,36% ± 3,09%** |

- **Veredicto H2a (resolución del olvido del 55,47%): CONFIRMADA.** OWM eliminó casi por completo el olvido sin almacenar ni repetir ejemplos: `bit0` tras `bit1` pasó de **47,89% a 100,00%** (+52,11 pp) y `bit1` final pasó de **57,03% a 96,64%** (olvido de **0,16 pp** vs. 42,97 pp sin OWM y 48,67 pp en `gru60_sgd`), superando además a `gru60_replay` en **+17,89 pp** de media CL.
- **Límite observado:** OWM redujo la transferencia OOD a contexto `[0.5, 1.0]` de **95,78% a 77,97%**, al restringir los pesos al subespacio ortogonal al contexto fuente.

---

## Batería 2.2 — Comparación temporal cruzada (`match_01 -> match_23 -> match_01`, `d4_3cue`, $N=4096, B=32$)

Hiperparámetros bloqueados en semilla 909 ([battery_2_2/tuning.json](battery_2_2/tuning.json)): `head_sgd` (`olr=0.5`), `head_sgd_owm` (`gamma=200, olr=0.5`), `arnp_rec_only` (`plr=0.6, rlr=8.0`), `arnp_in_only` (`plr=0.15, ilr=0.3`), `arnp_full_no_owm` (`plr=0.15, rlr=1.0, ilr=0.3`), `arnp_full_owm` (`gamma=50, plr=0.6, rlr=2.5, ilr=0.5`), `gru60_sgd` (`olr=0.05`), `gru60_replay` (`olr=0.3`, buffer fijo de 512 ejemplos vistos).

### Resultados agregados (media ± desviación muestral, 5 semillas finales, split `test`)

| Condición | `match_01` base | `match_23` tras soporte | `match_01` tras `match_23` | Transfer `match_23` | `match_23` final | `match_01` final | Olvido `match_23` | Media CL | Dale interf. (sup/fin) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `head_sgd` | 99,30% | 50,16% ± 3,83% | 80,00% ± 22,31% | 48,05% ± 3,84% | 49,38% ± 3,26% | 100,00% | 2,50% ± 2,24% | 69,88% ± 5,87% | 0,000 / 0,000 |
| `head_sgd_owm` | 99,30% | 49,22% ± 3,55% | 99,06% ± 2,10% | 47,58% ± 3,57% | 49,45% ± 3,55% | 100,00% | 1,80% ± 2,19% | 74,43% ± 1,95% | 0,000 / 0,000 |
| `arnp_in_only` | 99,30% | 50,78% ± 1,46% | 97,19% ± 4,31% | 47,73% ± 4,03% | 48,28% ± 2,32% | 100,00% | 4,37% ± 2,06% | 74,06% ± 0,93% | 0,000 / 0,000 |
| `arnp_rec_only` | 99,30% | 64,45% ± 9,52% | 60,00% ± 12,66% | 53,28% ± 5,03% | 50,55% ± 3,25% | 88,91% ± 17,44% | 14,92% ± 8,71% | 65,98% ± 7,21% | 3,188 / 4,258 |
| `arnp_full_no_owm` | 99,30% | **99,06% ± 2,10%** | 68,83% ± 19,89% | 89,38% ± 9,76% | 69,45% ± 8,60% | 100,00% | 29,61% ± 8,44% | 84,34% ± 5,80% | 0,891 / 1,191 |
| **`arnp_full_owm`** | 99,30% | **96,17% ± 4,59%** | **78,91% ± 15,85%** | 72,27% ± 19,46% | **89,45% ± 10,53%** | **100,00%** | **6,72% ± 10,95%** | **91,13% ± 6,03%** | 0,814 / 0,850 |
| `gru60_sgd` | 99,53% | **100,00% ± 0,00%** | 50,78% ± 2,41% | 100,00% ± 0,00% | 51,95% ± 4,92% | 94,30% ± 12,75% | 48,05% ± 4,92% | 74,26% ± 2,67% | — |
| `gru60_replay` | 99,53% | 64,69% ± 5,57% | **100,00% ± 0,00%** | 67,89% ± 5,52% | **97,97% ± 3,39%** | 100,00% | −33,28% ± 5,79% | 90,66% ± 1,79% | — |

### Contrastes pareados clave (5 semillas, [battery_2_2/paired.csv](battery_2_2/paired.csv))
- `arnp_full_no_owm - head_sgd`: **+48,91 ± 4,73 pp** en `match_23` tras soporte.
- `arnp_full_owm - head_sgd_owm`: **+46,95 ± 1,86 pp** en `match_23` tras soporte; **+40,00 ± 10,43 pp** en `match_23` final; **+16,70 ± 5,96 pp** en media CL.
- `arnp_in_only - head_sgd`: **+0,63 ± 3,30 pp** (la plasticidad de entrada sola **no** resuelve la tarea).
- `arnp_rec_only - head_sgd`: **+14,30 ± 12,05 pp** (supera al azar pero sin llegar al 85% por sí sola).
- `arnp_full_owm - arnp_full_no_owm`: **−22,89 ± 15,05 pp** de olvido en `match_23` (**+20,00 ± 12,94 pp** en `match_23` final, **+10,08 ± 23,38 pp** en `match_01` tras `match_23`, **+6,80 ± 7,51 pp** en media CL).
- `arnp_full_owm - gru60_sgd`: **−41,33 ± 10,90 pp** de olvido en `match_23` (**+37,50 ± 8,95 pp** en `match_23` final, **+28,12 ± 15,73 pp** en `match_01` tras `match_23`, **+16,88 ± 7,46 pp** en media CL).
- `arnp_full_owm - gru60_replay`: **+31,48 ± 7,04 pp** en adquisición inmediata de `match_23` y **+0,47 ± 6,85 pp** en media CL, sin memoria episódica externa.

### Veredicto honesto de hipótesis en Batería 2.2
1. **H0 (imposibilidad para `head_sgd`): CONFIRMADA.** `head_sgd` (50,16%) y `head_sgd_owm` (49,22%) quedaron en azar puro.
2. **H1 (plasticidad interna vs. control de salida): CONFIRMADA COMO SINERGIA ENTRADA + RECURRENCIA, PARCIAL PARA RECURRENCIA SOLA.** Las ablaciones muestran un resultado más limpio que la hipótesis inicial: `arnp_in_only` queda en azar (**50,78%**) y `arnp_rec_only` sin OWM alcanza solo **64,45% ± 9,52%** (no superó el umbral de 85% en las 5 semillas); en cambio, su combinación (`arnp_full_no_owm` / `arnp_full_owm`) mediante la misma proyección local de 1 paso salta a **99,06% / 96,17%** (+48,9 / +47,0 pp sobre los controles de salida).
3. **H2b (OWM en 3 capas contra el olvido): CONFIRMADA CON MATIZ DE DALE.** `arnp_full_owm` redujo el olvido de `match_23` de **29,61 pp a 6,72 pp** (−22,89 pp vs. sin OWM y −41,33 pp vs. `gru60_sgd`) y obtuvo la mayor media CL del estudio (**91,13%**). Sin embargo, el diagnóstico `recurrent_dale_interference` (`0,814 / 0,850` en `arnp_full_owm`) muestra que el `clamp` no lineal de Dale aún deja interferencia residual en `match_01` tras `match_23` (78,91% media, con 63% en semillas 101 y 307 frente a 93%–96% en 211 y 401; en semilla 909 `gamma=50` superó a `gamma=200` por solo 0,001 en `cl_mean`).

## Recursos y verificación
- **Tiempo total corridas finales CUDA:** 112,6 s (B2.1, 30 corridas) + 236,3 s (B2.2, 40 corridas) = **348,9 s**.
- **Memoria máxima:** RAM de proceso **1.169,7 MiB**, VRAM PyTorch **74,89 MiB**.
- **Persistencia:** `reset_loss = 0,0` y `reload_loss = 0,0` en las 70 corridas finales.
- **Verificación independiente en CPU:** 70/70 corridas, **1.260 evaluaciones** y todas las ramas de borrado verificadas en [cpu_verification.json](cpu_verification.json).
