# Fase 2 aprobada: protocolo 3 (`arnp-phase2-v1`)

Este protocolo parte del diagnóstico matemático de la Fase 1 ([INFORME.md](../reports/phase1_study/INFORME.md)): en la tarea estática de Fase 1 (`bit0 -> bit1 -> bit0`), el control lineal de salida (`head_sgd`) saturaba el 99,92% por sí solo, la regla recurrente hebbiana escalar tenía magnitud $O(10^{-5})$ y señal invertida respecto al error, y `consolidate()` era una transferencia aritmética sin protección que dejaba el olvido en 44,45 pp (`bit1` caía a 55,47% tras reaprender `bit0`, y `bit0` caía a 47,11% al aprender `bit1`).

## Alcance y nota explícita sobre plausibilidad biológica

> **Nota de alcance:** Esta Fase 2 utiliza **proyección simétrica de 1 paso** ($W_{\text{out,eff}}^\top e$ en el paso final $T$, sin BPTT multi-paso) y **consolidación por proyección ortogonal (OWM)** como **validación controlada** de capacidad de aprendizaje representacional y resistencia al olvido, antes de pasar a mecanismos más estrictamente biológicos (p. ej. alineamiento de feedback asimétrico, trazas de elegibilidad locales o compuertas dendríticas) en fases futuras. No se afirma equivalencia biológica ni se reemplaza la verificación por ablación.

## Mecanismos implementados (cambios mínimos falsables)

1. **Plasticidad de 3 factores de 1 paso (`recurrent_rule="error_3factor"` + `input_plasticity` ablacionable):**
   - Señal postsináptica local en el paso final $T$ mediante proyección simétrica de 1 paso (sin BPTT multi-paso):
     $$\delta_T = \big(e \, W_{\text{out,eff}}\big) \odot \alpha \odot \phi'(\text{drive}_T), \qquad \phi'(z) = \mathbb{I}[z > 0]\big(1 - \tanh^2(z)\big)$$
   - Centrado presináptico en la capa recurrente mediante **EMA por neurona corregida por sesgo** ($\tilde{h}_{T-1} = h_{T-1} - \hat{\mu}_{t-1}$, actualizada después de centrar para evitar anulación con $B = 1$).
   - Se conservan la ley de Dale y la máscara inhibitoria en $W_{\text{rec}}$, y se registra explícitamente la interferencia residual inducida por el `clamp` de Dale sobre la Tarea A (`recurrent_dale_interference_*`).
   - Plasticidad local de 1 paso en `input_projection` (`input_fast`/`input_consolidated`, `input_bias_fast`/`input_bias_consolidated`) usando la misma $\delta_T$, aislada explícitamente mediante las ablaciones `arnp_rec_only` e `arnp_in_only`.
2. **Consolidación por Proyección Ortogonal (OWM normalizada por tarea consolidada):**
   - Acumulación de segundos momentos presinápticos sin centrar sobre vectores aumentados con bias (`[h_T, 1]` de dimensión $65 \times 65$ para `readout`, `[x, 1]` de dimensión $13 \times 13$ para `input_projection`) y estado crudo `h_{T-1}` ($64 \times 64$ para `recurrent`).
   - Al consolidar con tasa $r$, cada tarea aporta su **covarianza media normalizada** $\bar{C} = S_{\text{accum}} / N_{\text{seen}}$ ($S_{\text{cons}} \leftarrow S_{\text{cons}} + r \bar{C}$), haciendo $\gamma$ invariante al número de pasos/ejemplos.
   - Proyector PSD exacto en `float64`: $P = (I + \gamma S_{\text{cons}})^{-1}$, compartido de forma idéntica con el control `head_sgd + OWM` sobre `[h_T, 1]`.

## Baterías experimentales y controles

Todas las tasas y valores de $\gamma$ se seleccionan **únicamente** con el split `validation` en la semilla de desarrollo `909` y luego se bloquean sobre cinco semillas finales inéditas (`101, 211, 307, 401, 503`) evaluadas en `test` (256 consultas por regla/contexto). Los artefactos sellados de Fase 1 (`runs/phase1v2-*` y `reports/phase1_study/`) no se modifican ni mezclan.

### Batería 2.1 — Olvido en tarea estática de Fase 1 (`bit0 -> bit1 -> bit0`)
- Preentrenamiento: 80 lotes de 32 (`lr=0.003`), adaptación online $B=1$, 64 ejemplos por fase (`bit1` y luego `bit0`), `consolidation_rate=1.0`.
- 6 condiciones: `head_sgd`, `head_sgd_owm`, `arnp_no_owm`, `arnp_owm`, `gru60_sgd`, `gru60_replay` (buffer fijo de 256 ejemplos ya vistos en `pretrain` / ejemplos ya vistos en `support`, igual presupuesto exacto de 64 pasos de gradiente en proporción determinista 2 nuevos : 1 replay).

### Batería 2.2 — Comparación temporal cruzada (`match_01 -> match_23 -> match_01`, layout `d4_3cue`)
- Secuencia de 2 pasos (`t=0` cue $u \in \{-1, +1\}^4$ en `0:4`, `t=1` query $v \in \{-1, +1\}^4$ en `0:4`; `4:7` contexto; `7:10` tres coordenadas públicas de `task_cue`; `10` marcador de rol `+1/-1`; `11` huella de ID disjunta). Etiquetas cruzadas: `match_01` $= \mathbb{I}[u_0 = v_1]$, `match_23` $= \mathbb{I}[u_2 = v_3]$ (eliminando el atajo diagonal de `memory`/`adaptation`).
- Preentrenamiento: 200 lotes de 32 (`lr=0.005`) con normalización de norma $L_2$ por columna de los pesos de entrada aplicada por igual a `ARNP.input_projection` y a cada compuerta de `GRU.cell.weight_ih`.
- Adaptación online: una sola pasada de `N=4096` ejemplos en mini-lotes `B=32` (128 actualizaciones por fase, igual presupuesto para todos los modelos).
- 8 condiciones:
  1. `head_sgd` (control de salida SGD sin OWM)
  2. `head_sgd_owm` (misma proyección OWM en salida `[h_T, 1]`, sin plasticidad interna)
  3. `arnp_rec_only` (solo plasticidad recurrente 2A + salida, `input_plasticity=False`, sin OWM)
  4. `arnp_in_only` (solo plasticidad de entrada 1-paso + salida, `recurrent_plasticity=False`, sin OWM)
  5. `arnp_full_no_owm` (entrada + recurrencia + salida, sin OWM)
  6. `arnp_full_owm` (entrada + recurrencia + salida con OWM en las 3 capas: `65×65`, `64×64`, `13×13`)
  7. `gru60_sgd` (BPTT completo online)
  8. `gru60_replay` (BPTT completo con buffer fijo de 512 ejemplos ya vistos en `pretrain`/`support`, 16 nuevos + 16 replay por lote de 32 = mismos 128 pasos de gradiente).

## Reproducir

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\preflight_phase2.py --device cuda
.\.venv\Scripts\python.exe scripts\run_phase2_study.py --device cuda --battery all
.\.venv\Scripts\python.exe scripts\verify_phase2_study.py
```
