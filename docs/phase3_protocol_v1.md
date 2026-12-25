# Fase 3 aprobada: protocolo 4 (`arnp-phase3-v1`) — Escalamiento y Fenómenos Emergentes

Este protocolo amplía los hallazgos de la Fase 2 ([docs/phase2_protocol_v1.md](phase2_protocol_v1.md), [reports/phase2_study/INFORME.md](../reports/phase2_study/INFORME.md)) para estudiar el comportamiento de ARNP al escalar exponencialmente la dimensión oculta $H \in \{64, 128, 256, 512, 1024\}$ (más un punto *stretch* en $H=2048$ en Batería 3.1).

## Alcance, plausibilidad biológica y límite arquitectónico medido

> **Nota de alcance:** Al igual que en Fase 2, la Fase 3 utiliza **proyección simétrica de 1 paso** ($W_{\text{out,eff}}^\top e$ en el paso final $T$, sin BPTT multi-paso) y **consolidación ortogonal OWM** como entorno controlado para estudiar leyes de escalamiento, capacidad continua y el efecto estructural del clamp de Dale. No se afirma plausibilidad biológica estricta.

> **Límite arquitectónico documentado (`dmatch_delay1`):** Durante la calibración en la semilla de desarrollo `909` (`validation`), se evaluó la tarea temporal con **1 frame distractor activo de amplitud completa** sobre 8 bits (`dmatch_delay1`). La `GRU` con compuertas multiplicativas resolvió el preentrenamiento al **98,4%–100,0%** en todos los anchos ($H=64, 256, 1024$), mientras que ARNP —al carecer de compuertas multiplicativas de entrada/olvido— quedó en **46,1%** en todos los anchos. Este resultado delimita explícitamente el alcance de la recurrencia sin compuertas frente a distractores activos de amplitud completa.

## 1. Estabilidad matemática independiente de $H$ (`width_scaling="mup"`)

Con el escalado legado de Fase 1–2 (`width_scaling="legacy"`, preservado por defecto para retrocompatibilidad 100%), aumentar $H \ge 256$ dispara seis fallas de escala:
1. El autovector de paridad de Dale + máscara alternada crece como $\lambda_{\text{alt}} = -0.8\,\mu_s\sqrt{H}$ (`0,649 -> 1,294 -> 2,581` en $H=64 \to 256 \to 1024$).
2. `activation_alpha = linspace(0.25, 0.9, H)` concentra las neuronas inhibitorias (`[-n_inhibitory:]`) en el extremo rápido ($\bar{\alpha}_I \approx 0,835$ vs. $\bar{\alpha}_E \approx 0,51$), rompiendo el balance E/I en $O(\sqrt{H})$.
3. `readout_fast` escala $\Delta\text{logits}$ como $O(H)$ mientras `bias_fast` escala como $O(1)$.
4. Con inicialización estándar, $\Delta\text{drive}_{\text{rec}}$ explota como $\sqrt{H}$ mientras $\Delta\text{drive}_{\text{in}}$ se apaga como $1/\sqrt{H}$.
5. Los autovalores dominantes de $S_{\text{out}}$ y $S_{\text{rec}}$ crecen linealmente con $H$, multiplicando $\gamma_{\text{eff}}$ por $H/64$ y rompiendo el balance peso/bias en $[h_T, 1]$.
6. El límite superior del clamp de Dale (`max=2.0`) queda fijo frente a pesos de orden $O(1/H)$.

Bajo `width_scaling="mup"` con referencia $H_0 = 64, D_0 = 12$ ($s_H = H/64$, $s_D = D/12$) y `ei_balanced_timescales=True`:
- `stable_recurrent()` divide por $H/\sqrt{64} = \sqrt{64}\,s_H$ (fijando $\lambda_{\text{alt}} \approx -0,65$ en todo $H$) y `max_weight = 2.0 / s_H`.
- `activation_alpha`, `memory_alpha` y `adaptation_alpha` se distribuyen con `linspace` separado en E y en I ($\bar{\alpha}_E = \bar{\alpha}_I$).
- `readout.weight` inicializa con $\sigma = 0.03\sqrt{64}/H$ y Adam usa `lr / s_H` en `readout.weight` (y en `weight_hh`, `readout.weight` de la GRU, junto con multiplicadores $\mu$P equivalentes en SGD online de la GRU).
- Cambio de base unificado $\bar{h} = h/\sqrt{s_H}$, $\bar{x} = x/\sqrt{s_D}$ en OWM y actualización de salida (`[h_T/sqrt(s_H), 1]`, `h_{T-1}/sqrt(s_H)`, `[x/sqrt(s_D), 1]`): garantiza autovalores $\Theta(1)$ en OWM, balance exacto peso/bias, equivalencia numérica exacta entre `head_sgd + OWM` y salida local + OWM, $\Delta W_{\text{rec}}$ sin atenuación espuria ($\eta_{\text{rec}}$ constante $\Theta(1)$) e `input_fast` compensada por $s_H / s_D$.
- **Inversa SPD exacta por Cholesky en CPU `float64`** (`cholesky_ex` + `cholesky_inverse`, con *fallback* a `eigh`): 3,7×–4,5× más rápida en $H=1024\text{–}2048$ (`58,9 ms` y `375,0 ms`), menos de la mitad de RAM de trabajo, y diferencia máxima $\le 2.5\times 10^{-6}$ frente a `eigh`.
- **Ablación `dale_clamp` (`True` por defecto vs. `False`):** aisla el efecto de la barrera dura de signo `min=0` sobre la ortogonalidad de OWM (`P_rec`), midiendo además `hit_zero_fraction` y `hit_upper_fraction`.

## 2. Baterías oficiales e hiperparámetros bloqueados (semilla `909`, `validation`)

Todos los hiperparámetros $\mu$P se bloquean **una sola vez** en la semilla de desarrollo `909` (`validation`) y se comparten sin reajuste en todos los anchos $H$ sobre las 5 semillas finales inéditas (`101, 211, 307, 401, 503`, split `test`, 256 consultas por regla/contexto). El comparador `GRU` usa el **mismo ancho oculto $H_{\text{GRU}} = H$** ($3\times$ parámetros entrenables que ARNP, conservador en contra de ARNP).

### Batería 3.1 — Capacidad continua secuencial sin replay (`seq_xor8`, $K=8$ tareas, $D=20$)
- Cadena de 8 reglas XOR por pares (`xor8_01 -> xor8_23 -> xor8_45 -> xor8_67 -> xor8_02 -> xor8_13 -> xor8_46 -> xor8_57`) sobre 8 bits binarios + 4 nuisances de contexto + 7 coordenadas `task_cue` Walsh-Hadamard (producto interno mutuo $-1$) + 1 huella de identidad disjunta, presentadas en 2 pasos.
- Preentrenamiento en `xor8_01`: 150 lotes de 32 (`lr=0.005`, normalización de columnas de entrada); online en tareas 2..8: 32 lotes de 32 ($N=1024$/tarea), `consolidate()` tras cada tarea.
- **Barrido principal:** $H \in \{64, 128, 256, 512, 1024\} \times 5$ semillas $\times 6$ condiciones: `head_sgd_owm`, `arnp_no_owm`, `arnp_rec_owm_dale` ($\gamma=100, \text{plr}=0.6, \text{rlr}=3.0$), `arnp_rec_owm_nodale` ($\gamma=100, \text{plr}=0.6, \text{rlr}=3.0$, `dale_clamp=False`), `gru_sgd` (`olr=0.10`) y `gru_replay` (`olr=0.30`, buffer fijo de 256 ejemplos ya vistos por tarea previa, mismos 32 pasos de gradiente por tarea).
- **Punto *stretch* $H=2048$:** 3 semillas (`101, 211, 307`) $\times 4$ condiciones núcleo (`head_sgd_owm`, `arnp_rec_owm_dale`, `arnp_rec_owm_nodale`, `gru_sgd`).

### Batería 3.2 — Comparación temporal de alta dimensión (`dmatch_delay0`, $d=8$ bits, $D=16$)
- Regla `dmatch_01 -> dmatch_23 -> dmatch_01` (`delay=0`, 8 bits binarios independientes por frame + 3 nuisances + 3 `task_cue` + rol + identidad).
- Preentrenamiento en `dmatch_01`: 400 lotes de 32 (`lr=0.005`, normalización de columnas de entrada); adaptación online: $N=4096$ ($128$ lotes de $B=32$, seleccionado frente a $N=2048$ en semilla `909` por alcanzar $\ge 85\%$ en $H=1024$).
- **Barrido:** $H \in \{64, 128, 256, 512, 1024\} \times 5$ semillas $\times 6$ condiciones: `head_sgd_owm` ($\gamma=100, \text{olr}=0.5$), `arnp_full_no_owm` ($\text{plr}=0.2, \text{rlr}=1.5, \text{ilr}=0.4$), `arnp_full_owm_dale` ($\gamma=50, \text{plr}=0.6, \text{rlr}=2.5, \text{ilr}=0.5$), `arnp_full_owm_nodale` (idéntico con `dale_clamp=False`), `gru_sgd` (`olr=0.05`) y `gru_replay` (`olr=0.30`, buffer fijo de 512 ejemplos vistos, mismos 128 pasos de gradiente).

## 3. Criterios preregistrados de falsación (H3a–H3d)

- **H3a (Capacidad continua sin replay, B3.1):** Confirmada si `Final8(H)` crece monótonamente (Spearman $\rho \ge 0.8$), gana $\ge +15\text{ pp}$ pareados de $H=64$ a $1024$ (IC 95% excluyendo 0), retiene $K_{85}(1024) \ge K_{85}(64) + 2$ ($\ge 7/8$), supera en $\ge +20\text{ pp}$ a `arnp_no_owm` y `gru_sgd`, y en $\ge +5\text{ pp}$ a `head_sgd_owm`.
- **H3b (Atenuación natural del clamp de Dale con $H$, B3.1):** Confirmada si `dale_interference_final` decae $\ge 40\%$ de $H=64$ a $1024$ (exponente $\beta > 0.25$); falsada si permanece plana o crece ($\beta \le 0.1$).
- **H3c (Escalamiento y posible transición brusca, B3.2):** Escalamiento confirmado si en $H \in \{512, 1024\}$ alcanza $\ge 85\%$ en Tarea B (ganancia $\ge +25\text{ pp}$ sobre $H=64$), supera a `head_sgd_owm` en $\ge +20\text{ pp}$ y a `gru_sgd` en $\ge +15\text{ pp}$ de media CL. Transición brusca (emergencia) confirmada **solo** si un único paso de duplicación ($H_k \to 2H_k$) explica $\ge 60\%$ de la ganancia total ($\ge +20\text{ pp}$) y el ajuste logístico vence al lineal en $\log_2 H$ por AIC **y** BIC.
- **H3d (Transferencia OOD `[0.5, 1.0]`):** Auditoría pareada de si el mayor espacio nulo de OWM reduce la caída OOD al escalar $H$.

## Reproducir

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\preflight_phase3.py --device cuda
.\.venv\Scripts\python.exe -u scripts\run_phase3_study.py --device cuda --battery all
.\.venv\Scripts\python.exe -u scripts\verify_phase3_study.py
```
