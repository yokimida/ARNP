# Fase 4 aprobada: protocolo 5 (`arnp-phase4-v1`) — Compuertas Dendríticas Bio-Inspiradas para Memoria Resistente a Distractores + Aprendizaje Continuo sin Replay

Este protocolo ataca directamente la frontera arquitectónica documentada en la Fase 3 ([docs/phase3_protocol_v1.md](phase3_protocol_v1.md), [reports/phase3_study/INFORME.md](../reports/phase3_study/INFORME.md)): sobre `dmatch_delay1` (1 frame distractor activo de amplitud completa sobre 8 bits), la `GRU` con compuertas alcanzó `98,4%–100%` en preentrenamiento pero sufrió olvido catastrófico al `~50%` en SGD online, mientras ARNP sin compuertas quedó en `46,1%` en todos los anchos.

## Alcance y transparencia científica

> **Qué es estrictamente local en tiempo (cero BPTT online):** la dinámica de compuerta dendrítica $g_t$, el estado $h_t$, las trazas hacia adelante *e-prop* ($e_t^{\text{in}}, e_t^{\text{gate,in}}$) y la regla delta de salida.
> **Aproximaciones controladas (no plausibilidad biológica estricta):** proyección simétrica de salida en el paso final ($L_T = W_{\text{out,eff}}^\top e_T$), proyectores OWM exactos por Cholesky `float64` (con $\gamma_{\text{in}}$ desacoplado de $\gamma_{\text{out,rec}}$), preentrenamiento offline en Tarea A con BPTT idéntico para ARNP y GRU antes del régimen online, y `dale_clamp=False` en el régimen principal tras la falsación mecanística de H3b en Fase 3. Los artefactos sellados de Fases 1–3 permanecen intactos.

## 1. Mecanismo de compuerta apical de bajo rango (`dendritic_gating=True`, $R=16$)

Inspirado en el control modulatorio de baja dimensión de interneuronas dendríticas (SOM/VIP) sobre dendritas apicales piramidales, se agrega de forma 100% retrocompatible (`dendritic_gating: bool = False` por defecto) un compartimento apical compacto:

$$u_t^{\text{gate}} = W_{\text{gate,in}}^{\text{eff}} x_t + b_{\text{gate}}^{\text{eff}} + B_{\text{gate}}(A_{\text{gate}} h_{t-1}), \qquad g_t = \sigma(u_t^{\text{gate}}) \in (0, 1)^H$$

$$h_t = (1 - g_t) \odot h_{t-1} + g_t \odot \text{ReLU}(\tanh(d_t))$$

- **Eficiencia de parámetros frente a GRU del mismo ancho $H$ ($D=16, R=16$):**
  - $H=64$: ARNP-DG **8.450** vs. GRU **15.874** (**0,53×**).
  - $H=256$: ARNP-DG **82.946** vs. GRU **210.946** (**0,39×**).
  - $H=1024$: ARNP-DG **1.118.210** vs. GRU **3.203.074** (**0,35×**, apenas +4,7% sobre ARNP sin compuertas).
- **Invarianza $\mu$P:** `gate_in.bias` se inicializa en $\text{logit}(\alpha_{\text{base}})$ con escalas E/I balanceadas ($\rho_{\text{init}} \approx 0,65$ idéntico a Fase 3), `gate_in.weight` $\sim \mathcal{N}(0, (0.25/\sqrt{D})^2)$, `gate_rec_down` ($A_{\text{gate}} \in \mathbb{R}^{R \times H}$) usa escala readout $\mu$P ($\sigma = 0.1\sqrt{64}/H$, AdamW lr $/ s_H$) y `gate_rec_up` ($B_{\text{gate}} \in \mathbb{R}^{H \times R}$) usa $\sigma = 0.25/\sqrt{R}$.
- **Regularización justa en preentrenamiento:** `colnorm_mode="input_only"` normaliza únicamente las columnas de la proyección de entrada (`input_projection.weight` en ARNP/ARNP-DG; bloque candidato `weight_ih[2H:3H]` en GRU) y `gate_weight_decay=0.15` penaliza de forma equivalente los pesos de compuerta de entrada (`gate_in.weight` en ARNP-DG; `weight_ih[:2H]` en GRU), evitando que `W_gate` absorba el sesgo constante en `task_cue` o ruido distractor.
- **OWM multi-paso con $\gamma_{\text{in}}$ desacoplado:** `P_rec` acumula los estados presinápticos activos $\{h_0, \dots, h_{T-2}\}$ normalizados por $B(L+1)$; `P_in` acumula todos los frames $\{x_0, \dots, x_{T-1}\}$ con $\gamma_{\text{in}} = 2.0$ independiente de $\gamma_{\text{out,rec}} = 25.0$ (evitando el aplastamiento $1.400\times$ sobre `bits 0..7` diagnosticado en pre-vuelo con $\gamma_{\text{in}}=50$).
- **Ablación de crédito online (`1step` vs. `eprop`):** `online_credit="eprop"` propaga hacia adelante la traza diagonal local $e_{t}^{\text{in}} = (1 - g_t) e_{t-1}^{\text{in}} + g_t \phi'(d_t) \bar{x}_t$ (sin BPTT), contrastada directamente contra `online_credit="1step"` en Batería 4.1.

## 2. Baterías oficiales e hiperparámetros bloqueados (semilla `909`, `validation`)

Todos los hiperparámetros $\mu$P fueron bloqueados **una única vez** en la semilla `909` (`validation`) y se comparten sin reajuste en todos los anchos $H$ y retardos $L$ sobre las **5 semillas finales inéditas (`101, 211, 307, 401, 503`, split `test`, 256 consultas/contexto)**. Las corridas compartidas entre Batería 4.1 y 4.2B usan ID canónico `phase4v1-h{H}-l{L}-{cond}-s{seed}` para ejecutarse una sola vez sin duplicar cómputo (**245 corridas únicas totales**).

- **Preentrenamiento común (`dmatch_01`, $d=8$ bits, $D=16$):** 400 lotes de 32 (`lr=0.005`, `colnorm_mode="input_only"`, `gate_weight_decay=0.15`).
- **Adaptación online (`dmatch_23 -> dmatch_01`):** $N=4096$ (`128` lotes de `B=32` por fase):
  - `arnp_dg_1step_owm` y `arnp_dg_eprop_in_owm` (`dale_clamp=False`, $R=16$): `owm_gamma=25.0`, `owm_in_gamma=2.0`, `plastic_lr=1.2`, `recurrent_lr=6.0`, `input_lr=0.8`.
  - `arnp_ungated_owm`: idéntico con `dendritic_gating=False` (reproduce frontera Fase 3).
  - `head_sgd_owm_dg`: compuertas preentrenadas, solo readout + OWM (`owm_gamma=100.0`, `olr=0.5`).
  - `arnp_dg_no_owm`: `owm_gamma=0.0`, `plastic_lr=0.4`, `recurrent_lr=2.5`, `input_lr=0.5`.
  - `gru_sgd`: mismo ancho $H$, `olr=0.30` (BPTT completo online).
  - `gru_replay`: mismo ancho $H$, `olr=0.50`, buffer fijo de 512 ejemplos ya vistos en pretrain/support, mismos 128 pasos de gradiente por fase.
- **Batería 4.1:** $H=256$, $L \in \{1, 2\}$, las 7 condiciones $\times$ 5 semillas (**70 corridas**).
- **Batería 4.2B:** $H \in \{64, 256, 1024\} \times L \in \{1, 2, 3\}$, 5 condiciones núcleo (`arnp_ungated_owm`, `head_sgd_owm_dg`, `arnp_dg_1step_owm`, `gru_sgd`, `gru_replay`) $\times$ 5 semillas (**225 entradas; 50 compartidas con B4.1 + 175 corridas adicionales**).

## 3. Criterios preregistrados de falsación (H4a–H4d)

- **H4a (Resistencia a distractores + retención continua sin replay, B4.1, $H=256$, $L \in \{1, 2\}$):** Confirmada si `arnp_dg_1step_owm` logra `A` base $\ge 95\%$ ($\ge +35\text{ pp}$ vs. `arnp_ungated_owm`), `B` tras soporte $\ge 85\%$ ($\ge +25\text{ pp}$ vs. `head_sgd_owm_dg`, IC 95% $>0$), `A` tras `B` $\ge 90\%$, olvido de `B` $\le 10\text{ pp}$, media CL superior en $\ge +10\text{ pp}$ a `arnp_dg_no_owm` y $\ge +15\text{ pp}$ a `gru_sgd`, y empatando (dentro de $-3\text{ pp}$) o superando a `gru_replay` sin memoria episódica externa.
- **H4b (Aporte marginal de *e-prop* vs. 1-step, B4.1):** Confirmada necesidad de `eprop` si `arnp_dg_eprop_in_owm - arnp_dg_1step_owm >= +5 pp` pareados (IC 95% $>0$) en `B` o media CL sin aumentar olvido $>3\text{ pp}$; confirmada suficiencia/parsimonia de `1step` si `1step` cumple H4a y `|eprop - 1step| < 3 pp` (o `1step` supera a `eprop`).
- **H4c (Estrés combinado ancho $\times$ horizonte, B4.2B):** Confirmada si en $H=1024$ la caída de media CL entre $L=1$ y $L=3$ es $\le 5\text{ pp}$, la media CL en $H=1024$ alcanza $\ge 90\%$ con olvido $\le 5\text{ pp}$, y se preserva el escalamiento $\mu$P al crecer $H$ de $64 \to 1024$ (falsada si colapsa $>15\text{ pp}$ en $L=3$ o se degrada de $256 \to 1024$).
- **H4d (Auditoría OOD `[0.5, 1.0]` bajo compuertas):** Reporte pareado de `transfer_after_support` y brecha `ood_gap = transfer - source` en `ARNP-DG + OWM` vs. `GRU` para cuantificar si las compuertas introducen sensibilidad al contexto OOD.

## Reproducir

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -u scripts\preflight_phase4.py --device cuda
.\.venv\Scripts\python.exe -u scripts\run_phase4_study.py --device cuda --battery all
.\.venv\Scripts\python.exe -u scripts\verify_phase4_study.py
```
