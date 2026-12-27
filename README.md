# ARNP — prototipo experimental de plasticidad neuronal

ARNP es un laboratorio local en Python/PyTorch y Streamlit para comprobar si cambios sinápticos durante el uso contribuyen al aprendizaje, a su retención y a la transferencia entre contextos sintéticos. Comienza con 64 unidades recurrentes y permite estudiar tamaños pequeños antes de escalar.

Es un prototipo científico, no una simulación de un cerebro ni una demostración de AGI. Las curvas proceden de ejecuciones de tareas sintéticas reales; que los datos sean sintéticos no significa que las métricas estén inventadas. No se incluyen curvas demostrativas como resultados experimentales.

## Fase 4: compuertas dendríticas de bajo rango ($R=16$) + aprendizaje continuo bajo distractores activos

La Fase 4 implementa el **protocolo 5 (`arnp-phase4-v1`)** definido en [docs/phase4_protocol_v1.md](docs/phase4_protocol_v1.md) para superar la frontera arquitectónica medida en Fase 3, donde ARNP sin compuertas quedaba en `46,1%` bajo 1 distractor activo completo (`dmatch_delay1`) mientras la GRU alcanzaba `100%` en preentrenamiento pero olvidaba la Tarea A al adaptarse en línea. Se agrega un compartimento apical dendrítico retrocompatible de bajo rango $R=16$ (`dendritic_gating=True`, `False` por defecto para preservar Fases 1–3), trazas locales hacia adelante *e-prop* opcionales (`online_credit="eprop"`, cero BPTT en línea), consolidación OWM multi-paso desacoplada (`owm_gamma=25.0`, `owm_in_gamma=2.0`, `dale_clamp=False`), normalización de columnas solo sobre la proyección de entrada (`colnorm_mode="input_only"`) y regularización equivalente de compuertas (`gate_weight_decay=0.15` en `gate_in.weight` de ARNP-DG y `weight_ih[:2H]` de la GRU). Un único conjunto de hiperparámetros $\mu$P se calibra y bloquea exclusivamente en `validation` de la semilla `909` (compuerta G0) y se evalúa en `test` sobre las cinco semillas inéditas (`101, 211, 307, 401, 503`). Los resultados viven en `reports/phase4_study/` sin alterar los artefactos sellados de Fases 1–3 ni del piloto.

- **Eficiencia paramétrica frente a la GRU (`0,35×–0,53×`):** con $R=16$, ARNP-DG emplea **`8.450`** parámetros en $H=64$ (`0,53×` de los `15.874` de la GRU), **`82.946`** en $H=256$ (`0,39×` de `210.946`) y **`1.118.210`** en $H=1024$ (**`0,35×`** de `3.203.074`, apenas `+4,7%` sobre ARNP sin compuertas con `1.068.034`). El radio espectral inicial permanece fijo en `0,625–0,652` con balance E/I de compuerta exacto (`0,575 / 0,575`) y normas de actualización $\Theta(1)$ en $H=64 \dots 1024$.
- **Batería 4.1 — Memoria resistente a distractores + aprendizaje continuo sin replay ($H=256$, $L \in \{1, 2\}$, 7 condiciones):**
  - **H4a confirmada en lo esencial:** `arnp_dg_1step_owm` eleva `A` base desde `51,25%` (`arnp_ungated_owm`) hasta **`100,0%`** (`+48,75 pp`), adquiere `B` al **`86,09% ± 7,05%`** (`L1`, `+35,00 pp` sobre `head_sgd_owm_dg` en `51,09%`) y **`81,41% ± 10,23%`** (`L2`, `+29,69 pp` sobre `head_sgd_owm_dg` en `51,72%`), retiene **`99,69%–100,0%`** de `A` tras `B` con olvido de `B` de solo **`1,64–3,20 pp`** y alcanza una media CL (4 puntos) de **`92,56% ± 3,81%`** (`L1`) y **`89,90% ± 5,49%`** (`L2`). Supera a `gru_sgd` (`75,90%` / `72,30%`, **`+16,66` / `+17,60 pp`**) y a `gru_replay` (`85,63%` / `72,77%`, **`+6,93 pp`** en `L1` y **`+17,13 pp`** en `L2`, con `+30,78 pp` en adquisición inmediata de `B`) sin buffer episódico y con `0,39×` parámetros.
  - *Matices honestos en $H=256$:* en `L2`, la adquisición inmediata de `B` (`81,41%`) queda `3,6 pp` debajo del umbral `85%` (superado en `L3` con `90,08%` y en $H=1024$ con `93,20%` y `93,75%`); además, el margen de media CL sobre `arnp_dg_no_owm` (`+8,73 pp` en `L1` y `+7,03 pp` en `L2`, ambos con IC 95% $>0$ y reduciendo el olvido de `B` en `−22,11` y `−10,63 pp`) queda ligeramente por debajo de `+10 pp` porque las propias compuertas ya amortiguan parte de la interferencia sobre `A` incluso sin OWM.
- **Parsimonia de `1step` frente a `eprop_in` (H4b):** `arnp_dg_eprop_in_owm - arnp_dg_1step_owm` resulta en **`−1,33 ± 3,83 pp`** (`L1`, `91,23%` vs. `92,56%`) y **`−1,35 ± 2,38 pp`** (`L2`, `88,55%` vs. `89,90%`). Se confirma la suficiencia de `1step` (y se falsa la necesidad de *e-prop* en esta tarea): dado que las compuertas preentrenadas conservan `u_2` al `100%` en $h_{T-1}$ a través de los distractores, la actualización local de 1 paso en $t=T$ basta y evita acumular ruido distractor en las trazas $e_t^{\text{in}}$.
- **Batería 4.2B — Prueba de estrés combinada ancho × horizonte ($H \in \{64, 256, 1024\} \times L \in \{1, 2, 3\}$):**
  - **H4c confirmada en todos los criterios:** en $H=1024$, `arnp_dg_1step_owm` logra **`96,29% ± 3,31%`** (`L1`), **`91,50% ± 7,54%`** (`L2`) y **`95,27% ± 6,02%`** (`L3`) de media CL, con olvido $\le 4,38\text{ pp}$ (`1,25 / 0,70 / 4,38 pp`) y una caída de horizonte $L=1 \to L=3$ de apenas **`−1,02 ± 3,52 pp`** (frente al colapso de `−18,91 pp` en `arnp_ungated_owm` y `−13,87 pp` en `gru_replay`). En $H=1024, L=3$ supera a `arnp_ungated_owm` por **`+43,50 pp`**, a `head_sgd_owm_dg` por **`+20,27 pp`**, a `gru_sgd` por **`+23,69 pp`** y a `gru_replay` (`71,62%`) por **`+23,65 pp`** (**`+39,92 pp`** en adquisición inmediata de `B`) usando **`0,35×` parámetros**. El escalamiento $\mu$P ($H=64 \to 1024$) aporta ganancias pareadas significativas (`IC 95% > 0`) en los tres retardos (`+15,68 pp`, `+14,47 pp`, `+18,57 pp`).
  - *Matiz honesto en $H=64$:* con ancho mínimo y 1 distractor (`H=64, L=1`), `gru_replay` obtiene mayor media CL global (`85,00%` frente a `80,61%` en `arnp_dg_1step_owm`, aunque con menor adquisición inmediata `57,9%` vs. `64,45%` y `1,88×` parámetros), ventaja que se revierte en $H=64, L \in \{2, 3\}$ (`77,03%` vs. `69,94%` y `76,70%` vs. `62,56%`) y en todos los retardos para $H \ge 256$; además, en `H=64, L=3`, `A` base desciende a `91,72%` con mayor dispersión (`±12,32%`), marcando el límite de capacidad de la red más angosta bajo 3 distractores completos.
- **Robustez OOD preservada y mejorada con $H$ (H4d):** la regularización `gate_weight_decay=0.15` evita sobreajuste de compuertas bajo desplazamiento OOD `[0.5, 1.0]`. En $H=1024$, `arnp_dg_1step_owm` alcanza **`91,09% / 80,55% / 89,77%`** en `transfer`, con brecha `ood_gap` de apenas **`−2,11 / −2,81 / −3,98 pp`** (mejorando sobre `−5,47 pp` en Fase 3 y `−17,11 pp` en Fase 2) y ganancias de `+33,36 / +28,36 / +17,27 pp` al escalar de $H=64$ a $1024$.
- **Límites científicos y recursos verificados:** las compuertas y trazas son locales en tiempo (cero BPTT en línea), pero la asignación espacial en $t=T$ mantiene proyección simétrica de 1 paso ($W_{\text{out,eff}}^\top e$), consolidación Cholesky OWM global y `dale_clamp=False`. Las **245 corridas únicas finales en CUDA** (70 en B4.1 + 225 entradas en B4.2B reutilizando 50 corridas canónicas) tardaron **`39,5 min`** (`2.367,5 s`) en RTX 2060 (12 GB) + 8 GB RAM, con pico VRAM de **`200,6 MB`** ($H=1024$, `<1,7%` de 12 GB), pico RAM RSS de **`1.257,3 MB`**, checkpoints compactos (`0,37 / 2,83 / 40,78 MB`) y `reset_loss = reload_loss = 0,0` en 245/245 corridas. Pasaron **110 pruebas unitarias** (cero regresiones sobre las 101 de Fases 1–3) y la **verificación independiente en CPU** aprobó **245/245 corridas**, **735 evaluaciones** y **188.160 predicciones individuales** con SHA-256 exacto, **0 discrepancias ni empates `float32`** (`max_acc_diff = 0,0`, diferencia máxima de pérdida `1,49e-7`, pico RAM `640,9 MB` en `102,3 s`).

Consultar el [informe de Fase 4](reports/phase4_study/INFORME.md), el [protocolo 5](docs/phase4_protocol_v1.md), el [pre-vuelo en semilla 909](reports/phase4_study/preflight.json), la [verificación en CPU](reports/phase4_study/cpu_verification.json) y los gráficos interactivos de [Batería 4.1](reports/phase4_study/battery_4_1/comparison.html) y [Batería 4.2B](reports/phase4_study/battery_4_2b/scaling_horizon.html).

Para reproducir la Fase 4 completa desde la raíz del proyecto:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\preflight_phase4.py --device cuda
.\.venv\Scripts\python.exe scripts\run_phase4_study.py --device cuda --battery all
.\.venv\Scripts\python.exe scripts\verify_phase4_study.py
```

## Fase 3: estudio de escalamiento ($H = 64 \dots 2048$)

La Fase 3 implementa el **protocolo 4 (`arnp-phase3-v1`)** definido en [docs/phase3_protocol_v1.md](docs/phase3_protocol_v1.md) para evaluar si aumentar el ancho recurrente en cinco potencias de dos ($H \in \{64, 128, 256, 512, 1024\}$, más punto *stretch* $H=2048$) mejora la capacidad de aprendizaje continuo sin replay, atenúa la interferencia del recorte de Dale o produce transiciones bruscas. La auditoría de escalamiento detectó seis fallos del régimen legado (incluido un autovector de paridad de Dale que cruza $|\lambda|>1$ desde $H \ge 256$: `0,649 -> 2,581`), resueltos con parametrización $\mu$P retrocompatible (`width_scaling="mup"`, `ei_balanced_timescales=True`, radio espectral fijo en `0,645–0,672`) y proyector OWM exacto por Cholesky `float64` (`3,7×–4,5×` más rápido que `eigh`). Todos los hiperparámetros $\mu$P se bloquean en `validation` de la semilla `909` (compuerta G0) y se evalúan en `test` sobre las cinco semillas inéditas (`101, 211, 307, 401, 503`; 3 semillas `101, 211, 307` en $H=2048$). Los resultados viven en `reports/phase3_study/` sin alterar los artefactos sellados de Fase 2, Fase 1 ni del piloto.

- **Batería 3.1 — Cadena de $K=8$ tareas secuenciales sin replay (`seq_xor8`, $D=20$, $H=64\dots 2048$):**
  - **H3a confirmada en `arnp_rec_owm_nodale` (`dale_clamp=False`):** escalamiento monótono ($\rho = 1,000$) de **65,58% ± 2,89%** (`K85 = 1,0/8` tareas $\ge 85\%$) en $H=64$ a **88,55% ± 1,26%** (`K85 = 6,2/8`, ganancia pareada **+22,98 ± 3,51 pp**, olvido **2,33 pp**) en $H=1024$, alcanzando **93,70% ± 1,42%** (**`K85 = 7,33/8`**, olvido **0,86 pp**) en $H=2048$.
  - **Ventaja sin memoria episódica:** en $H=1024$ supera a `head_sgd_owm` (`59,53%`, **+29,02 pp**, descartando atajo de *random features*), `arnp_no_owm` (`52,64%`, **+35,92 pp**), `gru_sgd` (`55,14%`, **+33,42 pp**) y `gru_replay` (`59,80%`, **+28,75 pp** y `+5,4` tareas $K_{85}$ con buffer fijo de ejemplos vistos e igual presupuesto de pasos). En $H=2048$ amplía la ventaja a **+33,94 pp** sobre `head_sgd_owm` y **+38,59 pp** sobre `gru_sgd`.
- **Ablación `dale_clamp=True` vs. `False` — falsación mecanística de H3b:**
  - Con el recorte duro de Dale (`dale_clamp=True`, `arnp_rec_owm_dale`), la capacidad se estanca (`59,05% -> 65,99%`, `K85 = 0,8/8` en $H=1024$; `74,33%` en $H=2048$) y `dale_interference_final` **se duplica** al escalar $H$ (`1,399 -> 2,807 -> 2,917`, ley de potencia $\beta = -0,251, R^2 = 0,963$).
  - Causa física aislada: la cota superior nunca se alcanza (`hit_upper < 0,001%`), pero el **`37,4%`** de los pesos recurrentes óptimos bajo OWM cruzan la barrera de signo `min=0`; rectificarlos con signo fijo sobre activaciones no negativas $h_A \ge 0$ introduce un sesgo coherente que rompe la ortogonalidad de $P_{\text{rec}}$. Al retirar ese recorte (`dale_clamp=False`), la interferencia cae **14,9×** (`0,262 -> 0,189 -> 0,182`, $\beta = +0,124, R^2 = 0,952$), ganando **+22,57 pp** en Batería 3.1 y **+26,88 pp** en Tarea B (**+15,35 pp** en media CL) en Batería 3.2.
- **Batería 3.2 — Comparación temporal de alta dimensión (`dmatch_delay0`, $d=8$ bits, $D=16$, $N=4096, B=32$) y veredicto honesto de H3c:**
  - `arnp_full_owm_nodale` escala en Tarea B (`dmatch_23`) de **61,80% ± 8,79%** ($H=64$) a **93,13% ± 10,53%** ($H=1024$, ganancia pareada **+31,33 ± 19,25 pp**, **+43,28 pp** sobre `head_sgd_owm` en `49,84%`) y logra **95,74% ± 5,20%** de media CL, superando a `gru_sgd` (`74,69%`, **+21,05 pp**), a `arnp_full_owm_dale` (`80,39%`, **+15,35 pp**) y liderando frente a `gru_replay` (`93,54%` de media CL y **+18,98 pp** en adquisición inmediata) sin memoria episódica externa.
  - **Escalamiento log-lineal suave, no emergencia:** el mayor salto por duplicación (`64 -> 128`, `+14,06 pp`, `44,9%` de la ganancia total) queda por debajo de los umbrales preregistrados de transición brusca (`60%` / `20 pp`), y el modelo lineal en $\log_2 H$ vence al logístico en BIC (`−109,11` vs. `−106,91` en Tarea B; `−145,38` vs. `−142,69` en media CL). No se declara emergencia.
- **Recuperación de transferencia OOD (H3d):** escalar $H$ en `nodale` revierte gran parte de la caída OOD `[0.5, 1.0]` observada bajo OWM en Fase 2: **+23,07 pp** en Batería 3.1 (`61,90% -> 84,97%` en $1024$; `87,08%` en $2048$) y **+32,27 pp** en Batería 3.2 (`55,39% -> 87,66%` en $1024$, reduciendo la brecha `source - transfer` de OWM a solo **−5,47 pp** frente a `−17,11 pp` en Fase 2 a $H=64$).
- **Límite arquitectónico y alcance medidos:** en la calibración de semilla `909`, la variante con 1 distractor activo de amplitud completa sobre 8 bits (`dmatch_delay1`) marcó una frontera clara entre arquitecturas: la `GRU` con compuertas preentrenó al `98,4%–100%` en todos los anchos, mientras ARNP sin compuertas quedó en `46,1%`. Al igual que en Fase 2, la plasticidad emplea proyección simétrica de 1 paso ($W_{\text{out,eff}}^\top e$) y OWM exacto como validación controlada.
- **Recursos reales medidos y verificación independiente:** las **312 corridas finales en CUDA** (162 en Batería 3.1 + 150 en Batería 3.2) tardaron **35,0 min** (`2.099,9 s`) en RTX 2060 (12 GB) + 8 GB RAM, con pico VRAM de **`199,3 MB`** ($H=1024$) / **`599,5 MB`** ($H=2048$), pico RAM RSS de **`1.726,6 MB`**, checkpoints compactos (`40,5 MB` en $H=1024$, `160,8 MB` en $H=2048$) y `reset_loss = reload_loss = 0,0` en 312/312 corridas. Pasaron **101 pruebas unitarias** (cero regresiones sobre las 89 de Fase 1–2) y la verificación independiente en CPU aprobó **312/312 corridas**, **3.042 evaluaciones** y **778.752 predicciones** (SHA-256 exacto, pérdida máxima `2,68e-7`, 1 solo empate `float32` con margen `3,73e-9`, pico RAM `1.140,4 MB` en `310,3 s`).

Consultar el [informe de Fase 3](reports/phase3_study/INFORME.md), el [protocolo 4](docs/phase3_protocol_v1.md), el [pre-vuelo en semilla 909](reports/phase3_study/preflight.json), la [verificación en CPU](reports/phase3_study/cpu_verification.json) y los gráficos de escalamiento de [Batería 3.1](reports/phase3_study/battery_3_1/scaling.html) y [Batería 3.2](reports/phase3_study/battery_3_2/scaling.html).

Para reproducir la Fase 3 completa desde la raíz del proyecto:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\preflight_phase3.py --device cuda
.\.venv\Scripts\python.exe scripts\run_phase3_study.py --device cuda --battery all
.\.venv\Scripts\python.exe scripts\verify_phase3_study.py
```

## Fase 2: plasticidad local de 1 paso y consolidación ortogonal (OWM)

La Fase 2 implementa el **protocolo 3 (`arnp-phase2-v1`)** definido en [docs/phase2_protocol_v1.md](docs/phase2_protocol_v1.md) para atacar los dos problemas diagnosticados en la Fase 1: encontrar una tarea que el control de salida (`head_sgd`) no pueda resolver y reducir el olvido catastrófico sin memoria episódica externa. Todos los hiperparámetros se seleccionan y bloquean únicamente con validación en la semilla `909`, y las evaluaciones finales se miden en `test` (256 consultas por regla/contexto) sobre cinco semillas inéditas (`101, 211, 307, 401, 503`). Los resultados de Fase 2 se guardan por separado en `reports/phase2_study/` sin modificar los artefactos sellados de Fase 1 ni del piloto.

- **Batería 2.1 — Olvido en la tarea estática de Fase 1 (`bit0 -> bit1 -> bit0`, $N=64, B=1$):**
  - La consolidación por proyección ortogonal (OWM normalizada por tarea con vector aumentado `[h_T, 1]` de `65×65` para proteger también el bias) resuelve el olvido del 55,47% de Fase 1 sin replay: **`arnp_owm`** obtiene **96,80% ± 6,10%** en `bit1`, conserva **100,00%** en `bit0` tras `bit1` (vs. 47,89% sin OWM y 46,95% en `gru60_sgd`) y mantiene **96,64% ± 6,25%** en `bit1` tras reaprender `bit0` (**olvido de 0,16 pp** frente a 42,97 pp en `arnp_no_owm` y 48,67 pp en `gru60_sgd`).
  - Media de aprendizaje continuo (4 puntos): **`arnp_owm` 98,36%** y `head_sgd_owm` **97,09%**, frente a **`gru60_replay` 80,47%** (buffer fijo de ejemplos vistos en `pretrain`/`support` con igual presupuesto de 64 pasos) y `gru60_sgd` **74,57%**.
- **Batería 2.2 — Comparación temporal cruzada (`match_01 -> match_23 -> match_01`, `d4_3cue`, $N=4096, B=32$, 128 actualizaciones):**
  - **Control de salida derrotado:** `head_sgd` (**50,16% ± 3,83%**) y `head_sgd_owm` (**49,22% ± 3,55%**) permanecen en azar puro sobre `match_23`.
  - **Sinergia entrada + recurrencia:** las ablaciones aisladas confirman que ni la plasticidad de entrada sola (`arnp_in_only`: **50,78% ± 1,46%**) ni la plasticidad recurrente sola sin OWM (`arnp_rec_only`: **64,45% ± 9,52%**, por debajo del umbral de 85%) bastan por sí solas; al combinarse mediante la misma proyección local de 1 paso, **`arnp_full_no_owm`** salta a **99,06% ± 2,10%** y **`arnp_full_owm`** (OWM en 3 capas: `65×65`, `64×64`, `13×13`) a **96,17% ± 4,59%** (**+46,95 pp** sobre `head_sgd_owm`).
  - **Comparación contra GRU y GRU + replay:** `gru60_sgd` alcanza 100% en `match_23` pero sufre un olvido de **48,05 pp** (`match_01` cae a 50,78% y `match_23` final a 51,95%, media CL **74,26%**). En cambio, **`arnp_full_owm`** reduce el olvido de `match_23` a **6,72 ± 10,95 pp** (`match_23` final **89,45%**, `match_01` tras `match_23` **78,91%**) y obtiene la mayor media CL del estudio (**91,13% ± 6,03%**), comparable a **`gru60_replay` (90,66% ± 1,79%**, con buffer fijo de 512 ejemplos vistos y 64,69% de adquisición inmediata tras `support`) sin almacenar ni repetir ejemplos pasados.
- **Límites medidos en Fase 2:**
  - *Validación controlada, no plausibilidad biológica estricta:* la regla de 3 factores usa proyección simétrica de 1 paso ($W_{\text{out,eff}}^\top e$ en el paso final, sin BPTT multi-paso) y proyectores OWM como paso controlado antes de explorar reglas locales asimétricas o compuertas biológicas en fases futuras.
  - *Interferencia residual por restricción de Dale:* en Batería 2.2, el recorte de signo en $W_{\text{rec}}$ rompe parcialmente la ortogonalidad de $P_{\text{rec}}$ (`recurrent_dale_interference` = `0,814 / 0,850` en `arnp_full_owm`), explicando que `match_01` tras `match_23` quede en **78,91% ± 15,85%** (63% en semillas 101 y 307 frente a 93%–96% en 211 y 401).
  - *Caída en transferencia OOD:* al proyectar las actualizaciones al subespacio ortogonal del contexto fuente, OWM reduce la precisión bajo desplazamiento OOD `[0.5, 1.0]` (de 95,78% a **77,97%** en Batería 2.1 y de 89,38% a **72,27%** en Batería 2.2).

Pasaron **89 pruebas unitarias** y una verificación independiente en CPU reprodujo exactamente las **70 corridas finales** (30 de Batería 2.1 + 40 de Batería 2.2), **1.260 evaluaciones** y todas las ramas de borrado (`reset_loss = reload_loss = 0,0`). Consultar el [informe de Fase 2](reports/phase2_study/INFORME.md), el [pre-vuelo en semilla 909](reports/phase2_study/preflight.json), la [verificación en CPU](reports/phase2_study/cpu_verification.json) y las curvas de [Batería 2.1](reports/phase2_study/battery_2_1/curves.html) y [Batería 2.2](reports/phase2_study/battery_2_2/curves.html).

Para reproducir la Fase 2 completa desde la raíz del proyecto:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\preflight_phase2.py --device cuda
.\.venv\Scripts\python.exe scripts\run_phase2_study.py --device cuda --battery all
.\.venv\Scripts\python.exe scripts\verify_phase2_study.py
```

## Fase 1: auditoría y validación corregida

La implementación actual usa el **protocolo 2**. Separa reiniciar actividad, guardar/cargar todas las conexiones y borrar conexiones rápidas. Incluye una señal de regla común a todos los modelos, un control de salida SGD equivalente a la regla local y una GRU que aprende durante el uso a través de la presentación completa. El panel diferencia resultados finales, corridas de desarrollo y el piloto histórico.

El [protocolo aprobado](docs/phase1_protocol_v2.md) define nueve ajustes pequeños usando sólo validación y 30 corridas finales: seis condiciones, cinco semillas nuevas, sin redes mayores a 64 unidades. El [diagnóstico original](reports/audit_phase1/INFORME.md) y el [plan aprobado](reports/audit_phase1/PLAN.md) explican las correcciones. Los resultados nuevos se guardan en `reports/phase1_study/`, sin mezclarse con el piloto.

**Resultado real:** ARNP alcanzó 99,92% de precisión media y conservó sus respuestas al reiniciar y recargar; su control que cambia sólo la salida logró lo mismo. Las GRU alcanzaron 100%. Tras aprender otra regla, ARNP cayó a 55,47% sobre la nueva: persiste el olvido. No se demostró una ventaja de su plasticidad recurrente. Pasaron 76 pruebas y una verificación independiente reprodujo las 540 evaluaciones finales en CPU. Consultar el [informe sencillo](reports/phase1_study/INFORME.md), las [curvas reales](reports/phase1_study/curves.html) y las [mediciones por semilla](reports/phase1_study/summary.csv).

Para iniciar el panel y entrar desde el navegador:

```powershell
.\scripts\run_app.ps1
```

Abrir [http://127.0.0.1:8501](http://127.0.0.1:8501). Mantener abierta la terminal que sirve Streamlit. Iniciar el servidor no inicia entrenamientos.

Para ejecutar o continuar **sólo el estudio pequeño aprobado**, con las dependencias existentes:

```powershell
.\.venv\Scripts\python.exe scripts\run_phase1_study.py --device cuda
.\.venv\Scripts\python.exe scripts\verify_phase1_study.py
```

El manifiesto impide reutilizar resultados con otro código o configuración. El checkpoint incluye el registro de métricas y permite reconstruir archivos después de una interrupción. Pausar/detener se aplica entre ejemplos, y detener una corrida del estudio también detiene la secuencia automática.

## Resultado histórico del piloto — protocolo 1

Se completaron 27 corridas pequeñas en la RTX 2060 con CUDA y pasaron 62 pruebas automatizadas, incluidas tres comprobaciones de interfaz que además se repitieron por separado. En tres semillas, la precisión de la red plástica sobre una regla nueva pasó de 51,04 % a 90,36 % con conexiones rápidas conservadas. Después de consolidar el 50 % y borrarlas volvió a 51,04 %: esta configuración **no demostró retención útil duradera**. La transferencia media fue 46,88 %, sin una mejora convincente respecto a su referencia de 46,35 %.

El [informe breve](reports/brief_report.md) explica estos resultados negativos y las siguientes hipótesis. El [informe completo](reports/initial_report.md), las [curvas interactivas sin conexión](reports/curves.html), las [métricas por corrida](reports/summary.csv) y los [resultados de escalabilidad](reports/scalability.json) conservan los datos reales. Una [verificación independiente](reports/verification.json) comprobó hashes y reprodujo exactamente en CPU las precisiones de los 27 checkpoints de retención. La comparación inicial tiene diferencias de tasas, buffers y cómputo; no demuestra superioridad sobre la GRU.

## Alcance de la primera versión

- Red recurrente con unidades excitatorias e inhibitorias, restricción de signo presináptico, constantes temporales heterogéneas, memoria lenta y adaptación neuronal.
- Cambios plásticos rápidos separados de parámetros estables, trazas de elegibilidad, modulación de actualizaciones y consolidación explícita.
- Aprendizaje supervisado de reglas binarias a partir de ejemplos, presentación con demora y cambio de regla durante una secuencia de fases.
- Evaluación sin actualizaciones sobre ejemplos reservados; retención después de borrar estados temporales y conexiones rápidas; transferencia a un contexto visual/vectorial reservado.
- Comparación con una GRU congelada durante la adaptación, con la arquitectura sin plasticidad y con una GRU que actualiza parámetros convencionalmente.
- Ablaciones de recurrencia, inhibición, modulación y consolidación; registro de diferencias de parámetros, tiempos y oportunidades de aprendizaje.
- Panel con controles de ejecución, curvas, actividad neuronal, conexiones, recursos y checkpoints.

La transferencia de este MVP cambia características irrelevantes de contexto a rangos no vistos, manteniendo accesibles las coordenadas semánticas canónicas de la regla. Los valores de contexto fuente están entre −0,25 y 0,25; en transferencia, entre 0,5 y 1. Por ello mide robustez a un desplazamiento de distribución de contexto controlado. No demuestra descubrimiento autónomo de una codificación de símbolos ni transferencia abstracta independiente de la representación.

## Instalación en Windows 11

Se recomienda Python 3.11 de [python.org](https://www.python.org/downloads/windows/) y un controlador NVIDIA funcional. El instalador admite Python 3.10–3.13, crea `.venv` dentro del proyecto, instala las dependencias y ejecuta pruebas. No cambia Python global ni instala un controlador. Para identificar una instalación de Python que no esté en `PATH`, se puede pasar `-PythonPath`.

Desde PowerShell, en la carpeta del proyecto:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_windows.ps1
.\scripts\run_app.ps1
```

La selección `Auto` consulta `nvidia-smi`: con una GPU NVIDIA instala PyTorch con CUDA 12.8 y verifica una operación real en GPU; sin ella instala la variante CPU. El panel informa el dispositivo efectivo. Para seleccionar explícitamente:

```powershell
.\scripts\install_windows.ps1 -Device Cuda
.\scripts\install_windows.ps1 -Device Cpu
.\scripts\install_windows.ps1 -PythonPath C:\Python311\python.exe
```

PyTorch está fijado a 2.9.1. La combinación con CUDA 12.8 está publicada para Windows en las [instrucciones oficiales de PyTorch](https://pytorch.org/get-started/previous-versions/). Se instala solamente `torch`; no se necesitan `torchvision`, `torchaudio`, modelos de lenguaje ni datasets externos. CUDA requiere un controlador compatible; si la prueba falla, el instalador informa el error. `-SkipTests` permite omitir las pruebas durante una reinstalación deliberada.

El panel se sirve en `http://127.0.0.1:8501`. `run_app.ps1 -Port 8502` cambia el puerto. La primera instalación de dependencias CUDA puede descargar varios GB; no inicia entrenamientos.

## Reproducción del piloto histórico

El código original del piloto se conserva en `reports/pilot_v1_source/`. Su script siguiente corresponde al protocolo anterior; no es el estudio de Fase 1. Ejecutarlo sobre el código modificado rechaza la procedencia incompatible. Para reproducirlo desde cero se debe usar una copia separada de ese código, conservando los resultados originales:

```powershell
.\.venv\Scripts\python.exe scripts\run_initial_experiments.py
```

Ejecuta las pruebas, verifica el dispositivo, registra las dependencias en `requirements-lock-cuda.txt` y corre secuencialmente 24 corridas (tres semillas por cuatro modelos y cuatro ablaciones), tres controles con demora de cuatro pasos y una prueba breve de escalabilidad de 64/96/128 unidades. Los tres controles de demora comparan la red plástica, la GRU con parámetros aproximados y la red sin recurrencia. Es una comprobación acotada de memoria diferida con una semilla, no un estudio completo de memoria de trabajo. El script genera el informe al terminar, preserva huellas del código y no reutiliza resultados de una versión diferente. El nombre del archivo de dependencias no certifica uso de GPU: `reports/environment.json` y los metadatos guardan el dispositivo efectivo. `--device cpu` permite repetir el protocolo en CPU.

No es necesario activar el entorno; estos comandos usan su intérprete directamente:

```powershell
.\.venv\Scripts\python.exe -m arnp.cli doctor
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m arnp.cli train --model plastic --steps 80 --hidden-size 64 --seed 7 --device auto
.\.venv\Scripts\python.exe -m arnp.cli suite --seeds 7 19 31 --steps 80
.\.venv\Scripts\python.exe -m arnp.cli scalability --sizes 64 96 128 --steps 5
.\.venv\Scripts\python.exe -m arnp.cli report --root runs
```

Para repetir una configuración exportada en una corrida nueva, usá `train --config RUTA\config.json`.
Para comprobar el modelo de la primera consolidación, sin entrenamiento ni cambios de pesos:

```powershell
.\.venv\Scripts\python.exe -m arnp.cli evaluate --checkpoint runs\IDENTIFICADOR\checkpoint-retained.pt --rule bit1 --context transfer --seed 1007
```

El panel también carga y evalúa estos checkpoints locales con un botón explícito. El checkpoint final incluye los efectos del segundo aprendizaje; `checkpoint-retained.pt` conserva la primera consolidación.

`doctor` informa el hardware efectivo y prueba una multiplicación CUDA si está disponible. `train` ejecuta un modelo; `suite` genera comparadores y ablaciones; `scalability` hace ejecuciones breves para medir recursos; `report` agrega resultados guardados en `reports/initial_report.md`, `reports/curves.html` y `reports/summary.csv`. La configuración predeterminada entrena la regla `bit0` durante 80 lotes de 32 ejemplos, adapta a `bit1` con 48 ejemplos y vuelve a presentar 48 ejemplos nuevos de la regla fuente para medir interferencia.

Para reproducir una ejecución se debe conservar su configuración, semilla, versiones, métricas y checkpoint. `python -m pip freeze` desde el entorno permite guardar las versiones completas de dependencias. Dos dispositivos o versiones de CUDA pueden producir pequeñas diferencias numéricas. El protocolo, sus controles y sus límites están detallados en [docs/protocol.md](docs/protocol.md).

Las ejecuciones se guardan en `runs/`. Esa carpeta y los checkpoints se excluyen de Git para evitar publicar archivos grandes o resultados locales por accidente. El informe de resultados iniciales se genera a partir de las ejecuciones completadas; no se deben interpretar ejecuciones incompletas como resultados finales. La monitorización usa validación y las métricas finales se calculan sobre consultas de prueba reservadas; no se ajustan conexiones durante ninguna de ellas. El checkpoint final corresponde al final de la secuencia; `evaluation.json` conserva las consultas de la primera consolidación.

## Panel local

1. Seleccionar dispositivo, tamaño, semilla y presupuesto pequeño.
2. Iniciar el experimento y observar pérdida, precisión y recursos.
3. Pausar o detener entre pasos de entrenamiento; reanudar desde el último estado guardado cuando corresponda.
4. Revisar métricas de aprendizaje, retención y transferencia junto a actividad y diferencias de conexiones.
5. Comparar las ejecuciones guardadas y exportar métricas/configuración.

La pausa es cooperativa: se aplica al terminar el paso en curso. Un checkpoint conserva pesos estables, conexiones rápidas, conexiones consolidadas, optimizador, progreso y estado reproducible necesario para continuar. Reiniciar el estado temporal de una evaluación es una operación distinta de reanudar entrenamiento.

También se puede reanudar desde terminal una ejecución interrumpida con su identificador original:

```powershell
.\.venv\Scripts\python.exe -m arnp.cli train --run-id IDENTIFICADOR --resume
```

## Organización modular

```text
app.py                 Panel Streamlit local
src/arnp/
  models.py            Dinámica neuronal y modelos de comparación
  tasks.py             Generadores sintéticos y separaciones de datos
  config.py            Configuración serializable de experimentos
  runner.py            Protocolo histórico, evaluación y carga compatible
  study_runner.py      Protocolos 2, 3, 4 y 5, checkpoints recuperables, OWM/replay y compuertas dendríticas
  study_reporting.py   Curvas por semilla y contrastes pareados (Fase 1)
  phase2_diagnostics.py Oráculo lineal, espectro de covarianza y selectividad OWM (pre-vuelo Fase 2)
  phase2_reporting.py  Agregación, contrastes pareados y curvas de Fase 2 (Baterías 2.1 y 2.2)
  phase3_diagnostics.py Compuerta G0 μP, radio espectral y benchmark de hardware hasta H=2048
  phase3_reporting.py  Agregación, leyes de potencia, test AIC/BIC y gráficos SVG de Fase 3
  phase4_diagnostics.py Estabilidad μP con compuertas dendríticas, selectividad P_in y pre-vuelo Fase 4
  phase4_reporting.py  Agregación por ancho/horizonte, eficiencia paramétrica y gráficos SVG de Fase 4
  study_ui.py          Explicaciones y comparación de Fase 1
  control.py           Inicio, pausa, parada, reanudación y recursos
  cli.py               Entrada para experimentos reproducibles
  reporting.py         Agregación de métricas e informes
tests/                 Pruebas de mecanismos, datos, persistencia y Fases 2, 3 y 4 (110 pruebas)
scripts/               Instalación, apertura, pre-vuelo y estudios Fase 1 / Fase 2 / Fase 3 / Fase 4
docs/architecture.md   Mecanismos y decisiones de diseño
docs/phase1_protocol_v2.md Protocolo sellado de Fase 1
docs/phase2_protocol_v1.md Protocolo de Fase 2 (proyección de 1 paso y OWM)
docs/phase3_protocol_v1.md Protocolo de Fase 3 (escalamiento μP y Cholesky OWM)
docs/phase4_protocol_v1.md Protocolo de Fase 4 (compuertas dendríticas R=16, e-prop y OWM desacoplado)
docs/protocol.md       Protocolo histórico y criterios de interpretación
runs/                  Artefactos locales de cada ejecución
```

## Recursos, seguridad y publicación

La referencia de hardware es Windows 11, Ryzen 5 5600G, 8 GB de RAM y RTX 2060 de 12 GB. La disponibilidad y capacidad reales se consultan al ejecutar, sin asumir que coinciden con esa descripción. Se generan lotes pequeños bajo demanda; no se conserva un dataset completo en RAM. Conviene cerrar otras aplicaciones y comenzar con 64 unidades. Las matrices recurrentes y sus trazas crecen aproximadamente con el cuadrado del número de unidades; un tamaño mayor también aumenta el coste de los comparadores. Las mediciones de escalabilidad son empíricas y no garantizan que cualquier configuración futura quepa en memoria.

Se utiliza exclusivamente información sintética local. No se incorpora contenido de otros usuarios, no se ejecuta código producido por una red y no se conecta el panel a servicios externos. Cargar un checkpoint exige confiar en su procedencia; el cargador usa la modalidad restringida de PyTorch. El panel escucha solamente en la interfaz local.

Este repositorio se publica bajo licencia MIT; ver [LICENSE](LICENSE). Los artefactos locales pesados (`runs/` y `*.pt`) permanecen excluidos de Git para mantener el historial liviano y trazable.

## Límites científicos

Una conexión que cambia no demuestra por sí misma aprendizaje útil. Una mejora en ejemplos utilizados para actualizar no demuestra generalización. Retener una regla después de un reinicio temporal no demuestra memoria ilimitada. Una mejora en este entorno pequeño no demuestra superioridad sobre arquitecturas convencionales.

La regla local de salida utiliza etiquetas de ejemplos de soporte y errores supervisados. La señal moduladora y el instante de consolidación están definidos por el experimentador. No son una simulación literal de neurotransmisores ni un mecanismo biológico validado. La primera versión permite falsar hipótesis sencillas y localizar resultados negativos antes de añadir complejidad.
