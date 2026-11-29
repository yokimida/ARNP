# ARNP — prototipo experimental de plasticidad neuronal

ARNP es un laboratorio local en Python/PyTorch y Streamlit para comprobar si cambios sinápticos durante el uso contribuyen al aprendizaje, a su retención y a la transferencia entre contextos sintéticos. Comienza con 64 unidades recurrentes y permite estudiar tamaños pequeños antes de escalar.

Es un prototipo científico, no una simulación de un cerebro ni una demostración de AGI. Las curvas proceden de ejecuciones de tareas sintéticas reales; que los datos sean sintéticos no significa que las métricas estén inventadas. No se incluyen curvas demostrativas como resultados experimentales.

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
  study_runner.py      Protocolo 2 y checkpoints con registros recuperables
  study_reporting.py   Curvas por semilla y contrastes pareados
  study_ui.py          Explicaciones y comparación de Fase 1
  control.py           Inicio, pausa, parada, reanudación y recursos
  cli.py               Entrada para experimentos reproducibles
  reporting.py         Agregación de métricas e informes
tests/                 Pruebas de mecanismos, datos y persistencia
scripts/               Instalación y apertura en Windows
docs/architecture.md   Mecanismos y decisiones de diseño
docs/protocol.md       Protocolo y criterios de interpretación
runs/                  Artefactos locales de cada ejecución
```

## Recursos, seguridad y publicación

La referencia de hardware es Windows 11, Ryzen 5 5600G, 8 GB de RAM y RTX 2060 de 12 GB. La disponibilidad y capacidad reales se consultan al ejecutar, sin asumir que coinciden con esa descripción. Se generan lotes pequeños bajo demanda; no se conserva un dataset completo en RAM. Conviene cerrar otras aplicaciones y comenzar con 64 unidades. Las matrices recurrentes y sus trazas crecen aproximadamente con el cuadrado del número de unidades; un tamaño mayor también aumenta el coste de los comparadores. Las mediciones de escalabilidad son empíricas y no garantizan que cualquier configuración futura quepa en memoria.

Se utiliza exclusivamente información sintética local. No se incorpora contenido de otros usuarios, no se ejecuta código producido por una red y no se conecta el panel a servicios externos. Cargar un checkpoint exige confiar en su procedencia; el cargador usa la modalidad restringida de PyTorch. El panel escucha solamente en la interfaz local.

El código está organizado para una futura publicación en GitHub. La elección de licencia queda pendiente de su titular; esta entrega no concede una licencia open source por defecto. Antes de publicar, elegir una licencia, revisar los archivos incluidos y adjuntar resultados que conserven su procedencia experimental.

## Límites científicos

Una conexión que cambia no demuestra por sí misma aprendizaje útil. Una mejora en ejemplos utilizados para actualizar no demuestra generalización. Retener una regla después de un reinicio temporal no demuestra memoria ilimitada. Una mejora en este entorno pequeño no demuestra superioridad sobre arquitecturas convencionales.

La regla local de salida utiliza etiquetas de ejemplos de soporte y errores supervisados. La señal moduladora y el instante de consolidación están definidos por el experimentador. No son una simulación literal de neurotransmisores ni un mecanismo biológico validado. La primera versión permite falsar hipótesis sencillas y localizar resultados negativos antes de añadir complejidad.
