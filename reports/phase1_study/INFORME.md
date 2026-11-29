# ARNP — resultados de la Fase 1

Se completaron las correcciones aprobadas, nueve ajustes pequeños usando sólo validación y 30 corridas finales en CUDA: seis condiciones y cinco semillas nuevas. No se descargaron modelos ni se aumentó la arquitectura por encima de 64 unidades. **Este ensayo demuestra aprendizaje y conservación al guardar/cargar, pero no una ventaja de la plasticidad recurrente de ARNP ni una solución al olvido.**

## Qué funciona realmente

Las conexiones cambian con los ejemplos y esas modificaciones pueden mejorar las respuestas. En ARNP completo, la precisión media de la regla nueva pasó de **51,33% a 99,92%** después de 64 ejemplos. El control sin aprendizaje durante el uso quedó en 51,33%. Las cinco semillas de ARNP superaron el criterio de aprendizaje de validación.

Reiniciar sólo la actividad y guardar/cargar el modelo completo no cambiaron ninguna predicción de la regla nueva. Consolidar conservando el resto de las conexiones rápidas también mantuvo la precisión. Esto demuestra persistencia en archivos y separación respecto al estado temporal, para esta tarea y estos checkpoints. No significa que el conocimiento esté protegido frente a aprendizajes posteriores.

La recurrencia, las poblaciones excitatorias/inhibitorias, las distintas constantes temporales, la adaptación y la puerta de plasticidad siguen presentes y tienen comprobaciones pequeñas. Su presencia en el código no demuestra que todas sean necesarias ni que aporten una ventaja. En particular, las trazas se reinician entre ejemplos: no se ensayó aquí un flujo temporal continuo.

## Qué muestra la comparación

Medias de cinco semillas; precisión de test con las conexiones aprendidas conservadas:

- **ARNP completo:** regla nueva 99,92%; contexto desconocido 95,70%.
- **ARNP que cambia sólo la salida:** 99,92% y 95,70%.
- **Mismo núcleo con salida actualizada convencionalmente:** 99,92% y 95,70%.
- **ARNP sin aprendizaje durante el uso:** 51,33% y 49,45%.
- **GRU de 34 unidades:** 100% y 100%.
- **GRU de 60 unidades:** 100% y 100%.

Las tres condiciones de salida coinciden en precisión de adquisición y transferencia en cada semilla. La prueba numérica confirma que, sobre las mismas características fijas, la regla local de salida equivale a un paso convencional de descenso del error supervisado. Retirar las actualizaciones recurrentes no redujo estas precisiones. Tras la tarea posterior, ARNP completo perdió un ejemplo adicional respecto al control de salida en una semilla: una diferencia media de 0,08 puntos porcentuales. **No hay evidencia de una contribución útil de la plasticidad recurrente en este ensayo.** Esto no demuestra que sea inútil en otras tareas.

Los cinco métodos que actualizan conexiones confirmaron el umbral de validación tras una media de 38,4 experiencias. ARNP y los controles de salida variaron entre 24 y 56; las GRU entre 32 y 40. El umbral exige tres controles consecutivos mayores al 80%, separados por ocho ejemplos; se informa el momento de confirmación. El modelo sin actualizaciones no lo alcanzó. Estos datos no muestran una ventaja media de eficiencia de experiencias para ARNP.

La dispersión también importa: la precisión de ARNP tras recargar fue 99,92% ± 0,17 puntos porcentuales de desviación muestral. Su transferencia fue 95,70% ± 6,69 puntos, con una semilla en 84,77%. Las GRU alcanzaron 100% en las cinco semillas de este entorno pequeño. No se hizo una afirmación estadística de superioridad general.

## El problema que sigue sin resolverse

ARNP comenzó con 100% en la regla anterior. Al aprender la nueva, aquella cayó a **47,11%**. Tras volver a aprender la anterior, conservó sólo **55,47%** en la nueva: perdió **44,45 puntos porcentuales** respecto a su mejor resultado. Las GRU también olvidaron fuertemente: terminaron en 51,33% sobre la regla nueva. Los controles de salida terminaron en 55,55%.

La señal de tarea elimina la contradicción de etiquetas del piloto, pero no evita la interferencia. Copiar cambios a otro almacén no protege por sí solo la función aprendida frente a actualizaciones posteriores. No se implementó todavía una selección de qué conexiones proteger ni una recuperación de experiencias anteriores.

La transferencia aquí sólo cambia variables irrelevantes del contexto, manteniendo los bits y la señal de regla en coordenadas conocidas. Se midió una mejora real ante ese cambio de contexto; **no se demostró transferencia de principios abstractos a símbolos inéditos**.

## Por qué había azar y ceros en el piloto

El protocolo anterior copiaba el 50% de los cambios y borraba el resto antes de llamar «retención» al resultado. Además usaba una tasa menor y comparadores sin un ajuste equivalente. Confundía guardar conexiones con proteger habilidades y medía reglas contradictorias sin identificador de tarea. Los ceros del comparador convencional describían matrices rápidas que ese modelo no utilizaba, aunque sus parámetros sí cambiaban.

Ahora las pruebas están separadas y se miden cambios convencionales, locales y consolidados, incluidos los sesgos. Cero significa un cambio medido igual a cero; vacío significa que la medida no aplica o que todavía no se ejecutó. Se corrigieron las capturas de actividad desactualizadas y la pérdida de registros tras una interrupción.

Las ramas del nuevo ensayo confirman que borrar tiene efectos propios. En ARNP completo, copiar 0%, 50% o 100% y después borrar lo restante produjo, respectivamente, **51,33%, 90,31% y 99,92%** en la regla nueva. Sin borrar, las tres copias mantuvieron 99,92%. El resultado del 50% es mejor que en el piloto porque cambiaron el protocolo y la tasa; por eso ambos estudios se conservan separados. Copiar el 100% es una comprobación de integridad, no prueba de consolidación selectiva.

## Recursos, comprobaciones y límites

Cada corrida usó 80 lotes de 32 ejemplos iniciales, 64 ejemplos de la regla nueva y 64 de la regla posterior. Las consultas finales fueron 256 por regla/contexto. Se eligieron tasas únicamente con validación en la semilla 909 y luego se fijaron para las semillas finales 101, 211, 307, 401 y 503. Las tasas elegidas fueron 0,48 para la familia de salida y 0,03 para cada GRU.

ARNP64 tiene 5.058 parámetros base y hasta 8.452 valores adicionales rápidos/consolidados. GRU34 tiene 4.966 parámetros y GRU60 tiene 13.442. Contar dos almacenes de una conexión no equivale a dos grados de libertad independientes. Se igualaron datos y oportunidades, pero no operaciones de cómputo ni todas las memorias auxiliares.

Las 30 corridas finales sumaron **280 segundos**, de los cuales aproximadamente 45 correspondieron al entrenamiento y las actualizaciones durante el uso. El resto incluye evaluación, guardado frecuente y coordinación. El tiempo medio total por corrida fue 10,49 s para ARNP completo, 9,93 s para salida local, 9,41 s para salida convencional, 9,70 s para el control congelado, 7,96 s para GRU34 y 8,51 s para GRU60. Estas diferencias no son un ranking de rendimiento industrial: comparten proceso, cachés y un protocolo dominado por entrada/salida.

El mayor uso de RAM del proceso muestreado entre episodios fue **1.198 MiB** y el máximo de VRAM asignada por PyTorch fue **71,02 MiB**. Esta última cifra excluye parte del contexto/controlador y no representa toda la VRAM ocupada que muestra Windows. Se usaron dos hilos de CPU y controles de margen de RAM/VRAM. No se ejecutó un nuevo escalado.

La verificación independiente en CPU reprodujo las **540 evaluaciones finales**, incluidas las predicciones de cada ejemplo, y todas las ramas de borrado. Comprobó hashes de checkpoints, separación de identificadores entre conjuntos y que evaluar no cambia pesos. Las pérdidas coincidieron con tolerancia de 0,00001. Las pruebas automatizadas y su resultado se conservan en `pytest.xml`; incluyen pausa, parada, reanudación, recarga desde el panel, recuperación de registros y equivalencia del control de salida.

## Siguiente hipótesis propuesta

El próximo ensayo debería comprobar si una regla de escritura dependiente de la tarea o un mecanismo pequeño de protección de conexiones reduce el olvido. El control convencional debe recibir la misma señal y el mismo presupuesto; un control con repetición de experiencias debería gastar igual cantidad de ejemplos y actualizaciones. Antes de añadirlo, conviene formular su predicción y criterio de fracaso. No se ejecutó ese ensayo ni la batería ampliada de ablaciones de inhibición, modulación o escalas temporales.

No hay motivo experimental para aumentar todavía el tamaño de ARNP. La prioridad es resolver el olvido y encontrar una tarea donde un mecanismo específico aporte una diferencia reproducible respecto a un control más simple.

## Archivos para comprobarlo

- `summary.csv`: resultados de cada semilla y condición, incluidos recursos y cambios de conexiones.
- `aggregate.csv`: media, dispersión, rango y cantidad por condición.
- `paired.csv`: diferencias entre modelos sobre las mismas semillas.
- `curves.html`: curvas reales interactivas que funcionan sin conexión.
- `manifest.json` y `tuning.json`: protocolo, código, semillas y elección de tasas.
- `cpu_verification.json`: comprobaciones independientes por modelo y etapa.
- Cada carpeta `runs/phase1v2-*`: configuración, ejemplos, evaluaciones, actividad y checkpoints completos.

El procedimiento exacto está en `docs/phase1_protocol_v2.md`. Los resultados negativos y los archivos del piloto se conservaron.
