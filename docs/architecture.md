# Arquitectura experimental

## Objetivo y separación de estados

La hipótesis es que una dinámica recurrente con varias escalas temporales y conexiones modificables durante el uso puede aprovechar ejemplos de una regla nueva y conservar parte de esa adaptación. Los mecanismos se implementan como operaciones vectoriales en PyTorch. No se modelan canales iónicos, neurotransmisores ni anatomía cerebral.

El programa distingue cuatro categorías:

- **Activación temporal:** actividad recurrente `h` y adaptación neuronal. Cambia con cada presentación; se borra al iniciar una evaluación independiente.
- **Memoria de estado:** memoria lenta, trazas presinápticas y postsinápticas. También es transitoria, aunque decae a otra velocidad. Una precisión alta con esta memoria intacta puede ser adaptación de estado.
- **Plasticidad rápida:** matrices de conexiones actualizadas explícitamente al observar ejemplos de soporte. Persisten entre presentaciones; borrarlas constituye una intervención experimental distinta de borrar activaciones.
- **Conexiones consolidadas y parámetros estables:** los buffers consolidados reciben parte de los cambios rápidos; los parámetros base se optimizan durante el entrenamiento previo. Ambos se guardan, pero no equivalen: consolidar no vuelve a entrenar los parámetros base.

La operación `forward` calcula actividad y predicción; por sí sola no modifica conexiones. La actualización plástica debe invocarse con ejemplos etiquetados y una señal moduladora. Esta separación permite evaluar con pesos congelados, inspeccionar cambios y comprobar que una etiqueta de consulta nunca altera el modelo.

## Dinámica recurrente

Cada unidad tiene tipo excitatorio o inhibitorio. El signo de su salida recurrente se restringe por columna presináptica en la matriz efectiva. Una conexión efectiva de una unidad excitatoria es no negativa y una de una unidad inhibitoria es no positiva. Los incrementos almacenados de plasticidad y consolidación pueden tener cualquier signo; la restricción se aplica a la conexión efectiva resultante.

La actividad se expresa como tasas no negativas para que el signo de una columna corresponda al signo de su contribución funcional. La heterogeneidad usa tasas de integración distintas por unidad. La red mantiene una memoria lenta separada y una adaptación no negativa que penaliza actividad sostenida. Cada fuente inhibitoria conecta a una mitad alternada de destinos mediante una máscara fija, con ganancia compensada. Es una conectividad selectiva artificial y reproducible, no una hipótesis anatómica. Estos mecanismos son simplificaciones que se estudian mediante ablaciones; no garantizan estabilidad ni capacidad de memoria de trabajo por su mera presencia.

La red admite vectores de características, periodos de demora y presentación de consultas. Cada ejemplo muestra tres pasos de señal y después la demora configurada con entrada cero. Se predice al final y se reinicia el estado para el siguiente ejemplo. El tamaño inicial es de 64 unidades; 96 y 128 son puntos de comparación de escalabilidad. Para la primera versión, secuencias, lotes y trazas son pequeños y se generan bajo demanda.

## Plasticidad y consolidación

La conexión de salida usa una regla delta local supervisada: el error entre etiqueta y distribución predicha se combina con actividad presináptica. La recurrencia usa productos de trazas presinápticas y postsinápticas centradas, modulados por una señal global de desempeño. La tasa recurrente es deliberadamente menor que la de salida. Por tanto, el MVP incluye un componente supervisado y una aproximación hebbiana; no aprende etiquetas sin una señal externa.

La modulación controla si una experiencia permite actualizar las matrices rápidas y pondera el cambio recurrente mediante una señal de confianza derivada del feedback. En la ablación se sustituyen la compuerta externa y esa señal recurrente por uno. En el protocolo inicial todo soporte es válido y la compuerta externa vale uno; la ablación examina por tanto el componente de confianza recurrente, pero no demuestra la utilidad de bloquear etiquetas inválidas. La evaluación siempre desactiva las actualizaciones, incluso al estudiar esta ablación.

La consolidación mueve una fracción de las conexiones rápidas a buffers persistentes. En el instante de consolidar, la suma rápida más consolidada se preserva. Se trata de una transferencia explícita de pesos programada por el experimentador, no de evidencia sobre consolidación biológica ni sobre selección autónoma de recuerdos.

El criterio relevante es comparar la conducta antes y después de borrar tanto activaciones como conexiones rápidas. Conservar una mejora bajo esa intervención atribuye la retención a cambios persistentes dentro del protocolo. No demuestra que resista aprendizaje futuro ilimitado.

## Comparadores y ablaciones

El comparador recurrente convencional es una GRU. Se considera una versión que no cambia parámetros después del entrenamiento previo y una versión que realiza actualizaciones convencionales con los mismos ejemplos de soporte. La arquitectura experimental sin plasticidad conserva los otros mecanismos. No se incluye un Transformer en el MVP, porque es opcional y añadirlo retrasaría la validación de los mecanismos prioritarios.

Las ablaciones desactivan recurrencia, inhibición, modulación o consolidación de forma selectiva. Cada una altera una propiedad concreta y puede modificar también el cómputo efectivo o el número de conexiones activas. Por eso se guardan presupuesto, parámetros, operaciones de aprendizaje y duración; no se presenta el mismo tamaño oculto como equivalencia exacta de recursos.

La plasticidad de salida proporciona una vía corta y supervisada para adaptar la regla. Si la red plástica mejora, hay que comprobar si esa mejora requiere plasticidad recurrente, o si basta la salida. Una ablación futura de plasticidad recurrente frente a salida es necesaria antes de atribuir ventajas a la dinámica del circuito. La ablación de recurrencia elimina toda dependencia del estado anterior, incluidas fugas de activación, memoria, adaptación y trazas; no conserva una memoria temporal residual inadvertida.

## Persistencia y control

Los checkpoints contienen el estado neuronal aprendido completo, configuración, optimizador y progreso del experimento. Su carga utiliza `torch.load(..., weights_only=True)` y no admite código externo como componente del modelo. La pausa y la parada son cooperativas y guardan en límites de pasos para evitar estados parciales. La reanudación debe restaurar también el estado aleatorio y la posición de la tarea, no solamente las matrices neuronales. Los datos se regeneran de forma determinista por índice; no se necesita guardar un dataset completo.

La interfaz observa archivos y estados del trabajador de entrenamiento; su refresco no debe disparar de nuevo el entrenamiento. Se limita el paralelismo para no saturar una máquina con 8 GB de RAM. La selección automática de dispositivo utiliza CUDA cuando PyTorch confirma su disponibilidad; una GPU visible en `nvidia-smi` no basta para declarar que el entrenamiento usa CUDA.

## Extensiones justificadas por resultados

Los siguientes mecanismos deben incorporarse después de establecer un efecto medible: selección de consolidación por desempeño, protección contra interferencia, repetición de experiencias, tareas con símbolos realmente remapeados y separación aprendida entre contenido y contexto. Cada extensión requiere su propio control y datos reservados. Resultados nulos de recurrencia o de inhibición son información útil para decidir si conservarlas.
# Actualización de Fase 1 — protocolo 2

El protocolo vigente se describe en [phase1_protocol_v2.md](phase1_protocol_v2.md). Los apartados históricos de este documento describen la primera implementación. En la versión actual, reiniciar actividad y borrar conexiones rápidas son pruebas distintas.

La salida local recibe el error supervisado `one_hot(y) - softmax(logits)`. Sobre características fijas, esta regla es matemáticamente equivalente a un paso de SGD de entropía cruzada sin regularización. El comparador `head_sgd` actualiza sólo peso y sesgo de salida con autograd. Compararlo con ARNP sin plasticidad recurrente identifica si existe una ventaja distinta de este aprendizaje convencional de salida.

La ablación `recurrent_plasticity=False` conserva recurrencia, inhibición, constantes temporales y características entrenadas; desactiva únicamente los cambios locales recurrentes durante el uso. Así mantiene la misma inicialización que el modelo completo y permite estudiar la contribución de esos cambios.

La GRU online del protocolo 2 vuelve a presentar toda la secuencia y calcula gradientes desde su último resultado a través de todos los pasos. El protocolo histórico usaba sólo el último paso con estado previo separado del grafo. Los resultados anteriores y actuales no deben agruparse.

La consolidación sigue siendo una copia aritmética de una fracción de las modificaciones a buffers distintos. La rama principal conserva los pesos rápidos restantes. No hay protección selectiva, ensayo de recuerdos, metaplasticidad ni mecanismo demostrado que preserve automáticamente habilidades frente a nuevas actualizaciones. El aprendizaje secuencial prueba esa limitación.

Los checkpoints del protocolo 2 contienen además los registros de métricas y evaluaciones. El cursor y los resultados se confirman junto con los pesos en un único archivo atómico; CSV/JSON son vistas regenerables. Las pausas son entre episodios: se conserva todo el estado necesario para ese contrato, y no se afirma reanudar en mitad de una secuencia neuronal.

