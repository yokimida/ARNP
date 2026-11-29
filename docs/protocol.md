# Protocolo experimental del MVP

## Preguntas comprobables

1. ¿Cambia una conexión rápida solamente cuando se presenta soporte y se habilita escritura?
2. ¿Mejora la predicción sobre consultas inéditas después de usar ejemplos de una regla nueva?
3. ¿Permanece parte de esa mejora al borrar activaciones, memoria temporal y conexiones rápidas después de consolidar?
4. ¿Se conserva la conducta en un contexto reservado que mantiene la misma codificación semántica?
5. ¿Qué se pierde de una regla anterior después de aprender otra?

Son preguntas distintas. Una prueba de integridad de matrices responde a la primera, pero no a las otras. Los resultados deben describirse en la escala exacta que se evaluó.

## Tareas y separación de información

Las tareas binarias utilizan reglas sobre dos bits semánticos canónicos: `bit0`, `bit1`, `xor` y `and`. Otras dimensiones codifican características de contexto y características irrelevantes. Los ejemplos se presentan con periodos de demora para examinar la dinámica temporal antes de responder.

Los generadores separan entrenamiento, validación, consulta de prueba y transferencia mediante espacios aleatorios Philox distintos, inicializados por semilla, contexto y partición. El contador permite regenerar lotes y reanudarlos sin almacenar todos los ejemplos. La identidad continua del ejemplo ocupa rangos separados entre particiones para evitar reutilizar vectores idénticos. Es normal que dos particiones compartan combinaciones de bits: una regla de dos bits tiene sólo cuatro combinaciones posibles. Por eso no debe describirse la evaluación como razonamiento fuera de todas las combinaciones lógicas vistas.

El contexto de transferencia altera las dimensiones irrelevantes 4 a 10, conservando las primeras cuatro coordenadas de bits canónicos. En la fuente estas dimensiones siguen una distribución uniforme entre −0,25 y 0,25. En transferencia se aplica `0.75 - 0.25 * reverse(u)`, con `u` uniforme entre −1 y 1, dando valores entre 0,5 y 1. Los rangos son disjuntos: existe un desplazamiento observable de distribución, no solamente otro muestreo equivalente. La coordenada final conserva la identidad de partición. Cambia el entorno vectorial de presentación, pero no obliga a inferir una nueva asociación símbolo-significado. Se informa como robustez fuera de distribución al contexto con representación semántica compartida y se deja para versiones futuras una prueba de remapeo real de símbolos.

Las etiquetas de soporte son visibles para todos los métodos que tienen adaptación habilitada. La monitorización durante soporte usa la partición de validación. Las cifras finales de aprendizaje, retención, transferencia e interferencia usan la partición de prueba o la de transferencia reservada. Las etiquetas de consulta sirven exclusivamente para puntuar; ninguna consulta actualiza conexiones, optimizadores ni selección de hiperparámetros. Toda decisión de tasa o tamaño basada en resultados de prueba invalida esa prueba como evaluación final y exige nuevas semillas reservadas.

## Fases de una ejecución

- **Entrenamiento previo:** se optimizan parámetros base con la regla fuente y el presupuesto configurado. Las curvas muestran precisión y pérdida observadas durante este proceso.
- **Referencia antes de adaptación:** se evalúa la regla nueva sin presentar soporte. Permite medir cambio de conducta relativo a la misma red.
- **Adaptación:** se presentan ejemplos etiquetados de la regla nueva. La red plástica usa actualizaciones locales; el comparador de aprendizaje continuo usa gradiente convencional; los modelos congelados reciben las mismas experiencias sin modificar pesos.
- **Prueba de adaptación:** consultas reservadas, sin escritura. Se distinguen pesos rápidos conservados y estados temporales reiniciados.
- **Consolidación:** se transfiere la fracción configurada de cambios rápidos a conexiones duraderas cuando está habilitada.
- **Retención:** se borran activaciones y conexiones rápidas y se vuelve a consultar con datos reservados. Es una intervención más fuerte que reiniciar solamente activaciones.
- **Transferencia:** se consulta el contexto reservado con la representación semántica canónica conservada y sin ejemplos etiquetados nuevos de ese contexto.
- **Aprendizaje secuencial:** se expone otra regla y se vuelven a medir reglas anteriores para cuantificar interferencia. Las reglas aplicadas, el orden y los contextos deben acompañar cada métrica.

En la secuencia inicial `bit0 → bit1 → bit0` se reutiliza la misma representación sin identificador de tarea. Ambas reglas discrepan en la mitad de las combinaciones de entrada; un clasificador sin contexto no puede resolverlas simultáneamente a la perfección. Este ensayo mide adaptación a una reversión de regla y su interferencia, no resistencia general al olvido catastrófico de tareas compatibles o señalizadas. Una diferencia de olvido igual a cero no demuestra protección si la regla nueva nunca quedó retenida.

La transferencia de la primera versión se evalúa después de consolidar y borrar las conexiones rápidas. Una transferencia negativa en ese punto no distingue entre ausencia de competencia de transferencia con pesos rápidos y pérdida de lo aprendido al borrar esos pesos. Una fase futura debe consultar ambos estados por separado con datos reservados.

La duración breve de una primera ejecución sólo comprueba el circuito experimental. Los ejemplos de comandos con 80 pasos no fijan un presupuesto científicamente suficiente para todas las hipótesis.

## Comparación y presupuestos

La suite comparte semillas, ejemplos, número de pasos de entrenamiento previo y ejemplos de adaptación cuando corresponde. Aproxima el número de parámetros entrenables ajustando el tamaño oculto de los comparadores GRU y registra la diferencia residual real. También registra cambios rápidos, estado adicional, oportunidades de actualización, dispositivo y tiempo. Los buffers plásticos siguen siendo capacidad aprendible adicional y se informan aparte. Una regla local y retropropagación no tienen el mismo coste por paso.

La primera comparación es un control funcional con presupuesto explícito, no un estudio definitivo con FLOPs idénticos ni una búsqueda de hiperparámetros igualmente exhaustiva. Para afirmar superioridad se requieren curvas de rendimiento frente a coste, más semillas reservadas, ajuste separado con validación y una comparación de capacidad total que incluya buffers plásticos y cómputo. La ausencia de esa equivalencia se debe mantener visible en cualquier informe. Las semillas de los primeros comandos son exploratorias y sirven para desarrollar el protocolo; una evaluación confirmatoria posterior debe reservar semillas que no hayan influido en decisiones de diseño.

Las ablaciones usan las mismas semillas y fases de evaluación. Desactivar consolidación debe hacer que la retención después de borrar cambios rápidos revele la dependencia de ese mecanismo. Desactivar plasticidad debe impedir cambios locales medibles. La ablación de modulación elimina la señal recurrente de confianza; como todo soporte inicial es válido, no prueba la utilidad de descartar feedback incorrecto mediante compuertas. Si una ablación no afecta la precisión, se informa como resultado nulo en ese presupuesto, sin asumir que el mecanismo sea útil.

## Métricas y verificabilidad

- Pérdida y precisión del entrenamiento previo.
- Precisión de la regla nueva antes y después de soporte, y su diferencia en puntos de precisión.
- Retención después de borrar estado temporal y plasticidad rápida; comparación con la precisión anterior a la adaptación.
- Precisión de transferencia y diferencia frente a su referencia antes de adaptación.
- Precisión por regla después del aprendizaje secuencial y pérdida respecto a su mejor medición anterior.
- Normas y mapas de diferencias de conexiones rápidas/consolidadas y actividad excitatoria/inhibitoria.
- RAM global y memoria del proceso medido. En el panel, una lectura tomada por Streamlit corresponde a ese proceso; una lectura guardada por el trabajador corresponde al entrenamiento. La VRAM ocupada global del dispositivo incluye otras aplicaciones, mientras que el máximo de memoria asignada por PyTorch corresponde al proceso trabajador. Estos valores no son intercambiables.

Las curvas muestran observaciones medidas, no valores interpolados presentados como datos. Cualquier suavizado visual debe dejar disponibles las observaciones originales. Las medias entre semillas deben informar cantidad de semillas y dispersión; con tres semillas la incertidumbre sigue siendo alta. Un resultado cercano al azar en una tarea binaria equilibrada es aproximadamente 50 %, pero `and` está desequilibrada; siempre se debe considerar la proporción de etiquetas y el predictor mayoritario de esa tarea.

Cada ejecución conserva configuración, semilla, metadatos del entorno, métricas, checkpoints y procedencia `real_synthetic`. No se descargan conjuntos externos. Se deben guardar ejecuciones negativas y errores junto a las positivas. No se debe seleccionar solamente la mejor semilla para justificar conclusiones.

## Pruebas y escalabilidad

Las pruebas automatizadas comprueban restricciones de signo, ausencia de escritura en `forward`/evaluación, escritura bajo soporte, efecto de la modulación, conservación de suma al consolidar, borrado separado de estado y conexiones rápidas, particiones de datos y restauración de checkpoints. Pasar estas pruebas certifica consistencia de implementación, no validez de la hipótesis de aprendizaje.

El script `scripts/run_initial_experiments.py` ejecuta las pruebas y luego 24 corridas: tres semillas por los cuatro modelos y las cuatro ablaciones. Añade tres corridas con demora de cuatro pasos y semilla 7: red plástica, GRU con presupuesto de parámetros aproximado y red sin recurrencia. La comparación con demora es un control funcional limitado; no basta una semilla ni una demora para caracterizar memoria de trabajo. El script conserva configuración y huellas de los archivos de código, no mezcla resultados de distintas versiones, exporta dependencias a `requirements-lock-cuda.txt` y genera el informe al terminar. El dispositivo efectivo se consulta en los metadatos, no se infiere del nombre del archivo de dependencias.

La prueba breve de escalabilidad ejecuta tamaños 64, 96 y 128 con cinco pasos. Se registra memoria, tiempo y dispositivo efectivo. Sirve para detectar costes y errores; no compara capacidad de aprendizaje con entrenamientos convergidos. La capacidad de VRAM se consulta al dispositivo real, sin asumir el valor indicado en la configuración de hardware del proyecto.

## Resultados negativos y siguientes hipótesis

Un resultado negativo puede deberse a señal local insuficiente, interferencia entre reglas, consolidación no selectiva, codificación demasiado sencilla o dificultad inadecuada. Antes de aumentar unidades, revisar trazas, magnitud de cambios y separación de consultas. Si la salida plástica basta para explicar la mejora, evaluar una ablación específica de plasticidad recurrente. Si la transferencia de contexto es alta para todos los métodos, aumentar la dificultad con nuevas codificaciones y evitar llamarla abstracción demostrada.

El informe inicial se genera desde archivos de ejecuciones reales. Debe indicar cuáles hipótesis quedaron apoyadas, cuáles no y cuáles no se probaron con suficiente fuerza. Ningún resultado de este MVP autoriza afirmaciones sobre aprendizaje permanente general, capacidad de AGI o superioridad universal.

La interpretación humana de las 27 primeras corridas está en [reports/brief_report.md](../reports/brief_report.md). Hubo aprendizaje útil con conexiones rápidas conservadas, pero no retención útil después del borrado ni evidencia convincente de mejora de transferencia. Esos resultados negativos se mantienen junto a las curvas y checkpoints, sin aumentar el presupuesto para buscar una conclusión positiva.
