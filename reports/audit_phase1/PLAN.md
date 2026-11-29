# Plan propuesto para la validación de ARNP

Estado: pendiente de aprobación. Este documento no inicia experimentos ni modifica el producto.

## 1. Corregir la medición antes de comparar

- Crear fases explícitas y archivos de modelo completos antes del soporte, después del soporte, después de guardar/cargar, después de consolidar y después de la tarea siguiente.
- Mantener separadas tres intervenciones: reinicio del estado neuronal, consolidación de conexiones y eliminación de conexiones rápidas. La retención tras un reinicio normal conservará todas las conexiones; el borrado rápido será una prueba adicional identificada.
- Medir cambios reales de salida, recurrencia y parámetros convencionales; usar una definición uniforme de magnitud, incluir sesgos y mostrar cantidad de actualizaciones. Usar «no aplica» cuando un modelo no tenga ese componente.
- Corregir la actividad guardada durante la segunda tarea y adjuntar su fase, paso y procedencia. Aclarar cuándo se muestra una media de lote.
- Hacer recuperables los registros de evaluación y el checkpoint como una misma operación lógica. Al reanudar, regenerar los registros que falten antes de avanzar. Agregar una prueba del fallo reproducido en esta auditoría.
- Registrar errores también durante el inicio del proceso y verificar la identidad del proceso, además de su número. Aplicar un bloqueo de trabajador único y una comprobación de recursos antes de iniciar.
- Mantener las corridas históricas intactas. Versionar el protocolo, código, conjuntos de datos y configuración. Evitar mezclar tasas, presupuestos o protocolos distintos en un promedio automático.

## 2. Hacer comprensible el panel

El recorrido principal tendrá estas etapas, con una explicación de una frase en cada una:

1. **Aprender la habilidad inicial:** entrenamiento convencional.
2. **Aprender con nuevos ejemplos:** cambios de conexiones durante el uso; acierto antes del feedback y prueba posterior separados.
3. **Recordar tras reiniciar:** borrar sólo la actividad temporal.
4. **Recordar desde un archivo:** cargar el modelo completo y comprobar la misma habilidad.
5. **Probar el guardado duradero:** copiar las conexiones y, por separado, eliminar las rápidas.
6. **Revisar habilidades anteriores:** indicar qué regla/contexto se está evaluando.
7. **Probar un contexto nuevo:** explicar qué cambió y qué significado se mantuvo.
8. **Comparar métodos:** presupuesto, semillas, dispersión y costes junto al rendimiento.

Los ceros tendrán una causa visible: «sin cambios medidos», «mecanismo desactivado» o «no aplica». «Aún no evaluado» no será cero. No se llamarán permanentes las conexiones que pueden actualizarse después. Los datos de prueba de interfaz quedarán separados de las corridas reales.

## 3. Primer experimento comparativo

**Pregunta:** ¿la plasticidad recurrente de ARNP mejora la adquisición o la retención frente a una actualización convencional de salida sobre las mismas características?

Condiciones:

- ARNP completo con 64 unidades.
- La misma red, con plasticidad sólo en la salida; recurrencia activa y conexiones recurrentes estables.
- El mismo extractor de características y una salida actualizada convencionalmente; mismo estado inicial, ejemplos y tasa de salida elegida con validación.
- La misma red sin aprendizaje durante el soporte, como control negativo.
- GRU con aprendizaje continuo y unas 5.000 conexiones base —aproximadamente 34 unidades—.
- GRU con un presupuesto de almacenamiento aprendido aproximado al de ARNP completo —aproximadamente 60 unidades; se confirmará contando todos los componentes—.

El segundo presupuesto GRU evita confundir igualdad de parámetros base con igualdad de capacidad adicional rápida y consolidada. No se puede declarar que todas las operaciones tienen el mismo coste sólo por igualar un contador; se informarán también tiempo, memoria y trabajo de aprendizaje efectivo.

Presupuesto máximo propuesto:

- Cinco semillas finales nuevas: 101, 211, 307, 401 y 503.
- Seis condiciones por semilla: **30 corridas finales pequeñas**.
- Hasta 80 lotes de 32 ejemplos para la habilidad inicial y 64 ejemplos nuevos de soporte por corrida; mismo orden de datos entre condiciones comparables.
- Hasta tres tasas de actualización por método, elegidas con validación y una semilla de desarrollo distinta. Las condiciones con salida equivalente compartirán la tasa; hasta **nueve corridas cortas adicionales de ajuste**. Ese coste se informará aparte.
- Un solo trabajador, dos hilos de CPU y CUDA cuando esté disponible; no aumentar el tamaño de ARNP ni descargar modelos. Comprobar RAM y VRAM antes de empezar y entre fases; suspender ante margen insuficiente.

Protocolo:

1. Incluir una pista de tarea que permita distinguir las reglas antiguas y nuevas. Todos los métodos reciben la misma información; la pista no contiene la respuesta.
2. Separar entrenamiento, soporte, validación y prueba final por generación e identificadores. Reservar 256 ejemplos finales por regla/contexto, generados con semillas que no se usen para ajustar tasas.
3. Evaluar antes del soporte, durante adquisición sobre validación, tras reiniciar actividad, tras recargar el modelo completo y tras el aprendizaje de la siguiente tarea.
4. Desde el mismo estado aprendido, comparar copia 0 %, 50 % y 100 % sin volver a entrenar. La copia completa es un control de integridad, no una prueba de consolidación autónoma. La eliminación de conexiones rápidas no se aplicará como si fuera el reinicio normal de los demás modelos.
5. Medir transferencia de contexto antes y después de consolidar. Mantenerla separada de la transferencia abstracta, que exige otro benchmark.

Métricas principales fijadas antes de ver la prueba final:

- Precisión y pérdida de cada habilidad; proporción de clases y referencia mayoritaria.
- Ganancia sobre el mismo modelo antes de recibir soporte.
- Pérdida de precisión tras reinicio, recarga y aprendizaje posterior, cada una por separado.
- Experiencias necesarias para superar 80 % de precisión de validación durante tres mediciones consecutivas; informar «no alcanzado» cuando corresponda.
- Diferencia emparejada entre métodos por semilla, resultados individuales y dispersión. No seleccionar sólo la mejor corrida.
- Actualizaciones, presentaciones y pasos efectivos; tiempo de entrenamiento separado de evaluación, guardado y arranque. Sincronizar CUDA para medir; registrar memoria máxima del trabajador y VRAM asignada, distinguiéndolas de la memoria global.

La GRU tendrá acceso al gradiente de la secuencia de presentación completa durante el aprendizaje convencional, o se identificará expresamente cualquier truncamiento. El comparador de salida permitirá verificar el control matemático con características fijas.

## 4. Experimentos posteriores, sin ejecución autorizada todavía

Una vez corregidos y validados los registros, quitar por separado recurrencia, inhibición, heterogeneidad temporal, adaptación, modulación, plasticidad recurrente, plasticidad de salida y consolidación. Mantener semillas y datos emparejados y documentar cambios de topología y capacidad.

Para modulación, presentar feedback válido e inválido con una señal de autorización controlada: la tarea inicial con puerta siempre abierta no prueba su utilidad. Para memoria, aumentar retrasos manteniendo 64 unidades y probar perturbaciones de actividad, en lugar de inferir memoria útil porque exista una variable llamada memoria.

La transferencia de principios a símbolos nuevos necesitará tareas resolubles con información de correspondencia suficiente, combinaciones reservadas y controles de aprender desde cero. Los nuevos símbolos por sí solos no contienen una correspondencia que el modelo pueda adivinar. Su diseño y presupuesto se aprobarán aparte.
