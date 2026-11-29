# Auditoría científica de ARNP — Fase 1

Fecha: 18 de octubre de 2026. Alcance: código del proyecto, interfaz, instalación, pruebas y las 27 corridas originales. No modifiqué el programa, sus configuraciones ni sus modelos originales. Los archivos nuevos de esta auditoría están separados en esta carpeta.

**Conclusión: ARNP sí modifica conexiones y puede conservar esas modificaciones al reiniciar la actividad y guardar/cargar un modelo completo. Todavía no hay evidencia de una ventaja de sus mecanismos inspirados en circuitos biológicos frente a aprendizaje convencional. La evaluación actual mezcla operaciones que deben distinguirse y encontré errores de registro y visualización.**

## Qué funciona realmente

- **Hay aprendizaje durante el uso.** Con 48 ejemplos, las tres redes plásticas originales pasaron de 51,04 % a 90,36 % de precisión media en la regla nueva. Las conexiones recurrentes y de salida cambiaron; no se trata únicamente de activaciones temporales.
- **El guardado conserva las conexiones.** Volví a evaluar los 27 modelos de primera consolidación: sus predicciones individuales, precisiones y registros coincidieron. También reconstruí el estado anterior a consolidar usando la captura de conexiones rápidas y los parámetros estables del checkpoint. Guardé y recargué ese estado derivado: conservó exactamente los valores de las conexiones y el 90,36 % medio con actividad temporal reiniciada.
- **Los mecanismos operan numéricamente.** Existen recurrencia efectiva, salidas excitatorias e inhibitorias con signo restringido y máscara selectiva, distintas velocidades de activación y memoria, adaptación de actividad y una puerta que bloquea las actualizaciones cuando vale cero. Esto comprueba funcionamiento; falta demostrar qué beneficio aporta cada uno.
- **La puntuación básica es correcta.** Comprobé aciertos y pérdida por otra vía de cálculo. Evaluar no modificó las conexiones. Las particiones de soporte y prueba están separadas. Las 62 pruebas existentes volvieron a pasar, incluidas las de interfaz, en 22,09 segundos.

## Por qué cae la retención

El programa realiza dos operaciones: copia el 50 % del cambio rápido a conexiones consolidadas y luego borra el resto. Esto vuelve a favorecer la regla anterior. En las tres redes principales, después de esa operación el modelo respondió según `bit0` al 100 % de las entradas reservadas de la nueva regla `bit1`; frente a esa regla distinta acertó aproximadamente la mitad. No está necesariamente respondiendo al azar: está aplicando la regla anterior.

En copias de esos modelos, sin nuevo entrenamiento, probé las siguientes intervenciones:

- Reiniciar la actividad y guardar/cargar conservando el cambio completo: **90,36 %** medio.
- Copiar el 50 % y eliminar lo restante: **51,04 %**.
- Copiar el 100 % y eliminar las conexiones rápidas, que ya quedaron vacías: **90,36 %**.

La copia completa es un control positivo de persistencia. No demuestra consolidación inteligente, selección de recuerdos ni protección frente a aprendizaje posterior. Las conexiones consolidadas también pueden modificarse en el futuro.

## Qué no está demostrado

**La ventaja de la plasticidad recurrente.** Al eliminar únicamente sus cambios rápidos después del aprendizaje, la precisión no cambió en ninguna de las tres semillas. Al eliminar la adaptación de las conexiones de salida, volvió al nivel inicial. Esta intervención posterior no sustituye una ablación durante el aprendizaje, pero dirige la primera comparación hacia la salida.

Comprobé además que la regla local de salida equivale numéricamente a una actualización convencional supervisada de esa salida: la diferencia fue menor que 0,00000001 en la prueba pequeña. Por tanto, su mejora por sí sola no demuestra una ventaja de inspiración biológica.

**La generalización abstracta.** Con los cambios completos, el contexto alterado obtuvo **80,73 %** medio en el diagnóstico; después de copiar la mitad y borrar el resto quedó en **46,88 %**. Cambian variables irrelevantes, pero las coordenadas que contienen el significado de la tarea siguen siendo las mismas. No es una prueba de descubrir símbolos ni resolver principios desconocidos.

**La resistencia general al olvido.** Las dos reglas se contradicen en la mitad de las entradas y no hay una señal que indique cuál aplicar. Es necesario corregir esa ambigüedad antes de exigir retener ambas. Además, `forgetting=0` no acredita protección cuando la nueva regla ya había quedado cerca del nivel inicial antes de la interferencia.

## Problemas encontrados y correcciones propuestas

1. **Ceros engañosos en el comparador convencional.** Sus conexiones rápidas se representan con ceros porque ese modelo no las tiene. Sin embargo, realizó 48 actualizaciones y sus pesos sí cambiaron. En la semilla 7, la pérdida de validación bajó de 3,27 a 2,35 aunque los aciertos no cambiaron. Mostrar «no aplica» y medir también cambios de los parámetros convencionales.
2. **Actividad final desactualizada.** Durante la segunda tarea no se actualiza la variable usada para guardar la actividad. Las 27 capturas finales repiten la captura de primera consolidación. Corregir su origen, indicar fase y aclarar que es una media del último lote, no el registro completo de todas las experiencias.
3. **Evaluación que puede perderse tras una interrupción.** Lo reproduje en un ensayo de 16 unidades: se guardó el modelo, falló la escritura posterior y, al reanudar, terminó como completado sin la fila de retención ni el archivo de evaluación. Hacer recuperables conjuntamente el progreso y los registros, y validar la integridad antes de marcar «completado».
4. **Comparación todavía insuficiente.** Se aproximaron parámetros base, pero ARNP conserva más valores aprendibles adicionales; tampoco se igualaron cómputo y ajuste de tasas. El comparador por gradiente se actualiza sólo a través del último paso. Registrar esas diferencias y probar una salida convencional con exactamente las mismas características que ARNP.
5. **Nombres y fases confusos.** Separar «reiniciar actividad», «guardar/cargar», «copiar conexiones» y «borrar conexiones rápidas». Separar salida y recurrencia. No juntar precisión de validación con precisión de prueba como si fueran la misma medición. Unificar las medidas de magnitud: actualmente algunas suman magnitudes por matriz y otras usan una magnitud conjunta.

## Qué experimento ejecutar primero

Propongo primero corregir medición, recuperación e interfaz; después ejecutar el ensayo pequeño descrito en [PLAN.md](PLAN.md): ARNP completo, salida plástica sin plasticidad recurrente, salida convencional sobre las mismas características, control sin aprendizaje y GRU con dos presupuestos de capacidad. Cinco semillas nuevas, un máximo de 64 unidades, 80 lotes iniciales y 64 experiencias por condición. Medir adquisición, guardado/recarga, conocimientos anteriores, contexto reservado, experiencias necesarias y coste. Las ablaciones adicionales y la transferencia a símbolos nuevos quedarían para la etapa siguiente.

**Queda pendiente tu aprobación antes de aplicar esos cambios o iniciar el nuevo estudio.**

## Evidencia y alcance

[evidence.json](evidence.json) contiene las comprobaciones, [pytest.xml](pytest.xml) los resultados de pruebas y [checks.py](checks.py) el procedimiento reproducible. Los archivos `derived-fast-state-*.pt` son reconstrucciones de auditoría, no checkpoints históricos presentados como originales.

Los controles nuevos reutilizan datos reservados ya conocidos del piloto y se hicieron después de examinar sus resultados: son diagnóstico exploratorio, no confirmación independiente. No hubo entrenamientos prolongados ni descargas. Además de las pruebas existentes, sólo se efectuó un paso local en 16 unidades y un ensayo mínimo de interrupción con un lote inicial y cuatro ejemplos de soporte. Los hashes verificaron que las corridas originales permanecieron intactas.
