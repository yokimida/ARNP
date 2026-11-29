# Qué sabemos ahora de ARNP

Ejecutamos 30 comparaciones pequeñas con cinco semillas, después de elegir las tasas con nueve pruebas separadas de validación. Todas son mediciones reales de tareas sintéticas. Pasaron 76 pruebas automatizadas y se reprodujeron en CPU las 540 evaluaciones finales.

**Sí aprende durante el uso.** ARNP pasó de 51,33% a 99,92% de precisión media después de recibir ejemplos de la regla nueva. Sus conexiones realmente cambian. Guardar todo el modelo, cargarlo y reiniciar la actividad conservó las mismas respuestas.

**Todavía no demuestra una ventaja especial.** Cambiar sólo la salida de ARNP logró la misma precisión que su versión completa. Actualizar esa salida mediante aprendizaje convencional también logró lo mismo. Las dos GRU alcanzaron 100%. La plasticidad de las conexiones recurrentes no aportó una mejora observable en este ensayo.

**El olvido sigue siendo fuerte.** Después de aprender otra regla, ARNP cayó a 55,47% en la nueva. Guardar cambios en un almacén «consolidado» conserva los números, pero no protege automáticamente lo aprendido frente a nuevas modificaciones.

**La transferencia tiene un alcance limitado.** ARNP alcanzó 95,70% en otro contexto; las GRU, 100%. Los bits conservaban su significado y posición. No probamos todavía transferencia de principios a símbolos desconocidos.

Corregimos la confusión entre reiniciar actividad y borrar conexiones rápidas, los indicadores que mostraban cero aunque cambiaban parámetros convencionales, las capturas de actividad desactualizadas y la pérdida de mediciones tras una interrupción. El panel diferencia ahora estas situaciones y mantiene separado el piloto anterior.

El siguiente ensayo propuesto es proteger selectivamente conexiones o recuperar experiencias anteriores, con controles convencionales que tengan el mismo presupuesto. No lo ejecutamos ni aumentamos el tamaño de la red. Primero hace falta demostrar una reducción reproducible del olvido.

Los detalles y límites están en `INFORME.md`; las mediciones individuales, en `summary.csv`; las curvas reales, en `curves.html`.
