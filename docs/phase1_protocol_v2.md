# Fase 1 aprobada: protocolo 2

Este protocolo corrige el diagnóstico del piloto. No amplía la red ni pretende probar inteligencia general. Las reglas son sencillas; la representación de los bits ya viene dada.

## Qué se compara

1. ARNP completo, 64 unidades: cambios locales de salida y recurrentes.
2. ARNP 64 con la misma inicialización: cambia sólo la salida local.
3. Mismo núcleo y salida entrenada por SGD convencional. Usa la misma tasa, representación y ejemplos que el segundo control.
4. Mismo núcleo sin actualizaciones durante el uso.
5. GRU 34, cercana al presupuesto de parámetros base de ARNP.
6. GRU 60, cercana al almacenamiento aprendido de ARNP completo, contando buffers rápidos y consolidados.

No se igualan FLOPs. La GRU calcula gradientes a través de todos los pasos de cada presentación; la salida local usa una regla supervisada equivalente al gradiente de entropía cruzada sobre sus características. Los tiempos medidos y los tamaños reales deben acompañar cualquier comparación. Los valores de buffers fijos y los valores realmente aprendibles se cuentan por separado. Una ablación conserva el espacio reservado aunque desactive sus actualizaciones.

El almacenamiento aprendido cuenta por separado las copias rápidas y consolidadas, aunque contribuyan a una misma conexión efectiva. No equivale al número de grados de libertad independientes. En ARNP64 hay 5.058 parámetros base y hasta 8.452 valores en esos almacenes adicionales; GRU34 tiene 4.966 parámetros y GRU60 tiene 13.442. Comparar ambos presupuestos hace visible la diferencia, pero no iguala todos los recursos matemáticos.

## Datos y etapas

La entrada tiene 12 coordenadas: cuatro bits semánticos, seis variables de contexto, un identificador público de regla y un identificador de ejemplo. El identificador de regla no depende de la respuesta. Se mantiene igual en todos los modelos y contextos. Permite que dos reglas distintas no exijan etiquetas contradictorias para una misma situación sin indicación de tarea.

Se preentrena `bit0` con 80 lotes de 32 ejemplos. Luego se presentan 64 ejemplos etiquetados de `bit1`, de uno en uno. Tras comprobar conservación, se presentan 64 ejemplos nuevos de `bit0`. Cada ejemplo se presenta durante tres pasos; el estudio aprobado usa demora cero. Se reinician activaciones, memoria lenta, adaptación y trazas entre ejemplos, pero se conservan las conexiones aprendidas. Esto no es una prueba de aprendizaje sobre un flujo temporal continuo.

Se usa Philox con espacios independientes para train, support, validation y test. Cada regla/contexto tiene 256 consultas finales reservadas. Los conjuntos de cada etapa se reproducen exactamente, y se guardan las predicciones individuales. La transferencia cambia sólo las variables irrelevantes de contexto: fuente en [−0,25, 0,25], destino en [0,5, 1]. La coordenada de regla queda fija. No se evalúa abstracción con símbolos desconocidos.

Hay nueve ajustes pequeños en la semilla de desarrollo 909, que **no utilizan test**: tres tasas para ARNP completo (0,03; 0,12; 0,48), tres para GRU34 y tres para GRU60 (0,003; 0,03; 0,12). Se elige la mayor precisión de validación después de 64 ejemplos; un empate favorece la menor tasa. Todos los controles de salida comparten la tasa elegida para ARNP. Se bloquea esa elección antes de iniciar las 30 corridas finales: seis condiciones y cinco semillas 101, 211, 307, 401, 503. No se eliminan semillas desfavorables.

## Qué significa conservar

Se evalúan, por separado: antes de aprender, después de los ejemplos nuevos, después de reiniciar sólo el estado temporal, después de guardar/cargar todos los pesos, después de consolidar sin borrar y después de aprender otra regla. En este protocolo toda evaluación ya empieza con actividad nueva; el reinicio comprueba que no se depende de actividad residual.

Desde el mismo estado aprendido se hacen tres ramas en clones: copiar 0%, 50% o 100% de los cambios rápidos a los buffers consolidados y borrar el resto. Se mide antes y después del borrado. La copia completa es una prueba de integridad aritmética, no un mecanismo demostrado de protección contra olvido. El aprendizaje secuencial continúa por la rama principal, que conserva todos los cambios.

El olvido de cada regla se mide respecto a su mejor precisión de test observada antes del aprendizaje posterior, sobre las mismas consultas. También se registra la pérdida de la regla fuente inmediatamente después de adquirir la nueva. Un olvido negativo se conserva: indica mejora en ese conjunto, no se recorta a cero.

El número de experiencias para aprender es el momento de **confirmación** de tres controles consecutivos de validación mayores al 80%, realizados cada ocho ejemplos. Si no se alcanza, se guarda null, no cero. Es una regla operativa para esta tarea, no una definición general de habilidad.

## Guardado y recursos

Cada episodio termina en un checkpoint atómico que reúne modelo, optimizador, cursor, generadores aleatorios y registros de mediciones. CSV y JSON se reconstruyen desde ese registro al reanudar. Se guardan checkpoints completos antes y después del aprendizaje, reinicio, recarga y consolidación. No hace falta recuperar actividad a mitad de episodio: la pausa se aplica entre episodios, donde el estado temporal vuelve a cero por diseño.

Un bloqueo atómico impide iniciar dos workers desde los controles o el estudio. Se comprueba RAM antes de iniciar y al cambiar de fase, y VRAM libre si se usa CUDA. Se exige un margen de 256 MiB al lanzar un worker y 128 MiB durante el proceso ya cargado; es una barrera mínima, no una garantía de que Windows no pagine. Se usan dos hilos de CPU. El panel consulta el controlador sin crear un segundo contexto CUDA; sólo el worker confirma CUDA de PyTorch.

Se registran tiempos con sincronización CUDA: entrenamiento, actualizaciones durante el uso, evaluación y entrada/salida por separado. El tiempo total también incluye coordinación y pausas; se registran pausas por separado. Los pasos efectivos cuentan presentaciones neuronales por ejemplo, incluidas recomputaciones de actualización, pero excluyen evaluación y coste de backward: no son una estimación de FLOPs. El pico de RAM es el máximo muestreado entre episodios del proceso, no un pico de asignador. VRAM asignada por PyTorch y uso global del dispositivo son mediciones diferentes.

El guardado por episodio y la evaluación frecuente pesan mucho en redes tan pequeñas. Los tiempos no deben interpretarse como un ranking de rendimiento industrial. No se autorizó aumentar tamaños ni ejecutar la batería ampliada de ablaciones biológicas.

## Reproducir

Desde la raíz del proyecto, con las dependencias ya instaladas:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\run_phase1_study.py --device cuda
.\.venv\Scripts\python.exe scripts\verify_phase1_study.py
.\.venv\Scripts\python.exe scripts\run_phase1_study.py --report-only
.\scripts\run_app.ps1
```

El script puede continuar una corrida interrumpida con código y configuración idénticos. Si se detiene desde el panel, se detiene también la secuencia del estudio. Repetir el script continúa desde el checkpoint. El manifiesto evita mezclar otra versión del código. Para repetir desde cero con otro dispositivo, conservar primero las carpetas originales y usar una copia separada del proyecto: no reutilizar ni sobrescribir los resultados sellados.

Los resultados del estudio van en `reports/phase1_study/` y en corridas con prefijo `phase1v2-`. Los del piloto se mantienen en sus carpetas originales, y su código original está archivado en `reports/pilot_v1_source/`. La auditoría original se conserva en `reports/audit_phase1/`.
