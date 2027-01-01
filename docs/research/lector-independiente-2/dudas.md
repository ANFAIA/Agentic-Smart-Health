# Dudas de interpretación de la norma

## §9–§10 y salida pedida por `TAREA.md`: un color por pieza

La norma define el color de cada Gaussian por SH de grado 0 y `color_gain`, y el procedimiento reversible calcula color por vértice a partir de Gaussians dentro de 3σ, ponderado por opacidad y caída. También dice que el color clínico de una pieza se guarda en `derived/clinical_NNN.json` en tres tercios CIELAB. No define cómo reducir una pieza a un único RGB sRGB proveniente de `derived/appearance.glb`, que es lo que pide `color_diente_44`.

Decisión: usar los Gaussianos marcados FDI 44 en `derived/seg_gaussians.appearance.bin`, reconstruir cada RGB con SH0, `color_gain` y `colorSpace`, y promediar ponderando por opacidad. Ese resumen no equivale al color clínico por tercios ni a la agregación por vértice de la receta reversible.

## §10 y §17i: escala gaussiana cero

La norma permite `SCALE` no negativa, así que cero pasa la validación. La fórmula de densidad usa distancia Mahalanobis y dividiría por el cuadrado de la escala; no dice qué límite usar en un eje degenerado.

Decisión: al sumar densidades, omitir un gaussiano si cualquiera de sus tres escalas es cero para evitar división por cero. Un lector que trate ese gaussiano como una distribución degenerada podría obtener otro valor.

## §17, check 21: cómo se indica una alternativa elegida

El check pide avisar cuando hay varias observaciones alternativas y nadie ha elegido, pero la norma no fija la forma JSON de `alternatives` ni el campo que indica selección.

Decisión: el lector avisa si `alternatives` es un array con más de una opción y no encuentra un `value` o `selected` no nulo en el objeto padre, ni exactamente una alternativa con `selected: true`. Si la selección se expresa con otra forma, no puede inferirse de la norma.
