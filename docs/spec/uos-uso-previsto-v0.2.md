# Ficha de uso previsto, versión 0.2

**Fecha:** 28 de diciembre de 2026, con B1 medido el 31. **Estado:** borrador para ratificar con un
especialista. **Alcance:** añade **un** uso, medir el resalte. También se propuso el solapamiento, que
no cumplió su criterio y queda fuera (§4). La [versión 0.1](uos-uso-previsto-v0.1.md) sigue vigente tal
como está para todo lo demás.

La 0.1 deja fuera medir distancias anatómicas y dice que ampliar el uso exige una ficha nueva con
criterios propios. Es esta. Los criterios se fijan **antes** de medir.

## 1. Uso previsto

| Campo | Valor |
|---|---|
| Usuario | Odontólogo u ortodoncista que revisa las dos arcadas de un paciente. |
| Tarea | Leer cuánto mide el **resalte** (overjet) y si eso es reducido, normal o aumentado, para contrastarlo con lo que ve. |
| Datos necesarios | Las dos arcadas del mismo paciente y visita, escaneadas **en mordida** y en el mismo marco, como las deja el escáner al registrar el cierre. |
| Resultado esperado | Un número en milímetros con su error y con lo que da cada incisivo, marcado como inferido. O «sin medir», con el motivo. |
| Contexto | Investigacional y demostrador. El usuario conserva su método habitual y decide con él. |

### Fuera del uso previsto

- Diagnosticar o indicar un tratamiento a partir de esta medida.
- El **solapamiento** (overbite): no cumplió B1 y está desactivado (§4).
- Clase molar, mordida cruzada, línea media, curva de Spee y análisis de Bolton.
- Seguir a un paciente entre visitas: no se ha medido cuánto cambia el número al volver a escanear.
- Incisivos de leche, que el modelo que numera no conoce.
- Las distancias sobre la escena combinada con el CBCT, que siguen fuera por la 0.1.

## 2. Errores relevantes para esta tarea

De más a menos grave.

1. **Un número equivocado y sin aviso**, porque lo medido no es un incisivo central o porque las
   arcadas no estaban en la mordida habitual del paciente.
2. **Decir lo contrario:** reducido donde es aumentado, o al revés.
3. **Quedarse a un escalón**, cerca del límite. También les pasa a dos clínicos entre sí.
4. **No medir y decirlo.** Es aceptable: el usuario recurre a su método habitual.

## 3. Criterios de aceptación

| Id | Criterio | Cómo se mide | Umbral |
|---|---|---|---|
| B1 | Coincide con un clínico tanto como dos clínicos entre sí. Se decide **por separado** para el resalte y para el solapamiento | κ con lo que escribieron dos clínicos de [Bite2Text](../research/dataset-bite2text.md), en casos cuya mordida nadie ha mirado y en una sola ejecución ([la nota](../research/mordida.md)) | El límite inferior de la diferencia, por encima de −0,10 |
| B2 | Nada sin medir en silencio | Todo caso que no se puede medir dice por qué, y cuenta como desacuerdo en B1 | Todos |
| B3 | Exactitud en milímetros | Contra lo que mide un especialista con calibre o en su visor, sin ver el resultado | **Por fijar con el especialista antes de medir** |

B1 compara palabras, porque Bite2Text no trae milímetros. Que se cumpla no dice nada de B3.

## 4. Estado frente a los criterios

| Id | Estado |
|---|---|
| B1 | **Resalte: cumple**, con el límite en −0,027 (374 casos). **Solapamiento: no cumple**, en −0,155 (369 casos). Una sola ejecución, el 31 de diciembre de 2026 ([la nota](../research/mordida.md), §6). El solapamiento tendrá otra, con límites nuevos, casos que nadie ha mirado y [su criterio ya fijado](../research/mordida.md#9-segundo-intento-del-solapamiento). |
| B2 | Cumple: 3 de 376 casos sin medir, los tres con su motivo. |
| B3 | **Sin umbral ni datos.** Hace falta un especialista que mida. |

## 5. Encuadre regulatorio

El de la [versión 0.1](uos-uso-previsto-v0.1.md#5-encuadre-regulatorio): uso investigacional, sin
diagnóstico, y esta ficha no determina la clasificación del sistema.
