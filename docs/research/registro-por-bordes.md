# Registrar el escáner por el borde de cada diente

> **Estado (2026-12-31): método congelado y criterios fijados (§4) antes de fabricar los pacientes que
> deciden. El resultado, en §5, cuando lo haya.**
>
> **Qué es esto y qué no.** Las cifras salen del simulador de
> [`registro-simulado.md`](registro-simulado.md): error exacto, con anatomía real e imágenes
> simuladas. No es el error en un paciente vivo ni ninguna validación clínica.

## 1 · Por qué fallan los registros de ahora

No es el arranque. En los doce escaneos de diseño se les dio la respuesta: el escaneo puesto en su sitio
exacto y a registrar desde ahí. Los dos se van de él.

| Error mediano en la corona (mm), y el peor punto de los doce | Tal cual | Puesto en la pose correcta | Y además, solo con la corona |
|---|---|---|---|
| `auto` con la serie completa: el ICP clásico | 25,6 (1,7–31,5); 71 | 5,3 (2,6–7,3); 11 | 1,9 (0,8–4,6); 8 |
| `auto` con huecos: por cortes | 4,2 (0,4–7,6); 10 | 1,1 (0,8–3,4); 5 | ya usa solo la corona |

- **El clásico registra todo el escaneo**, y la encía y el paladar no tienen pareja en el CBCT, que solo
  guarda tejido duro. Cada uno de esos vértices tira de la arcada hacia el hueso o el diente más
  cercano. Tal cual, además, casi siempre da la vuelta.
- **El de por cortes supone que el plano oclusal es horizontal** y corta una banda a una altura fija. Con
  la cabeza inclinada, delante y detrás entran partes distintas del diente. Y dibuja el contorno con un
  umbral fijo, que cae dentro del diente.
- **Los dos emparejan puntos**, y con pocos cortes, o con un contorno que no está donde debe, el error
  por punto se vuelve un desplazamiento de toda la arcada.

## 2 · Cómo registra este

[`fusion_agents.bordes`](../../packages/fusion-agents/src/fusion_agents/bordes.py) usa una sola medida:
cuánto baja el gris al cruzar la superficie de la corona de dentro afuera, de media en toda ella. Donde
la corona está en su sitio, su superficie es el borde de los dientes y el gris cae de golpe.

1. **Prueba todas las poses.** Gira la arcada alrededor de la orientación que dan sus códigos FDI
   (hasta 30 grados de cabeceo y 10 de ladeo y de giro) y, para cada giro, puntúa de una vez todos los
   sitios del volumen. No arranca de ninguno, así que no hay semilla ni mínimo en el que quedarse.
2. **Afina las ocho mejores**, mirando cada vez más de cerca. No hay ningún umbral.
3. **Gana la pose en que más baja.**

Solo usa la corona. Con una serie incompleta es lo mismo: al final solo cuenta lo que cae en un corte.

**Cuándo no se fía de sí mismo.** Pone la confianza a cero, y el caso va a revisión, si otra pose a más
de 2 mm encaja casi igual o si no encaja uno de cada tres dientes. Lo segundo es lo que pasa cuando el
escaneo es de otra persona.

**Lo que declara.** Suelta cada diente y mira cuánto se movería él solo. A eso le suma 0,25 mm, que es
lo que en los pacientes de diseño se desplaza la boca entera sin que se pueda ver en la imagen: sobre
todo, lo que se mueve el paciente durante la toma. Un diente que se iría a más de 1 mm sale con su
número, y uno que el CBCT no tiene, también.

**Lo que supone.** Que hay etiquetas FDI del escáner y que la cabeza está más o menos derecha. Sin
etiquetas se usa el registro de siempre, y se dice.

## 3 · Lo que ya se ha visto

Nada de esto decide: son los pacientes con los que se ha construido y los dos casos reales.

**Los seis pacientes de diseño** (doce escaneos):

| Serie | Dentro de 1,5 mm en toda la corona | Error mediano (mm) | Peor punto | Lo declarado cubre | Confianza |
|---|---|---|---|---|---|
| Completa | 12 de 12 | 0,15 (0,09–0,28) | 0,66 | 12 de 12 | 0,72–0,81 |
| Con huecos | 12 de 12 | 0,14 (0,08–0,29) | 0,63 | 12 de 12 | 0,70–0,79 |
| Con huecos más grandes (hasta 4,8 mm) | 12 de 12 | 0,16 (0,06–0,32) | 0,69 | 12 de 12 | 0,67–0,77 |

La primera versión emparejaba cada vértice con su borde, como un ICP. Con huecos grandes fallaba dos
de doce, una de ellas 4 mm hacia la raíz. De ahí salió buscar directamente dónde baja más el gris.

**El escaneo de otra persona.** Poniendo a cada paciente de diseño el escaneo de otro, el registro se
veta en 24 de 24. Con el suyo, en ninguno de 36. La idea de contar los dientes que no encajan vino de un
caso real; el límite, uno de cada tres, salió de aquí.

**Un caso real, el B**, solo cifras. No hay verdad con la que comparar, así que esto no dice el error:

| | La pose que se entregó | Esta |
|---|---|---|
| Lo que baja el gris al cruzar la corona, por mm | 78 | 748 |
| De la corona al esmalte (≥ 1800), mediana | 1,21 mm | 0,69 |
| De la corona al diente (≥ 1400), mediana | 0,78 mm | 0,46 |
| Dientes que no encajan | | ninguno de 12 |

Entre las dos hay 3,0 mm. En el otro caso real, el A, el registro se veta a sí mismo; está por aclarar por
qué, y hasta saberlo no se dan aquí sus cifras.

## 4 · Qué lo decide

Doce pacientes apartados que nadie ha abierto (`apartados-2`, 24 escaneos), con la serie completa y con
huecos. Cada escaneo se registra con `auto`, tal como está hoy, y con `bordes`. **Una sola ejecución**,
desde un commit limpio, y el resultado se escribe salga como salga.

| | Criterio | Se cumple si, con la serie completa y también con huecos |
|---|---|---|
| **S1** | El registro es aceptable | el peor punto de corona queda a 1,5 mm o menos en los 24 |
| **S2** | Lo que declara es honesto | lo declarado cubre el error mediano en 20 de 24 o más |
| **S3** | Avisa cuando falla | de los que fallan S1, al menos 9 de cada 10 salen con confianza por debajo de 0,7 |
| **S5** | Gana a `auto` | su error mediano es menor en 20 de 24 o más, y no saca del límite ningún escaneo que `auto` dejara dentro |

S1, S2 y S3 son los de [`registro-simulado.md`](registro-simulado.md) §5, con sus mismas reglas.

- **`auto` pasa a usar `bordes` si se cumplen S2, S3 y S5 en las dos series.** Si no falla ninguno, S3 no
  tiene nada que mirar y no lo impide. S1 dice además si llega al límite; no se exige para sustituir a
  uno que tampoco llega, pero si falla se dice.
- **Si falla cualquiera de esos tres, `auto` se queda como está** y `bordes` queda como opción.
- **Antes de abrir `apartados-2` se mira en `apartados-1`**, que para entonces ya está gastado. Si ahí
  falla algo se arregla, se apunta aquí como enmienda y se vuelve a congelar.
- **En los casos reales solo se comprueba que no empeora lo que ya se mide**: la distancia mediana de la
  corona al esmalte del CBCT, con el mismo programa para las dos poses. Ya se ha visto (§3), así que no
  cuenta como prueba.
- **Validez.** Nada vale si el CBCT simulado de estos pacientes se sale de lo admitido en
  [`registro-simulado.md`](registro-simulado.md) §3. Se comprueba antes de medir.

Si se cumple cada uno, y si `auto` cambia, lo dice el programa (`registro_simulado.py resume`).

## 5 · Resultado

*(pendiente)*

## 6 · Lo que no se podrá afirmar

Lo mismo que en [`registro-simulado.md`](registro-simulado.md) §6. Y además:

- **Que avise siempre que el escaneo sea de otra persona.** Se ha probado con doce arcadas cambiadas, y
  no con dos bocas parecidas ni con la misma persona años después.

## 7 · Cómo se repite

```bash
scripts/fabrica_simulados.sh apartados-2
D=data/processed/registro-simulado
uv run python scripts/parecido_cbct.py --reales SERIE_A SERIE_B --simulados $D/apartados-2/*/serie \
    --salida $D/parecido-2.json
uv run python scripts/registro_simulado.py mide $D/apartados-2/* --salida $D/medida-2 \
    --registros auto bordes --parecido $D/parecido-2.json
```
