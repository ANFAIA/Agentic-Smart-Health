# ¿De qué diente es cada punto del CBCT? Medido en pacientes simulados

> **En una frase:** con la boca cerrada, uno de cada cuatro puntos del CBCT con número llevaba el del diente
> de enfrente, y a las raíces más largas se les cortaba la punta. Los dos fallos están corregidos.
>
> **Qué es esto y qué no.** Es el mismo simulador con el que se midió el registro
> ([`registro-simulado.md`](registro-simulado.md)): las coronas son de escaneos reales, y las raíces, el
> hueso y la imagen los ponemos nosotros. Por eso se sabe de qué diente es cada punto. No es una
> validación clínica, y no dice si la raíz de una persona acaba donde decimos.

## 1 · Los dos fallos

Salieron el 2026-12-31 al recorrer el programa entero con un paciente simulado: la capa «Raíces» de una
arcada de arriba enseñaba coronas de abajo.

**El número.** El CBCT no sabe qué diente es cada cosa. El número lo pone la corona escaneada más cercana,
y el escaneo es de una sola arcada. Con la boca cerrada, los dientes de enfrente quedan pegados a los
escaneados: sus cúspides entran en los surcos, y los incisivos de abajo suben por detrás de los de arriba.
Ya había una cota de 3 mm hacia la boca, y no basta. Cada fichero de diente arrastraba un trozo del de
enfrente, y el aviso de «raíz más larga de lo que su tipo admite» saltaba sin que la raíz fuera larga.

No es cosa del simulador: en el contenedor que había del caso B, que es real, el 31 % de los puntos con
número queda por fuera del escaneo.

**Las puntas.** El programa se queda con la zona de los dientes: busca el esmalte y deja 12 mm alrededor.
La raíz de un canino mide unos 17.

## 2 · El arreglo

- **Por fuera de lo que midió el escáner no hay diente de esa arcada.** Un punto que queda a más de medio
  milímetro por fuera del escaneo, encía incluida, no lleva número. Medio milímetro es algo más que un vóxel
  de CBCT dental (0,3) y bastante más de lo que falla el registro (0,14 de mediana). Lo que se queda sin
  número sigue en el CBCT, sin nombre.
- **Hacia la raíz no se mira.** Si el punto está a menos de 45° de la dirección de la raíz, el escáner no
  pudo verlo: la raíz palatina de un molar de arriba se abre más que su corona.
- **Hacia dónde va la raíz se mide mejor.** Se tomaba del centro de las coronas al de la encía. Como la
  encía escaneada no rodea los dientes por igual (arriba, entra el paladar), se desviaba entre 22 y 58
  grados. Ahora es el eje con el que muerden los dientes, el mismo que usan las vistas.
- **El recorte deja 20 mm por arriba y por abajo**, y 8 a los lados, donde las raíces apenas se salen de
  las coronas. Con eso entran más puntos, así que el tope sube de 1,5 a 2 millones: caben enteras las dos
  arcadas de un CBCT de 0,3 mm.
- **De paso:** la probabilidad de cada punto se leía en el corte de arriba la mitad de las veces, por un
  redondeo. Ahora se lee en el suyo.

## 3 · Qué se mide

[`scripts/numero_simulado.py`](../../scripts/numero_simulado.py) pasa los dos escaneos de cada paciente por
la ingesta, el registro y la segmentación de `caso_completo.py`, sin cambiar nada. Después mira en qué
diente cae de verdad cada punto con número, corona y raíz. Un punto es de un diente si está dentro, o a
menos de 0,2 mm. Se numera dos veces sobre los mismos puntos: como ahora y como antes.

Dos aclaraciones:

- **El número bueno es el que el escaneo le puso a ese diente.** Donde falta una pieza, el modelo que numera
  el escaneo puede correr los números, y eso ya tiene [su medida](numeracion-con-huecos.md).
- **El simulador deja asomar un poco de diente por fuera del escaneo**, hasta el 4,5 % de sus puntos en un
  paciente. Ahí el escáner midió aire, así que no se cuenta como diente. Se mira con la misma regla y el
  escaneo en su sitio de verdad. Por eso se da también la cifra sin descontar nada.

**Los criterios, fijados antes de medir.** Se mide una vez, en los doce pacientes de `apartados-2`, que son
24 escaneos. Ese grupo ya se usó para medir el registro, y nunca para esto.

| | Qué | Se cumple si |
|---|---|---|
| **N1** | El diente de enfrente no se cuela | en el peor escaneo, como mucho el 3 % de los puntos con número son de la otra arcada |
| **N2** | No se pierde nada del diente propio | en el peor escaneo, los puntos del diente que llevan su número bajan como mucho 0,5 puntos porcentuales |
| **N3** | Las raíces entran enteras | la punta de todas las raíces de los doce pacientes, las dos arcadas, queda dentro del recorte |
| **N4** | El registro sigue en su sitio con el recorte nuevo | en los 24 escaneos, el peor punto de corona queda a 1,5 mm o menos |

El 3 % separa dos cosas distintas. La holgura de medio milímetro deja una película donde los dientes se
tocan, que en los pacientes de diseño no pasa del 1,6 %. Un trozo de diente de enfrente, como los que se
veían, suma por lo menos otro 2 %.

Se da también, sin que decida nada: cuántos dientes salen más largos de lo que su tipo admite, que es lo que
hace saltar el aviso, y qué puntas cortaba el recorte de antes.

## 4 · Con qué se ha construido

Los seis pacientes de diseño, doce escaneos. Con ellos se eligió todo lo de arriba, así que esta tabla no
prueba nada: dice de dónde se partía.

| | Antes | Ahora |
|---|---:|---:|
| Puntos con número que son de la otra arcada, mediana | 24,2 % | 0,6 % |
| Lo mismo, en el peor escaneo | 27,8 % | 1,6 % |
| Puntos con número que son del diente que dicen, mediana | 61,1 % | 82,3 % |
| Dientes que salen demasiado largos | 119 | 21 |
| Pacientes con alguna punta de raíz cortada | 6 de 6, hasta 5,2 mm | ninguno |

**Lo que se probó y se dejó:**

- **0,8 mm de holgura**, lo peor que dejó una corona el registro en 24 escaneos: duplica lo que se cuela.
- **Mirar solo la superficie de las coronas**, sin la encía. En un paciente donde el escaneo venía mal
  etiquetado se perdían 2,7 puntos porcentuales de los del diente: al lado de una corona a medio etiquetar,
  su propia mitad queda «por fuera».
- **La normal de un solo vértice.** Uno torcido, en el borde de un escaneo, dejaba pasar 4.207 puntos del
  diente de enfrente. Ahora se promedian las de medio milímetro alrededor.
- **Quitar la excepción de los 45°.** Se perdían las raíces que se abren, y con ellas 8 puntos porcentuales
  en un paciente.
