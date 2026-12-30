# ¿A qué distancia de su sitio deja nuestro registro las coronas? Medido en un simulador

> **Estado (2026-12-30): tolerancias del parecido fijadas (§3); el resto, en construcción.**
>
> **Qué es esto y qué no.** Es un simulador. Se fabrica un paciente con dientes y encía de
> escaneos reales, se le hace un CBCT y un escaneo intraoral en el ordenador, y se le pasan al
> registro como si fueran de un caso. Como el paciente lo hemos puesto nosotros, se sabe
> exactamente dónde está cada corona y el error se mide sin nadie que marque puntos. Da el error
> **exacto** con anatomía real e imágenes **simuladas**: no es el error en un paciente vivo ni
> ninguna validación clínica.

Sustituye al modelo con bolas (PR #136): la pregunta es la misma y no hace falta comprar ni
escanear nada.

## 1 · La pregunta

El registro CBCT↔escáner tiene medidas de precisión (cuánto se mueve la pose al cambiar el umbral,
el arranque o la semilla) y ninguna de exactitud. Las que hay con verdad conocida son de un maniquí
de elipsoides, sin inclinación de la cabeza, sin metal y sin los fallos propios de un CBCT. La
pregunta es cuánto se aparta cada corona de su sitio con anatomía real, y si lo que el programa
declara como incertidumbre cubre ese error.

## 2 · El paciente

**Coronas y encía de Poseidon3D** ([ficha](dataset-poseidon3d.md)), no de Bite2Text:

- Trae el número de cada pieza y su límite con la encía puestos por un clínico. En Bite2Text habría
  que ponerlos con nuestro propio modelo, y entonces los errores de ese modelo quedarían escondidos:
  la encía que confundiera con diente sería diente también en el CBCT simulado.
- Es CC BY 4.0: lo derivado se puede publicar.
- Lo que le falta es la arcada de enfrente, porque cada caso es de una sola. Se empareja una
  superior con una inferior de otro paciente y se cierran hasta que se tocan. Bite2Text, que sí trae
  las dos arcadas mordiendo, sirve para comprobar que la mordida que sale se parece a una real.

## 3 · Cuánto se tiene que parecer el CBCT simulado a los de verdad

Fijado **antes de medir los dos CBCT del proyecto** y antes de simular nada.
[`scripts/parecido_cbct.py`](../../scripts/parecido_cbct.py) mide lo mismo, con el mismo código, en
las series reales y en las simuladas. La regla se probó antes con CBCT públicos (ToothFairy2) para
ver que mide lo que dice. Todo se compara a 0,3 mm de vóxel.

| Cifra | Cómo se mide | Cuánto se puede salir la mediana de los simulados del intervalo de los reales |
|---|---|---|
| Anchura del borde esmalte–aire | del 10 al 90 % del salto, sobre el perfil mediano | un 25 % |
| Sitio del borde a 1100, 1400 y 1900 | distancia de cada umbral a la mitad del salto | 0,1 mm |
| Ruido | desviación típica en tejido blando | 1,5 veces |
| Gris del esmalte | el máximo del perfil | 200 |
| Gris de la dentina | el perfil a 3 mm del borde | 200 |
| Gris del hueso cortical | el pico de los bordes de hueso, lejos del esmalte | 200 |

- **Por qué esas cifras.** Lo que mueve el registro es dónde cae el contorno del diente. 0,1 mm es
  la quinceava parte del límite de 1,5 mm, y no puede decidir nada. En un borde que sube 3000 grises
  o más en 0,7 mm, un esmalte 200 grises más claro mueve el contorno menos de 0,05 mm. El ruido
  pesa menos: el contorno se promedia entre miles de puntos.
- **1100, 1400 y 1900 son los umbrales del producto** (`fusion_agents.por_cortes`), no unos
  elegidos aquí.
- **Los parámetros del aparato que no se saben** (desenfoque, ruido, dispersión que queda después de
  corregirla, escala de grises) se ajustan a los dos CBCT reales **solo con los pacientes de
  diseño**, y se congelan. Después se comprueba con los pacientes apartados, sin volver a tocarlos.
- **Si alguna cifra se sale en los apartados, el resultado no vale** y se dice así.
- De los CBCT reales solo salen estas cifras. Ni imágenes, ni rutas, ni nombres.

**Enmienda 1, al medir los dos CBCT reales y antes de simular nada.** Las tolerancias no cambian;
cambia qué bordes se miden, porque la regla suponía dos cosas que en ellos no son verdad:

- **Casi no hay esmalte contra aire.** Son dos bocas cerradas, con los labios, las mejillas y la
  lengua contra los dientes: 3 bordes limpios en uno y 30 en el otro. Se miden los bordes de corona
  contra lo que tengan fuera, que casi siempre es tejido blando.
- **El esmalte no llega a 1800 en buena parte de la corona**, así que no se puede reconocer por el
  gris. Los bordes de corona se buscan ahora donde los pone el escaneo ya registrado, a 2 mm como
  mucho. En los simulados, donde los pone la verdad. El borde se centra en la imagen, así que un
  escaneo mal puesto no cambia la cifra.

Lo que dan los dos casos reales, y lo que se admite:

| Cifra | Reales | Se admite |
|---|---|---|
| Anchura del borde | 0,77 y 1,05 mm | 0,62–1,31 |
| Sitio del borde a 1100 | −0,17 y −0,08 mm | −0,27 a 0,02 |
| Sitio del borde a 1400 | −0,33 y −0,24 mm | −0,43 a −0,14 |
| Sitio del borde a 1900 | −0,47 y −0,23 mm | −0,57 a −0,13 |
| Ruido | 17 y 22 | 12–33 |
| Esmalte | 1422 y 1803 | 1222–2003 |
| Dentina | 1275 y 1479 | 1075–1679 |
| Hueso cortical | 994 y 1109 | 794–1309 |

El signo menos dice que el contorno cae hacia dentro del diente: a 1400, el umbral con el que
registra el producto, el diente se dibuja unos 0,3 mm más estrecho de lo que es por cada lado. Es
el primer sesgo que el simulador tiene que reproducir.
