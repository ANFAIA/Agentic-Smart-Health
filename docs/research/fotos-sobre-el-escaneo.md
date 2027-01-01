# Las fotos del paciente, sobre los dientes de su escaneo

> **En una frase:** cada foto se coloca sobre el escaneo por la forma de los dientes, y el modelo lleva sus píxeles en vez
> de tres tonos por diente.
>
> **Estado (2027-01-01):** hecho y probado con 192 pacientes, y con los criterios fijados (§6). Falta medirlo con los 120 del
> examen, cuyas fotos no ha abierto nadie.
>
> **Qué es esto y qué no.** Se mide si cada color cae en su diente y si lo pintado se parece a la foto. No sirve para decidir
> un tono en la clínica: ninguna foto trae con qué comparar la luz. No es ninguna validación clínica.

## 1 · Qué cambia

Hasta ahora ([nota](color-de-las-fotos.md)), con fotos de pacientes:

- **Casi ninguna servía.** Daban color 94 de 830, y 81 de 153 bocas se quedaban sin ninguno. De las caras de masticar y de la
  arcada de abajo, nada.
- **Lo que llegaba al modelo no era la foto**, sino un tono por cada tercio del diente. Ni manchas, ni empastes, ni encía.

Ahora el programa busca desde dónde se hizo cada foto. Cada punto del escaneo lleva el color del píxel que se ve desde él.

## 2 · Cómo se hace

El código está en `gaussian_engine`: `dientes_foto`, `camara_foto`, `foto_real` y `apariencia_foto`.

1. **Leer la foto.** Una red dibuja cada diente y le pone un número. Ha aprendido con las fotos que marcó un ortodoncista
   ([IOP-Compass](dataset-iop-compass.md)). En una foto hecha con un espejo no puede saber de qué lado es cada diente, y por
   eso de qué lado es lo decide después el escaneo.
2. **Buscar la cámara.** El programa prueba a mirar el escaneo desde todas partes, hasta que el borde de cada diente cae
   sobre el contorno que dibujó la red. Los números solo dicen por dónde empezar. Cada arcada se busca por su lado y, si están
   las dos, también juntas.
3. **Decidir si la foto vale.** Vale si cumple todo esto. Si no, no da color y se dice por qué.
   - Los dientes caen en su sitio: los que mejor caen, seis de cada diez, no se apartan de media más de
     0,19 mm <!--const:JUNTAS_MAXIMO_MM--> con las dos arcadas juntas,
     0,18 mm <!--const:MASTICAR_MAXIMO_MM--> si es la foto de una cara de masticar y
     0,125 mm <!--const:CADA_UNA_MAXIMO_MM--> si de frente o de lado solo encaja una.
   - Con la foto en espejo caen al menos 1,15 veces peor. <!--const:VENTAJA_ESPEJO-->
   - Hay al menos 5 dientes <!--const:MINIMO_FIRMES--> en su sitio y con el mismo número en la foto y en el escaneo.
   - No está girada más de 45 grados.
4. **Decidir qué dientes se pintan.** Solo los que llevan el mismo número en la foto y en el escaneo y cuyo borde no se aparta
   más de 0,5 mm. <!--const:DIENTE_MAXIMO_MM--> Tampoco cuando la cámara se calcula sin ese diente: así nadie se da la razón a
   sí mismo.
5. **Coger el píxel.** No se coge si otra parte de la boca está delante, si la superficie se ve de canto, si está a menos de un
   cuarto de milímetro de otro diente o si brilla por el flash. De la encía se coge la que rodea a los dientes.
6. **Igualar la luz.** Al fondo de la boca llega menos flash. Se busca una luz que cambie despacio a lo ancho de cada foto y que
   explique por qué el mismo trozo de diente sale distinto en dos fotos. Un diente más oscuro que los de al lado sigue saliendo
   más oscuro.
7. **Juntar.** Manda la foto que ve cada punto más de frente. Lo que no se ve en ninguna lleva el color de lo más cercano de su
   diente, y un diente que no sale en ninguna, la mediana de los demás. No es su color, y se dice.
8. **Pintar.** Cada punto es una gaussiana plana, tumbada en la superficie y separada de la siguiente
   0,17 mm <!--const:PASO_DIENTE_MM--> en los dientes. No se entrena nada.

Los pesos de la red no se publican: los datos con los que aprendió no dejan usarlos para vender. Sin ellos el programa hace lo
de antes y lo dice.

## 3 · Con quién

Con [Bite2Text](dataset-bite2text.md): de cada paciente, sus dos escaneos en mordida y cinco fotos tal como las entregó la
clínica, a veces en espejo. Los dientes de los escaneos los numeró el modelo del programa, sin decirle cuáles faltan. La
respuesta es lo que marcó el ortodoncista en esas mismas fotos: qué diente es cada píxel.

| | Pacientes | Para qué |
|---|---:|---|
| Entrenar | 618 | Que la red aprenda. Solo las fotos |
| Diseño | 192 | Elegir todo lo demás. La red no los ha visto |
| Examen | 120 | Medir una sola vez |
| Reserva | 60 | Nada. Queda cerrada |

El examen y la reserva se sortearon el 1 de enero de 2027, antes de entrenar nada, entre los que no tenían ninguna foto
abierta. Las huellas están en [`scripts/fotos_iop.py`](../../scripts/fotos_iop.py). El ortodoncista marcó 300 pacientes desde
cero y los demás corrigiendo a un modelo, pero los autores no dicen cuáles. Por eso el examen es al azar.

## 4 · Cómo se mide

**De quién es cada píxel.** De cada diente pintado se mira dónde se cogió cada uno de sus píxeles y qué diente puso ahí el
ortodoncista. Está mal si menos de la mitad son suyos. Una foto está mal puesta si lo están más de la mitad de sus dientes.

**Las que no deben dar color.** Cada foto se lee además en espejo, del revés y con el escaneo de otro paciente. Y todo ello
tres veces: con las dos arcadas y con una sola, que es lo normal en un caso.

**Si cae en su sitio.** Lo que se aparta el borde del diente del escaneo del borde que dibujó el ortodoncista. Dentro va
también lo que se equivoca él.

**Cuando quien se equivoca es la respuesta.** Los autores voltearon algunas fotos que creyeron en espejo, y tres de las del
diseño estaban bien. En esas, los números del ortodoncista son los del otro lado. Lo decide una regla: la voltearon ellos y, con
los contornos del ortodoncista, la foto como la entregó la clínica encaja en el escaneo y volteada encaja al menos una vez y
media peor en todas las arcadas que salen. De esas fotos no se cuenta de quién es cada píxel. Se dirá cuáles son y qué sale si se
cuentan.

**Si se parece a la foto.** Se pinta la arcada con todas las fotos menos una, y se mira desde la cámara de la que falta. Se
compara con esa foto, píxel a píxel, y se hace lo mismo con tres tonos por diente sacados de las mismas fotos, que es lo que
salía antes. A los dos se les da la misma luz que a la foto, suave, para que no gane el que mejor la imite.

## 5 · Lo visto en el diseño

PENDIENTE

## 6 · Qué tiene que cumplirse

PENDIENTE

## 7 · Lo que no se podrá afirmar

- **Que valga para otras fotos.** Son de un solo conjunto, todas hechas con las mismas cinco vistas.
- **Que el color sea el del diente.** Es el de la foto, con la luz igualada entre fotos y sin referencia de blanco.
- **Que la respuesta esté siempre bien.** La dio una sola persona, y en parte corrigiendo a un modelo.
- **Que a un dentista le sirva.** Nadie lo ha mirado.

## 8 · Lo que se propone

PENDIENTE

## 9 · Cómo se repite

PENDIENTE
