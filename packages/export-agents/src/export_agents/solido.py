"""Cerrar una malla abierta en un **sólido imprimible con base plana**.

Un escaneo intraoral es una **cáscara abierta**: mide la superficie que la cámara ve y
nada más. No tiene interior, no tiene fondo, y su borde es simplemente donde el clínico
dejó de escanear. Eso se ve perfectamente en pantalla —ya nos mordió una vez, cuando el
paladar salió como un agujero negro por pintar sólo la cara frontal— pero **no se
imprime**: un laminador necesita saber qué es dentro y qué es fuera, y una superficie sin
volumen no contesta esa pregunta.

Lo que este módulo hace es lo que un laboratorio hace a mano antes de imprimir: bajar el
borde del escaneo hasta un plano y taparlo. El resultado es un modelo que **asienta**, que
es la otra mitad del problema — una arcada con la base curva se cae de la bandeja.

**Lo que NO hace, y por qué se declara en vez de intentarlo.** No repara geometría mala:
no suelda vértices duplicados, no arregla caras invertidas ni resuelve aristas
no-manifold. Si la malla de entrada tiene esos defectos, salen del otro lado. Lo que sí
hace es **medir** si el resultado es estanco y si todas sus caras miran hacia fuera, y
decirlo: las dos cosas se comprueban contando aristas, no se afirman.

**Los agujeros se tapan donde están; el borde grande baja al plano.** Un escaneo real trae
varios lazos de borde: el grande es la apertura del modelo y los demás son huecos que la
cámara no llegó a ver. Bajarlos todos al plano produciría chimeneas absurdas atravesando
el modelo. Si el escaneo viene en dos trozos grandes, cada uno tiene su apertura; si ya trae
su base y le falta un pinchazo, ninguna.

**Un borde puede tocarse a sí mismo.** Dos huecos que comparten un vértice, o uno pegado a
la apertura, son un ocho y no dos anillos. Hay escaneos con miles de esos cruces, y
seguirlos como si fueran un anillo solo dejaba la arcada abierta.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

# Cuánto se separa el plano de la base del punto más bajo del borde, en milímetros. No es
# estético: pegado al borde, la falda sale con triángulos degenerados justo donde la malla
# ya es irregular. Dos milímetros dan una pared con la que el laminador trabaja y no
# cambian la altura útil del modelo.
HOLGURA_BASE_MM = 2.0

# Cuánto tiene que medir el borde más largo de un trozo, en milímetros, para ser su apertura y
# bajar al plano. Por debajo no es una arcada: es un pinchazo en un modelo que ya venía con su
# base, y bajarlo lo dejaba de pie sobre una aguja, o un diente suelto. En 1.992 escaneos de
# Bite2Text ninguna arcada baja de 170 mm. No se cuenta en aristas porque la boca entera son
# 300 en un escáner y 10.000 en otro.
APERTURA_MINIMA_MM = 60.0

# A partir de qué contorno se avisa de lo que se ha tapado: ahí hay una superficie que el
# escáner no midió, del tamaño de un diente.
TAPADO_GRANDE_MM = 20.0


def _lados(caras: np.ndarray) -> np.ndarray:
    """Los tres lados de cada cara, en el sentido en que ella los recorre. `(3F, 2)`."""
    return np.concatenate([caras[:, [0, 1]], caras[:, [1, 2]], caras[:, [2, 0]]])


def lazos_de_borde(caras: np.ndarray) -> list[list[int]]:
    """Los lazos de aristas abiertas, cada uno como una lista ordenada de vértices.

    Una arista de borde pertenece a **una sola** cara. Se encadenan en el sentido en que la
    cara las recorre, así que quien las tape al revés deja todas las caras mirando al mismo
    lado. Cuando el camino vuelve a pasar por un vértice, ese anillo se separa: ningún lazo
    repite vértice. Se devuelven de mayor a menor, y el primero es la apertura del modelo.

    Si la malla trae caras del revés, en algún vértice puede entrar más de lo que sale. Ese
    tramo se devuelve igual, abierto, y quien llama lo ve al contar aristas.
    """
    lados = _lados(caras)
    _, cual, cuenta = np.unique(
        np.sort(lados, axis=1), axis=0, return_inverse=True, return_counts=True
    )
    salidas: dict[int, list[int]] = defaultdict(list)
    for a, b in lados[cuenta[cual.ravel()] == 1].tolist():
        salidas[a].append(b)

    lazos: list[list[int]] = []
    for inicio in list(salidas):
        camino, sitio = [inicio], {inicio: 0}
        while salidas.get(camino[-1]):
            siguiente = salidas[camino[-1]].pop()
            if siguiente not in sitio:
                sitio[siguiente] = len(camino)
                camino.append(siguiente)
                continue
            corte = sitio[siguiente]
            lazos.append(camino[corte:])
            for v in camino[corte + 1 :]:
                del sitio[v]
            del camino[corte + 1 :]
        if len(camino) > 1:
            lazos.append(camino)
    return sorted(lazos, key=len, reverse=True)


def _cruz2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Producto vectorial en 2D. numpy 2 dejó de hacerlo con `np.cross`."""
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def _area_con_signo(xy: np.ndarray) -> float:
    """Área con signo del polígono. Positiva = antihorario."""
    x, y = xy[:, 0], xy[:, 1]
    return float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum() / 2.0)


def _tapa_plana(contorno: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Triangula el polígono `contorno` (ya plano) por **recorte de orejas**.

    Las caras recorren el contorno en el orden en que viene.

    ⚠️ **La propiedad que hace falta aquí no es la calidad de los triángulos: es que la
    frontera de la tapa sea EXACTAMENTE el anillo del contorno**, para que cada arista de
    la base la compartan la falda y la tapa y el sólido cierre. El recorte de orejas lo
    garantiza por construcción —consume el polígono arista a arista— y una triangulación
    de Delaunay filtrada por par-impar no.

    Está medido sobre un caso real, y por eso está escrito: el contorno de un escaneo
    intraoral proyectado sobre el plano de la base **se autointersecta**, 136 veces sobre
    3.978 segmentos. La arcada es una banda en herradura y su borde da 0,001 vueltas
    alrededor de su propio centroide, no una. Con esos pliegues, el filtro par-impar
    clasifica mal por los dos lados y deja 597 aristas abiertas dentro de la tapa; el
    recorte de orejas deja cero.

    Los pliegues no desaparecen: la tapa queda geométricamente mal en esos 136 sitios, que
    son dobleces de décimas de milímetro en el borde del escaneo. Cerrada y con defectos
    submilimétricos se imprime; abierta no se imprime de ninguna manera.
    """
    n = len(contorno)
    if n < 3:
        return np.empty((0, 3), dtype=np.int64)

    xy = np.column_stack([contorno @ u, contorno @ v])
    orden = list(range(n))
    del_reves = _area_con_signo(xy) < 0.0
    if del_reves:
        # Se trabaja siempre en antihorario para que «convexo» sea un signo y no dos casos.
        orden.reverse()

    vivos = orden
    caras: list[tuple[int, int, int]] = []
    forzadas = 0
    while len(vivos) > 3:
        idx = np.asarray(vivos)
        cruz = _cruz2(xy[idx] - xy[np.roll(idx, 1)], xy[np.roll(idx, -1)] - xy[np.roll(idx, 1)])
        # ⚠️ La prueba de contención se hace SÓLO contra los vértices reflejos, y no es un
        # atajo: un convexo nunca puede caer dentro de una oreja de este polígono, así que
        # probar contra todos multiplica el coste por n sin cambiar el resultado. Con el
        # contorno de un escaneo —cuatro mil vértices— esa diferencia es la que separa
        # segundos de horas.
        reflejos = idx[cruz <= 0.0]
        elegido = -1
        for k in np.flatnonzero(cruz > 0.0):
            i, j, sig = idx[k - 1], idx[k], idx[(k + 1) % len(idx)]
            fuera = reflejos[(reflejos != i) & (reflejos != j) & (reflejos != sig)]
            if len(fuera):
                a, b, c = xy[i], xy[j], xy[sig]
                p = xy[fuera]
                dentro = (
                    (_cruz2(b - a, p - a) >= 0)
                    & (_cruz2(c - b, p - b) >= 0)
                    & (_cruz2(a - c, p - c) >= 0)
                )
                if bool(dentro.any()):
                    continue
            elegido = int(k)
            break
        if elegido < 0:
            # Un polígono que se autointersecta puede quedarse sin orejas legítimas. Se
            # corta la menos mala —la de mayor giro a la izquierda— en vez de abandonar:
            # abandonar deja el sólido abierto, que es el único fallo que no se tolera.
            elegido = int(np.argmax(cruz))
            forzadas += 1
        i, j, sig = idx[elegido - 1], idx[elegido], idx[(elegido + 1) % len(idx)]
        caras.append((int(i), int(j), int(sig)))
        vivos.pop(elegido)
    caras.append((vivos[0], vivos[1], vivos[2]))
    tapa = np.asarray(caras, dtype=np.int64)
    return tapa[:, ::-1].copy() if del_reves else tapa


def _abanico(lazo: list[int], centro_idx: int) -> np.ndarray:
    """Tapa un hueco con un abanico desde un vértice nuevo en su centro.

    Vale para huecos de escaneo —casi siempre decenas de aristas, casi planos y casi
    convexos— y no valdría para la apertura del modelo, que es una herradura. Recorre el
    borde al revés que el escaneo, para que sus caras miren al mismo lado.
    """
    a = np.array(lazo)
    return np.column_stack([np.roll(a, -1), a, np.full(len(a), centro_idx)])


def volumen_con_signo(posiciones: np.ndarray, caras: np.ndarray) -> float:
    """Volumen con signo por el teorema de la divergencia. Negativo = normales adentro.

    Sirve para orientar el sólido de una vez: una malla cerrada y con bobinado
    consistente encierra volumen positivo si sus normales miran hacia fuera. No arregla
    un bobinado **inconsistente** —ahí el número no significa nada— y por eso quien
    llama comprueba antes que la malla sea estanca.
    """
    a, b, c = (posiciones[caras[:, i]] for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def es_estanca(caras: np.ndarray) -> bool:
    """¿Tiene pareja cada cara en cada arista? Es la definición imprimible.

    Se **cuenta**, no se supone: «cerrado» es la propiedad que decide si un laminador
    puede rellenar el interior, y afirmarla sin comprobarla es exactamente el tipo de
    promesa que este proyecto no hace.

    Lo normal son dos caras por arista. Con cuatro, la superficie se toca a sí misma a lo
    largo de ella, pero no queda ninguna suelta.
    """
    _, cuenta = np.unique(np.sort(_lados(caras), axis=1), axis=0, return_counts=True)
    return bool((cuenta % 2 == 0).all())


def mira_a_un_lado(caras: np.ndarray) -> bool:
    """¿Miran todas las caras al mismo lado? En una malla estanca, dos caras vecinas
    recorren su arista en sentidos contrarios: si no hay tantas de ida como de vuelta, alguna
    está del revés."""
    lados = _lados(caras)
    _, cual = np.unique(np.sort(lados, axis=1), axis=0, return_inverse=True)
    return not np.bincount(cual.ravel(), np.where(lados[:, 0] < lados[:, 1], 1, -1)).any()


def _aperturas(
    lazos: list[list[int]], contornos: list[float], caras: np.ndarray, n_vertices: int
) -> list[int]:
    """Qué lazos bajan al plano: el más largo de cada trozo suelto, si es grande."""
    pares = _lados(caras)
    _, trozo = connected_components(
        coo_matrix((np.ones(len(pares)), pares.T), shape=(n_vertices, n_vertices)), directed=False
    )
    vistos: set[int] = set()
    abren = []
    for i in np.argsort(contornos)[::-1].tolist():
        t = int(trozo[lazos[i][0]])
        if t not in vistos and contornos[i] > APERTURA_MINIMA_MM:
            abren.append(i)
        vistos.add(t)
    return abren


def cierra_en_solido(
    posiciones: np.ndarray,
    caras: np.ndarray,
    *,
    hacia_las_coronas: np.ndarray,
    holgura_mm: float = HOLGURA_BASE_MM,
) -> tuple[np.ndarray, np.ndarray, dict[str, int | bool | float]]:
    """Cáscara abierta → sólido con base plana al otro lado de las coronas.

    ⚠️ **El eje que hay que pasar es el OCLUSAL —hacia dónde muerde la pieza— y no el
    superior.** En un maxilar son opuestos, y confundirlos no produce un modelo torcido:
    produce uno **al revés**. Medido sobre un caso real, con el eje superior el plano caía
    en −9,82 mm cuando las coronas llegaban a −7,82, así que la falda bajaba por delante
    de los dientes y los envolvía en una caja en vez de cerrar por el lado del hueso.

    La base va perpendicular a ese eje y **al extremo contrario**: un modelo se apoya por
    donde estaba el hueso y muerde por el otro lado. Y el eje se mide (ver
    `anatomia.marco_anatomico`), no se supone — el Z de un escaneo es el que tenía la
    máquina y no significa nada.

    Devuelve `(posiciones, caras, informe)`. El informe lleva lo que se hizo y —lo que
    importa— si el resultado es realmente estanco y si todas sus caras miran hacia fuera.
    """
    pos = np.asarray(posiciones, dtype=np.float64)
    car = np.asarray(caras, dtype=np.int64)
    # Una cara con dos vértices iguales no tiene superficie y cuenta dos veces la misma
    # arista. Algún escáner las escribe, y con una sola la arcada ya no parecía cerrada.
    car = car[(car != np.roll(car, 1, axis=1)).all(axis=1)]
    n = np.asarray(hacia_las_coronas, dtype=np.float64)
    n = n / np.linalg.norm(n)

    lazos = lazos_de_borde(car)
    if not lazos:
        return pos, car, {
            "ya_cerrada": True, "estanca": es_estanca(car), "orientada": mira_a_un_lado(car),
        }

    # Dos ejes cualesquiera perpendiculares al eje oclusal: sólo hacen falta para triangular
    # la tapa en 2D, así que su orientación en el plano da igual mientras sean ortogonales.
    auxiliar = np.array([1.0, 0.0, 0.0])
    if abs(auxiliar @ n) > 0.9:
        auxiliar = np.array([0.0, 1.0, 0.0])
    u = np.cross(n, auxiliar)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)

    contornos = [
        float(np.linalg.norm(pos[x] - pos[np.roll(x, -1)], axis=1).sum()) for x in lazos
    ]
    abren = _aperturas(lazos, contornos, car, len(pos))
    huecos = [x for i, x in enumerate(lazos) if i not in abren]
    tapados = [mm for i, mm in enumerate(contornos) if i not in abren]

    altura_base = float((pos @ n).min() - holgura_mm)
    nuevas_pos = [pos]
    nuevas_car = [car]
    desplazamiento = len(pos)

    # Todo lo que se añade recorre el borde al revés que el escaneo. Si no, la falda y la
    # tapa miran hacia dentro aunque ninguna arista quede suelta.
    for apertura in (lazos[i] for i in abren):
        # --- la falda: cada arista del borde baja hasta el plano -------------- #
        borde = pos[apertura]
        proyectado = borde - np.outer((borde @ n) - altura_base, n)
        nuevas_pos.append(proyectado)
        a = np.array(apertura)
        b = np.roll(a, -1)
        a2 = np.arange(len(a)) + desplazamiento
        b2 = np.roll(a2, -1)
        nuevas_car.append(np.column_stack([b, a, a2]))
        nuevas_car.append(np.column_stack([b, a2, b2]))

        # --- la tapa: el contorno ya proyectado, triangulado en el plano ------ #
        nuevas_car.append(_tapa_plana(proyectado, u, v)[:, ::-1] + desplazamiento)
        desplazamiento += len(a)

    # --- los huecos de escaneo: abanico donde están -------------------------- #
    for hueco in huecos:
        centro = pos[hueco].mean(axis=0)
        nuevas_pos.append(centro[None, :])
        nuevas_car.append(_abanico(hueco, desplazamiento))
        desplazamiento += 1

    fuera_pos = np.concatenate(nuevas_pos)
    fuera_car = np.concatenate(nuevas_car)

    estanca = es_estanca(fuera_car)
    orientada = mira_a_un_lado(fuera_car)
    volumen = volumen_con_signo(fuera_pos, fuera_car)
    if estanca and orientada and volumen < 0.0:
        # Normales hacia dentro: se invierte el bobinado de TODA la malla de una vez. Sólo
        # tiene sentido si es estanca y todas miran al mismo lado: si no, el signo del
        # volumen no significa nada y voltear no arregla nada.
        fuera_car = fuera_car[:, ::-1].copy()
        volumen = -volumen

    return fuera_pos, fuera_car, {
        "estanca": estanca,
        "orientada": orientada,
        "aristas_borde_antes": sum(len(x) for x in lazos),
        "lazos": len(lazos),
        "aperturas": len(abren),
        "huecos_tapados": len(huecos),
        "tapados_grandes": sum(mm > TAPADO_GRANDE_MM for mm in tapados),
        "tapado_mayor_mm": round(max(tapados, default=0.0), 1),
        "caras_anadidas": int(len(fuera_car) - len(car)),
        "volumen_mm3": round(volumen, 1),
        "altura_base_mm": round(altura_base, 2),
    }
