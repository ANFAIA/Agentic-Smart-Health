package main

// Marcos y registros (§3.2): matrices 4×4 por filas, puntos en columna, p_B = T · p_A.

import (
	"math"
	"strings"
)

type mat [16]float64
type vec [3]float64

var identidad = mat{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1}

func (a mat) por(b mat) (r mat) {
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			for k := 0; k < 4; k++ {
				r[4*i+j] += a[4*i+k] * b[4*k+j]
			}
		}
	}
	return
}

func (a mat) aplica(p vec) (r vec) {
	for i := 0; i < 3; i++ {
		r[i] = a[4*i]*p[0] + a[4*i+1]*p[1] + a[4*i+2]*p[2] + a[4*i+3]
	}
	return
}

func (a mat) traspuesta() (r mat) {
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			r[4*j+i] = a[4*i+j]
		}
	}
	return
}

func (a mat) det3() float64 {
	return a[0]*(a[5]*a[10]-a[6]*a[9]) - a[1]*(a[4]*a[10]-a[6]*a[8]) + a[2]*(a[4]*a[9]-a[5]*a[8])
}

// inversa de una transformación afín. La rotación se invierte de verdad, no se traspone: una escrita
// con tres decimales no es del todo ortogonal.
func (a mat) inversa() mat {
	d := a.det3()
	if d == 0 {
		return identidad
	}
	c := func(i, j, k, l int) float64 { return (a[i]*a[j] - a[k]*a[l]) / d }
	r := mat{
		c(5, 10, 6, 9), c(2, 9, 1, 10), c(1, 6, 2, 5), 0,
		c(6, 8, 4, 10), c(0, 10, 2, 8), c(2, 4, 0, 6), 0,
		c(4, 9, 5, 8), c(1, 8, 0, 9), c(0, 5, 1, 4), 0,
		0, 0, 0, 1}
	t := r.aplica(vec{a[3], a[7], a[11]})
	r[3], r[7], r[11] = -t[0], -t[1], -t[2]
	return r
}

func (a mat) distancia(b mat) (m float64) {
	for i := range a {
		if d := math.Abs(a[i] - b[i]); d > m || math.IsNaN(d) {
			m = d
		}
	}
	return
}

type registro struct {
	o             objeto
	id, src, dst  string
	t             mat
	finita, listo bool
}

// noRigida dice qué le falta a una matriz para ser rígida, con la tolerancia de la comprobación 15.
func (r registro) noRigida(espejoPermitido bool) string {
	const tol = 2e-3
	if !r.finita {
		return "tiene números que no son finitos"
	}
	t := r.t
	for i, w := range []float64{0, 0, 0, 1} {
		if math.Abs(t[12+i]-w) > 1e-6 {
			return "su última fila no es 0 0 0 1"
		}
	}
	for i := 0; i < 3; i++ {
		for j := i; j < 3; j++ {
			s := t[4*i]*t[4*j] + t[4*i+1]*t[4*j+1] + t[4*i+2]*t[4*j+2]
			w := 0.0
			if i == j {
				w = 1
			}
			if math.Abs(s-w) > tol {
				return "no es una rotación: R·Rᵀ se aparta de la identidad más de 2e-3"
			}
		}
	}
	if t.det3() < 0 && !espejoPermitido {
		return "es un espejo, y ninguno de sus dos marcos declara la otra mano"
	}
	return ""
}

type camino struct {
	ids []string
	t   mat
}

// caminos da todos los que van de un marco al canónico sin repetir marco.
func (c *caso) caminos(desde string) []camino {
	var sale []camino
	visto := map[string]bool{}
	var anda func(en string, ids []string, t mat)
	anda = func(en string, ids []string, t mat) {
		if len(sale) >= 5000 {
			return
		}
		if en == c.canon {
			sale = append(sale, camino{append([]string(nil), ids...), t})
			return
		}
		visto[en] = true
		for _, r := range c.regs {
			if !r.listo {
				continue
			}
			if r.src == en && r.dst != en && !visto[r.dst] {
				anda(r.dst, append(ids, r.id), r.t.por(t)) // el primer salto queda a la derecha
			}
			if r.dst == en && r.src != en && !visto[r.src] {
				anda(r.src, append(ids, r.id), r.t.inversa().por(t))
			}
		}
		visto[en] = false
	}
	anda(desde, nil, identidad)
	return sale
}

// alCanonico toma el camino con menos registros y, si empatan, el de la secuencia de ids menor.
func (c *caso) alCanonico(desde string) (mat, bool) {
	cs := c.caminos(desde)
	if len(cs) == 0 {
		return identidad, false
	}
	m := cs[0]
	for _, x := range cs[1:] {
		if len(x.ids) < len(m.ids) || len(x.ids) == len(m.ids) && strings.Join(x.ids, "\x00") < strings.Join(m.ids, "\x00") {
			m = x
		}
	}
	return m.t, true
}
