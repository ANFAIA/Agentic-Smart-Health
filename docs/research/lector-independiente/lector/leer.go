package main

// Lo que pide `leer`: un punto del campo del CBCT, su gris según dos capas y el color de un diente.

import (
	"errors"
	"math"
	"path"
	"regexp"
	"sort"
	"strings"
)

const cualGaussiana = 1957

type lectura struct {
	Centro   *vec     `json:"centro_mm"`
	Gris     *float64 `json:"gris_field"`
	GrisFit  *float64 `json:"gris_field_fit"`
	Color    *vec     `json:"color_diente_11"`
	Veredict string   `json:"verdict"`
	Notas    []string `json:"notas,omitempty"`
}

func (c *caso) leer() lectura {
	l := lectura{Veredict: c.informe().Verdict}
	nota := func(s string) { l.Notas = append(l.Notas, s) }
	if l.Veredict == "error" {
		nota("el contenedor no es válido: estos valores no se pueden presentar como los de un caso válido (§1.4)")
	}
	if c.ilegible {
		return l
	}
	if c.rehusa != "" {
		nota(c.rehusa)
		return l
	}
	campoA := c.porURI["scene/field.ply"]
	var punto vec // en el marco del campo
	if campoA != nil && !campoA.externo {
		p, err := c.ply(campoA)
		var xyz [][]float64
		if err == nil {
			xyz, err = p.columnas("x", "y", "z")
		}
		switch {
		case err != nil:
			nota("scene/field.ply: " + err.Error())
			campoA = nil
		case p.n <= cualGaussiana:
			nota("scene/field.ply no tiene tantas gaussianas")
			campoA = nil
		default:
			punto = vec{xyz[0][cualGaussiana], xyz[1][cualGaussiana], xyz[2][cualGaussiana]}
			if t, ok := c.alCanonico(campoA.marco); ok {
				q := t.aplica(punto)
				l.Centro = &q
			} else {
				nota("el marco de scene/field.ply no llega al canónico")
			}
			if g, err := c.gris(campoA, p, punto, cualGaussiana, false); err != nil {
				nota("scene/field.ply: " + err.Error())
			} else {
				l.Gris = &g
			}
		}
	} else {
		campoA = nil
	}
	if f := c.porURI["derived/field_fit.ply"]; f != nil && !f.externo && campoA != nil {
		q, err := c.pasa(punto, campoA.marco, f.marco)
		var p *ply
		if err == nil {
			p, err = c.ply(f)
		}
		var g float64
		if err == nil {
			g, err = c.gris(f, p, q, -1, false)
		}
		if err != nil {
			nota("derived/field_fit.ply: " + err.Error())
		} else {
			l.GrisFit = &g
		}
	}
	if v, err := c.colorDiente(11, mediana); err == nil {
		l.Color = &v
	} else if !errors.Is(err, errFalta) {
		nota("apariencia: " + err.Error())
	}
	return l
}

func (c *caso) pasa(p vec, de, a string) (vec, error) {
	if de == a {
		return p, nil
	}
	t, ok1 := c.alCanonico(de)
	u, ok2 := c.alCanonico(a)
	if !ok1 || !ok2 {
		return p, errors.New("su marco no llega al canónico")
	}
	return u.inversa().aplica(t.aplica(p)), nil
}

var rangoViejo = regexp.MustCompile(`hu_range\D*?(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*[,;\s]\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)`)

// gris lee la densidad como dice el descriptor (§5.6) y la pasa a gris: bajo + ρ·(alto − bajo).
func (c *caso) gris(a *asset, p *ply, q vec, indice int, corte bool) (float64, error) {
	d := c.descriptorDe(a)
	if d == nil {
		return 0, errors.New("no trae descriptor, y sin él no se adivina qué son sus columnas")
	}
	b := obj(d["density"])
	modo, suyo := texto(b["reading"]), perfiles[texto(d["profile"])]
	if b == nil {
		modo = suyo
	} else if suyo != "" && suyo != modo {
		return 0, errors.New("su descriptor dice que la densidad se lee de una forma y su perfil, de otra: no se adivina cuál vale")
	}
	lo, hi, hay := 0.0, 0.0, false
	if r := lista(b["grey_range"]); len(r) == 2 {
		lo, _ = finito(r[0])
		hi, _ = finito(r[1])
		hay = true
	} else {
		for _, s := range p.comentarios {
			if m := rangoViejo.FindStringSubmatch(s); m != nil {
				lo, hi, hay = atof(m[1]), atof(m[2]), true
			}
		}
	}
	var rho float64
	switch modo {
	case "sample":
		v, err := p.columnas("density")
		if err != nil {
			return 0, err
		}
		if indice < 0 {
			return 0, errors.New("se lee por muestras, y el punto no es el centro de una de sus gaussianas")
		}
		rho = v[0][indice]
	case "sum":
		var err error
		if rho, err = suma(d, p, q, corte); err != nil {
			return 0, err
		}
	default:
		return 0, errors.New("no dice cómo se lee su densidad")
	}
	if !hay {
		return 0, errors.New("no dice qué grises son la densidad 0 y la 1")
	}
	return lo + rho*(hi-lo), nil
}

// suma evalúa todas las gaussianas de la capa en un punto: Σ ρᵢ·exp(−m²/2), con m la distancia de
// Mahalanobis. El pico es la densidad de la columna, como dice el 1,97 de §5.6. Con `corte`, solo
// las que están a menos de 3σ.
func suma(d objeto, p *ply, q vec, corte bool) (float64, error) {
	v, err := p.columnas("x", "y", "z", "scale_0", "scale_1", "scale_2", "density")
	if err != nil {
		return 0, err
	}
	rot, errR := p.columnas("rot_0", "rot_1", "rot_2", "rot_3")
	for i := 0; i < 3; i++ {
		if texto(columnaDe(d, []string{"scale_0", "scale_1", "scale_2"}[i])["scale"]) == "log" {
			for k := range v[3+i] {
				v[3+i][k] = math.Exp(v[3+i][k])
			}
		}
	}
	s := 0.0
	for k := 0; k < p.n; k++ {
		e := vec{q[0] - v[0][k], q[1] - v[1][k], q[2] - v[2][k]}
		if errR == nil {
			r := rotacion(rot[0][k], rot[1][k], rot[2][k], rot[3][k]) // (w,x,y,z), como en todo .ply de 3DGS
			e = vec{r[0]*e[0] + r[3]*e[1] + r[6]*e[2], r[1]*e[0] + r[4]*e[1] + r[7]*e[2], r[2]*e[0] + r[5]*e[1] + r[8]*e[2]}
		}
		m := 0.0
		for i := 0; i < 3; i++ {
			m += (e[i] / v[3+i][k]) * (e[i] / v[3+i][k])
		}
		if !corte || m <= 9 {
			s += v[6][k] * math.Exp(-m/2)
		}
	}
	return s, nil
}

// ------------------------------------------------------------------------------------- el color

func mediana(v []float64) float64 {
	w := append([]float64(nil), v...)
	sort.Float64s(w)
	if n := len(w); n%2 == 1 {
		return w[n/2]
	} else {
		return (w[n/2-1] + w[n/2]) / 2
	}
}

func media(v []float64) float64 {
	s := 0.0
	for _, x := range v {
		s += x
	}
	return s / float64(len(v))
}

// colorDiente: el que se le dio a cada gaussiana de la capa de apariencia, color_gain · (SH₀·C₀ + 0,5),
// resumido por canal con las que llevan el código del diente.
func (c *caso) colorDiente(fdi int16, resume func([]float64) float64) (vec, error) {
	rgb, cod, err := c.coloresDe(fdi)
	if err != nil {
		return vec{}, err
	}
	var r vec
	for i := 0; i < 3; i++ {
		var v []float64
		for k := range cod {
			if cod[k] == fdi {
				v = append(v, rgb[i][k])
			}
		}
		if len(v) == 0 {
			return r, errors.New("ninguna de sus gaussianas es de ese diente")
		}
		r[i] = math.Min(1, math.Max(0, resume(v)))
	}
	return r, nil
}

func (c *caso) coloresDe(fdi int16) ([3][]float64, []int16, error) {
	var rgb [3][]float64
	var centros [3][]float64
	a := c.porURI["derived/appearance.glb"]
	if a == nil {
		for _, x := range c.assets { // por si viaja como capa externa (§5.4)
			if d := c.descriptorDe(x); texto(d["profile"]) == "uos-gs-appearance/1.0" {
				a = x
			}
		}
	}
	if a == nil || a.externo {
		return rgb, nil, errFalta
	}
	lineal := false
	if a.esGLB() {
		g, err := c.glb(a)
		if err != nil {
			return rgb, nil, err
		}
		for _, p := range g.primitivas() {
			if !p.esSplat() {
				continue
			}
			at := obj(p.o["attributes"])
			sh, err := g.lee(at[khr+":SH_DEGREE_0_COEF_0"])
			if err != nil {
				return rgb, nil, err
			}
			pos, err := g.lee(at["POSITION"])
			if err != nil {
				return rgb, nil, err
			}
			lineal = texto(p.splat()["colorSpace"]) == "lin_rec709_display"
			for i := 0; i < 3; i++ {
				for k := 0; k < sh.n; k++ {
					rgb[i] = append(rgb[i], sh.v[3*k+i])
				}
				for k := 0; k < pos.n; k++ {
					centros[i] = append(centros[i], pos.v[3*k+i])
				}
			}
		}
	} else if p, err := c.ply(a); err != nil {
		return rgb, nil, err
	} else {
		v, err := p.columnas("f_dc_0", "f_dc_1", "f_dc_2", "x", "y", "z")
		if err != nil {
			return rgb, nil, err
		}
		copy(rgb[:], v[:3])
		copy(centros[:], v[3:])
	}
	if len(rgb[0]) == 0 {
		return rgb, nil, errors.New("no tiene gaussianas")
	}
	gana := 1.0
	if g, ok := finito(c.descriptorDe(a)["color_gain"]); ok {
		gana = g
	}
	for i := range rgb {
		for k := range rgb[i] {
			x := gana * (rgb[i][k]*0.2820947917738781 + 0.5)
			if lineal {
				x = aSRGB(x)
			}
			rgb[i][k] = x
		}
	}
	cod, err := c.codigosDeCapa(a, centros)
	if err == nil && len(cod) != len(rgb[0]) {
		err = errors.New("no hay un código por gaussiana")
	}
	return rgb, cod, err
}

func aSRGB(x float64) float64 {
	if x <= 0.0031308 {
		return 12.92 * x
	}
	return 1.055*math.Pow(x, 1/2.4) - 0.055
}

// codigosDeCapa: los de derived/seg_gaussians.<capa>.bin. Si no están, los del vértice de corona más
// cercano, que es como dice §5.3 que se hicieron.
func (c *caso) codigosDeCapa(a *asset, centros [3][]float64) ([]int16, error) {
	base := path.Base(a.uri)
	capa := strings.TrimSuffix(base, path.Ext(base))
	if b, err := c.zip.lee("derived/seg_gaussians." + capa + ".bin"); err == nil {
		return codigosDe(b), nil
	}
	b, err := c.zip.lee("derived/seg_teeth.bin")
	esc := c.porURI["scene/scene.glb"]
	if err != nil || esc == nil {
		return nil, errors.New("no hay códigos de diente para sus gaussianas")
	}
	dientes := codigosDe(b)
	g, err := c.glb(esc)
	if err != nil {
		return nil, err
	}
	_, pos, err := g.vertices()
	if err != nil {
		return nil, err
	}
	v, err := g.lee(pos)
	if err != nil {
		return nil, err
	}
	if v.n != len(dientes) {
		return nil, errors.New("los códigos no son uno por vértice de la malla")
	}
	r := make([]int16, len(centros[0]))
	for k := range r {
		mejor := math.Inf(1)
		for i := 0; i < v.n; i++ {
			x, y, z := v.v[3*i]-centros[0][k], v.v[3*i+1]-centros[1][k], v.v[3*i+2]-centros[2][k]
			if d := x*x + y*y + z*z; d < mejor {
				mejor, r[k] = d, dientes[i]
			}
		}
	}
	return r, nil
}
