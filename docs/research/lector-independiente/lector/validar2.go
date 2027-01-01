package main

// La segunda mitad de la tabla de §13.3: derived/, las capas de gaussianas, las extensiones y el perfil.

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"path"
	"regexp"
	"strings"
)

// ------------------------------------------------------------------------------------ descriptores

var perfiles = map[string]string{"uos-twin/1.0": "sample", "uos-twin-fitted/1.0": "sum"}

func (c *caso) reuneDescriptores() {
	vistos := map[string]bool{}
	pon := func(ruta string, a *asset) {
		if ruta == "" || vistos[ruta] || !c.zip.tiene(ruta) {
			return
		}
		o, err := c.objeto(ruta)
		if err != nil {
			if strings.HasSuffix(ruta, ".gs.json") && !c.sidecars[ruta] {
				c.E("17t", "§5.6", ruta, "%v", err)
			}
			return
		}
		_, medida := o["measured"].(bool)
		if !strings.HasSuffix(ruta, ".gs.json") && !(medida && (o["columns"] != nil || o["profile"] != nil)) {
			return
		}
		vistos[ruta] = true
		if p := texto(o["profile"]); p != "" {
			o["profile"] = c.nombre(p, ruta)
		}
		c.desc = append(c.desc, &descriptor{ruta, o, a})
	}
	for _, a := range c.assets {
		if !a.externo {
			pon(a.sidecar, a)
		}
	}
	for _, a := range c.assets { // los que la escena nombra junto a su capa
		if a.esGLB() {
			if g, err := c.glb(a); err == nil {
				for _, n := range lista(g.j["nodes"]) {
					e := obj(obj(n)["extras"])
					pon(texto(e["uos_descriptor_uri"]), c.porURI[texto(e["uos_gs_uri"])])
				}
			}
		}
	}
	for _, e := range c.zip.entradas { // y los que solo van por el nombre
		if strings.HasSuffix(e.nombre, ".gs.json") {
			base := strings.TrimSuffix(e.nombre, ".gs.json")
			capa := c.porURI[base+".ply"]
			if capa == nil {
				capa = c.porURI[base+".glb"]
			}
			pon(e.nombre, capa)
		}
	}
}

func (c *caso) descriptores() {
	for _, d := range c.desc {
		perfil := texto(d.o["profile"])
		if x, hay := d.o["density"]; hay {
			b, ok := x.(objeto)
			lect := texto(b["reading"])
			switch {
			case !ok:
				c.E("17t", "§5.6", d.ruta+"#density", "no es un objeto")
			case lect != "sample" && lect != "sum":
				c.E("17t", "§5.6", d.ruta+"#density.reading", "no es sample ni sum")
			case perfiles[perfil] != "" && perfiles[perfil] != lect:
				c.E("17t", "§5.6", d.ruta+"#density.reading", "dice %s y el perfil %s se lee como %s", lect, perfil, perfiles[perfil])
			}
			if g, hay := b["grey_range"]; hay {
				l := lista(g)
				var lo, hi float64
				ok := len(l) == 2
				if ok {
					var k1, k2 bool
					lo, k1 = finito(l[0])
					hi, k2 = finito(l[1])
					ok = k1 && k2 && lo < hi
				}
				if !ok {
					c.E("17t", "§5.6", d.ruta+"#density.grey_range", "no son dos números, el menor delante")
				}
			}
			if y := extras(b, "reading", "grey_range"); len(y) > 0 {
				c.E("17t", "§5.6", d.ruta+"#density", "lleva claves de más: %s", une(y))
			}
			sinCol := columnaDe(d.o, "density") == nil
			if d.capa != nil && d.capa.esPLY() {
				if p, err := c.ply(d.capa); err == nil && !p.tiene("density") {
					sinCol = true
				}
			}
			if sinCol {
				c.E("17t", "§5.6", d.ruta+"#density", "dice cómo leer la densidad y la capa no tiene esa columna")
			}
		}
		if g, hay := d.o["color_gain"]; hay {
			if f, ok := finito(g); !ok || f <= 0 {
				c.E("17t", "§5.4.1", d.ruta+"#color_gain", "no es un número mayor que cero")
			}
		}
		medida, hayM := d.o["measured"].(bool)
		if !hayM {
			c.O("§5.6", d.ruta, "no dice si la capa es medida")
		} else if !medida {
			n := 0
			for _, x := range lista(d.o["columns"]) {
				if m, _ := obj(x)["measured"].(bool); m {
					n++
				}
			}
			if n > 0 {
				c.W("17u", "§5.6", d.ruta, "la capa no es medida y %d de sus columnas dicen que sí; manda la capa", n)
			}
		}
		if perfil == "uos-twin/1.0" {
			sub := obj(d.o["subsampling"])
			occ := obj(d.o["occupancy"])
			if occ == nil {
				occ = obj(sub["occupancy"])
			}
			if occ["threshold"] == nil || !contiene([]string{"stride", "mean", "max"}, texto(sub["method"])) {
				c.O("§5.3", d.ruta, "una capa medida sin su umbral de ocupación o sin subsampling.method")
			}
		}
		if d.capa != nil {
			if f := texto(d.o["frame"]); f != "" && f != d.capa.marco {
				c.O("§5.6", d.ruta+"#frame", "el descriptor y el asset no dicen el mismo marco; se usa el del asset")
			}
			if n, ok := entero(d.o["n_primitives"]); ok && d.capa.esPLY() {
				if p, err := c.ply(d.capa); err == nil && int64(p.n) != n {
					c.O("§5.6", d.ruta+"#n_primitives", "dice %d gaussianas y la capa tiene %d", n, p.n)
				}
			}
		}
	}
}

func (c *caso) descriptorDe(a *asset) objeto {
	for _, d := range c.desc {
		if d.capa == a {
			return d.o
		}
	}
	return nil
}

// ------------------------------------------------------------------------------------ 17f y 17s

func (c *caso) derivados() {
	for _, a := range c.assets {
		r := a.ruta()
		for _, f := range a.fuentes {
			if c.porID[f] == nil {
				c.E("17f", "§4.2", r+".derived_from", "nombra un asset que no está declarado: %s", f)
			}
		}
		if !a.enDerived() || c.sidecars[a.uri] {
			continue // un sidecar declarado como asset se describe a sí mismo: no lleva otro
		}
		if a.sidecar == "" {
			c.E("17f", "§9", r, "está en derived/ y no tiene sidecar")
			continue
		}
		s, err := c.objeto(a.sidecar)
		if err != nil {
			c.E("17f", "§9", a.sidecar, "%v", err)
			continue
		}
		if !legible(texto(obj(s["model"])["name"])) {
			c.E("17f", "§9", a.sidecar+"#model.name", "no dice qué modelo lo hizo")
		}
		if e := s["encoding"]; e == nil || texto(e) == "" && len(obj(e)) == 0 {
			c.E("17f", "§9", a.sidecar+"#encoding", "no dice qué son sus bytes")
		}
		fs := lista(s["source_assets"])
		if len(fs) == 0 {
			if c.nombre(texto(s["schema"]), a.sidecar) == "uos-clinical-inference/1.0" && texto(s["source_status"]) == "unresolved" {
				c.W("17f", "§9", a.sidecar+"#source_assets", "no se sabe de qué sale, y lo dice: la procedencia está incompleta y lo tiene que revisar una persona")
			} else {
				c.E("17f", "§9", a.sidecar+"#source_assets", "no dice de qué sale")
			}
		}
		for _, x := range fs {
			if f, ok := x.(string); !ok || c.porID[f] == nil {
				c.E("17f", "§9", a.sidecar+"#source_assets", "nombra un asset que no está declarado: %s", f)
			}
		}
		for _, donde := range []any{s["labels"], obj(s["encoding"])["labels"]} {
			if !etiquetasISO(donde) {
				c.E("17f", "§9", a.sidecar+"#labels", "declara etiquetas que no son códigos ISO 3950 ni 0")
			}
		}
		c.correcciones(a, s)
	}
}

// etiquetasISO: §13.3 (17f) pide que las etiquetas declaradas sean códigos ISO 3950 o 0, y la norma no
// dice en qué clave van ni con qué forma. Antes de ver los casos suponía una lista, o un objeto con los
// códigos por clave; en los casos es un objeto con la lista en `present` y dos cuentas al lado. De una
// forma que no se conoce no se dice nada.
func etiquetasISO(v any) bool {
	if o := obj(v); o != nil {
		v = o["present"]
	}
	for _, e := range lista(v) {
		if n, ok := entero(e); ok && (n == 0 || iso3950(n)) {
			continue
		}
		if s, ok := e.(string); !ok || s != "0" && !esFDI(s) {
			return false
		}
	}
	return true
}

func codigosDe(b []byte) []int16 {
	r := make([]int16, len(b)/2)
	for i := range r {
		r[i] = int16(binary.LittleEndian.Uint16(b[2*i:]))
	}
	return r
}

func (c *caso) correcciones(a *asset, s objeto) {
	mo, hayMO := s["model_output"]
	if hayMO && !contiene([]string{"unchanged", "changed", "unverifiable"}, texto(mo)) {
		c.E("17s", "§9.1", a.sidecar+"#model_output", "no es ninguno de sus tres valores")
	}
	co, hay := s["corrections"]
	if !hay {
		return
	}
	o, ok := co.(objeto)
	if !ok || len(o) == 0 {
		c.E("17s", "§9.1", a.sidecar+"#corrections", "está vacío: si nadie declaró ninguna, no se escribe")
		return
	}
	if texto(mo) == "unchanged" {
		c.E("17s", "§9.1", a.sidecar+"#corrections", "trae correcciones y dice que los códigos son los del modelo")
	}
	b, err := c.zip.lee(a.uri)
	if err != nil {
		c.E("17s", "§9.1", a.uri, "%v", err)
		return
	}
	viajan, total := map[string]bool{}, int64(len(b)/2)
	for _, k := range codigosDe(b) {
		viajan[fmt.Sprint(k)] = true
	}
	for _, d := range claves(o) {
		r := a.sidecar + "#corrections." + d
		if !esFDI(d) {
			c.E("17s", "§9.1", a.sidecar+"#corrections", "una de sus claves no es un código de diente")
			continue
		}
		if !viajan[d] {
			c.E("17s", "§9.1", r, "ese diente no está entre los códigos que viajan")
		}
		e := obj(o[d])
		if e == nil {
			c.E("17s", "§9.1", r, "no es un objeto")
			continue
		}
		if !contiene([]string{"dentist", "hygienist", "technician"}, texto(e["by"])) {
			c.E("17s", "§9.1", r+".by", "no es uno de los papeles de la tabla")
		}
		if !fechaEntera(texto(e["date"])) {
			c.E("17s", "§9.1", r+".date", "no es una fecha")
		}
		if !legible(texto(e["source"])) {
			c.E("17s", "§9.1", r+".source", "no dice de dónde sale el borde")
		}
		if n, ok := entero(e["vertices_changed"]); !ok || n < 0 {
			c.E("17s", "§9.1", r+".vertices_changed", "no es un número de vértices")
		} else if n > total {
			c.E("17s", "§9.1", r+".vertices_changed", "cuenta %d vértices y solo hay %d", n, total)
		}
		if y := extras(e, "by", "date", "source", "vertices_changed"); len(y) > 0 {
			c.E("17s", "§9.1", r, "lleva %d claves de más", len(y))
		}
	}
}

// ------------------------------------------------------------------------------------------- 17i

var coefSH = regexp.MustCompile(`^KHR_gaussian_splatting:SH_DEGREE_(\d+)_COEF_(\d+)$`)

func (c *caso) salpicaduras() {
	for _, a := range c.assets {
		if !a.esGLB() {
			continue
		}
		g, err := c.glb(a)
		if err != nil {
			if a.capa == 3 { // en las otras capas ya lo ha dicho la 17b
				c.E("17i", "§5.4", a.uri, "%v", err)
			}
			continue
		}
		for _, p := range g.primitivas() {
			if p.esSplat() {
				c.salpicadura(g, p, fmt.Sprintf("%s#meshes[%d].primitives[%d]", a.uri, p.malla, p.n))
			}
		}
	}
}

func (c *caso) salpicadura(g *glb, p primitiva, r string) {
	s, at := p.splat(), obj(p.o["attributes"])
	if m, ok := entero(p.o["mode"]); !ok || m != 0 {
		c.E("17i", "§5.4", r, "no es de puntos (mode 0)")
	}
	if texto(s["kernel"]) != "ellipse" {
		c.E("17i", "§5.4", r, "no declara kernel ellipse, que es el único que hay")
	}
	if e := texto(s["colorSpace"]); e != "srgb_rec709_display" && e != "lin_rec709_display" {
		c.E("17i", "§5.4", r, "no declara en qué espacio está el color")
	}
	comprimida := len(obj(s["extensions"])) > 0
	noLeidas, n := 0, -1
	col := func(k string, comp int) *columna {
		x, hay := at[k]
		if !hay {
			if comprimida {
				noLeidas++
			} else {
				c.E("17i", "§5.4.1", r, "le falta el atributo obligatorio %s", k)
			}
			return nil
		}
		v, err := g.lee(x)
		if errors.Is(err, errNoLeido) {
			noLeidas++
			return nil
		}
		if err != nil {
			c.E("17i", "§5.4.1", r, "%s: %v", k, err)
			return nil
		}
		if v.comp != comp {
			c.E("17i", "§5.4.1", r, "%s no tiene %d componentes", k, comp)
			return nil
		}
		if n >= 0 && v.n != n {
			c.E("17i", "§5.4.1", r, "%s no tiene tantos elementos como los demás atributos", k)
		}
		n = v.n
		return v
	}
	col("POSITION", 3)
	if v := col(khr+":SCALE", 3); v != nil {
		for _, x := range v.v {
			if !(x >= 0) || math.IsInf(x, 0) {
				c.E("17i", "§5.4.1", r, "SCALE tiene valores negativos: una escala logarítmica sin deshacer")
				break
			}
		}
	}
	if v := col(khr+":OPACITY", 1); v != nil {
		for _, x := range v.v {
			if !(x >= 0 && x <= 1) {
				c.E("17i", "§5.4.1", r, "OPACITY se sale de 0 a 1: un logit sin pasar por la sigmoide")
				break
			}
		}
	}
	if v := col(khr+":ROTATION", 4); v != nil {
		for k := 0; k < v.n; k++ {
			q := v.v[4*k : 4*k+4]
			if l := math.Sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]); !(math.Abs(l-1) <= 1e-2) {
				c.E("17i", "§5.4.1", r, "ROTATION tiene cuaterniones que no son unitarios")
				break
			}
		}
	}
	// Grados completos: 2l+1 coeficientes, del 0 al mayor que haya.
	hay, mayor := map[[2]int]bool{}, 0
	for k := range at {
		if m := coefSH.FindStringSubmatch(k); m != nil {
			var l, q int
			fmt.Sscan(m[1], &l)
			fmt.Sscan(m[2], &q)
			hay[[2]int{l, q}] = true
			mayor = max(mayor, l)
			if q > 2*l || l > 3 {
				c.E("17i", "§5.4.1", r, "tiene un coeficiente de armónicos que no existe: grado %d, %d", l, q)
			}
		}
	}
	for l := 0; l <= min(mayor, 3); l++ {
		for q := 0; q <= 2*l; q++ {
			k := fmt.Sprintf("%s:SH_DEGREE_%d_COEF_%d", khr, l, q)
			if !hay[[2]int{l, q}] {
				if l == 0 && comprimida && mayor == 0 {
					noLeidas++
				} else {
					c.E("17i", "§5.4.1", r, "el grado %d de los armónicos no está completo", l)
				}
				continue
			}
			col(k, 3)
		}
	}
	if noLeidas > 0 {
		c.W("17i", "§5.4", r, "sus gaussianas van comprimidas, dispersas o fuera del GLB, y este validador no las comprueba")
	}
}

// ------------------------------------------------------------------------------------------- 17j

func (c *caso) etiquetas() {
	for _, a := range c.assets {
		if a.externo || c.sidecars[a.uri] {
			continue
		}
		seg := strings.HasPrefix(a.uri, "derived/seg_")
		s, err := c.objeto(a.sidecar)
		if a.sidecar == "" || err != nil {
			if seg {
				c.E("17j", "§9.1", a.ruta(), "no hay sidecar que diga qué indexa")
			}
			continue
		}
		enc := obj(s["encoding"])
		dt, hayDT := enc["dtype"]
		esInt16 := texto(dt) == "int16-le"
		switch {
		case esInt16:
		case seg && hayDT && dt != nil:
			c.E("17j", "§9.1", a.sidecar+"#encoding.dtype", "declara un tipo que no es int16-le")
			continue
		case seg && strings.HasSuffix(a.uri, ".bin"):
			// sin dtype, un .bin de seg_* es int16-le: lo dicen §5.3 y §9.1
		case a.kind == "derived_seg":
			c.W("17j", "§9.1", a.ruta(), "va en otro formato, y no se ha comprobado qué indexa")
			continue
		default:
			continue
		}
		b, err := c.zip.lee(a.uri)
		if err != nil {
			continue // ya lo ha dicho la 5
		}
		if len(b)%2 != 0 {
			c.E("17j", "§9.1", a.uri, "no tiene un número entero de códigos de 16 bits")
		}
		n, ok := entero(enc["count"])
		if !ok {
			c.E("17j", "§9.1", a.sidecar+"#encoding.count", "no dice cuántos códigos hay")
		} else if 2*n != int64(len(b)) {
			c.E("17j", "§9.1", a.sidecar+"#encoding.count", "dice %d códigos y hay %d", n, len(b)/2)
		}
		malos := 0
		for _, k := range codigosDe(b) {
			if k != 0 && !iso3950(int64(k)) {
				malos++
			}
		}
		if malos > 0 {
			c.E("17j", "§9.1", a.uri, "%d códigos no son ISO 3950 ni 0", malos)
		}
		c.indexa(a, s, enc, int64(len(b)/2), n, ok)
	}
}

// indexa compara la cuenta con la del asset de origen. La norma no dice cuál de los source_assets es
// el indexado: si el nombre es seg_gaussians.<capa>.bin, es esa capa; si no, el primero que se pueda contar.
func (c *caso) indexa(a *asset, s, enc objeto, hay, n int64, conCuenta bool) {
	var cand []*asset
	fs := cadenas(s["source_assets"])
	if b := path.Base(a.uri); strings.HasPrefix(b, "seg_gaussians.") {
		capa := strings.TrimSuffix(strings.TrimPrefix(b, "seg_gaussians."), ".bin")
		for _, x := range c.assets {
			if y := path.Base(x.uri); !x.externo && !c.sidecars[x.uri] && strings.TrimSuffix(y, path.Ext(y)) == capa && (x.esGLB() || x.esPLY()) {
				cand = append(cand, x)
			}
		}
	}
	for _, f := range fs {
		if x := c.porID[f]; x != nil {
			cand = append(cand, x)
		}
	}
	for _, x := range cand {
		var v int
		var pos any
		var err error
		var sha func() (string, error)
		if x.esGLB() {
			var g *glb
			if g, err = c.glb(x); err == nil {
				v, pos, err = g.vertices()
				if pos != nil {
					sha = func() (string, error) { return g.shaPosiciones(pos) }
				}
			}
		} else if x.esPLY() {
			var p *ply
			if p, err = c.ply(x); err == nil {
				v, sha = p.n, p.shaPosiciones
			}
		} else {
			continue
		}
		if err != nil {
			c.W("17j", "§9.1", a.uri, "no se ha podido contar lo que indexa en %s: %v", x.id, err)
			return
		}
		if int64(v) != hay || conCuenta && int64(v) != n {
			c.E("17j", "§9.1", a.uri, "trae %d códigos y %s tiene %d vértices", hay, x.id, v)
		}
		dec := texto(enc["source_positions_sha256"])
		if dec == "" {
			dec = texto(s["source_positions_sha256"])
		}
		if dec != "" {
			if sha == nil {
				c.W("17j", "§9.1", a.uri, "declara la huella de las posiciones y %s tiene varios POSITION", x.id)
			} else if h, err := sha(); err != nil {
				c.W("17j", "§9.1", a.uri, "no se ha podido comprobar la huella de las posiciones: %v", err)
			} else if h != dec {
				c.E("17j", "§9.1", a.uri, "la huella de las posiciones no es la de %s", x.id)
			}
		}
		return
	}
	c.W("17j", "§9.1", a.uri, "ninguno de sus orígenes va dentro, así que no se ha comprobado qué indexa")
}

// ------------------------------------------------------------------------------------------- 17m

func matrizDeNodo(n objeto) (mat, bool) {
	if l := lista(n["matrix"]); n["matrix"] != nil {
		var m mat
		if len(l) != 16 {
			return m, false
		}
		for i := range l {
			f, ok := finito(l[i])
			if !ok {
				return m, false
			}
			m[i] = f
		}
		return m.traspuesta(), true // glTF la escribe por columnas
	}
	m := identidad
	leer := func(k string, def []float64) ([]float64, bool) {
		if n[k] == nil {
			return def, true
		}
		l := lista(n[k])
		if len(l) != len(def) {
			return nil, false
		}
		r := make([]float64, len(l))
		for i := range l {
			f, ok := finito(l[i])
			if !ok {
				return nil, false
			}
			r[i] = f
		}
		return r, true
	}
	t, k1 := leer("translation", []float64{0, 0, 0})
	q, k2 := leer("rotation", []float64{0, 0, 0, 1})
	s, k3 := leer("scale", []float64{1, 1, 1})
	if !k1 || !k2 || !k3 {
		return m, false
	}
	r := rotacion(q[3], q[0], q[1], q[2])
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			m[4*i+j] = r[3*i+j] * s[j]
		}
		m[4*i+3] = t[i]
	}
	return m, true
}

// rotacion da la matriz por filas de un cuaternión, normalizándolo.
func rotacion(w, x, y, z float64) [9]float64 {
	n := math.Sqrt(w*w + x*x + y*y + z*z)
	if n == 0 {
		return [9]float64{1, 0, 0, 0, 1, 0, 0, 0, 1}
	}
	w, x, y, z = w/n, x/n, y/n, z/n
	return [9]float64{
		1 - 2*(y*y+z*z), 2 * (x*y - z*w), 2 * (x*z + y*w),
		2 * (x*y + z*w), 1 - 2*(x*x+z*z), 2 * (y*z - x*w),
		2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2*(x*x+y*y)}
}

func (c *caso) nodos() {
	colgadas := map[string]bool{}
	hayEscena := false
	for _, a := range c.assets {
		if !a.esGLB() {
			continue
		}
		g, err := c.glb(a)
		if err != nil {
			continue
		}
		hayEscena = hayEscena || a.uri == "scene/scene.glb"
		for i, x := range lista(g.j["nodes"]) {
			n := obj(x)
			ex := obj(n["extras"])
			v, hay := ex["uos_gs_uri"]
			if !hay {
				continue
			}
			r := fmt.Sprintf("%s#nodes[%d]", a.uri, i)
			uri := texto(v)
			capa := c.porURI[uri]
			if capa == nil || capa.externo {
				c.E("17m", "§5.2", r, "cuelga una capa que no está declarada en el contenedor")
				continue
			}
			colgadas[uri] = true
			if capa.capa == 3 {
				c.O("§5.2", r, "una capa de derived/ cuelga de la escena")
			}
			if d := texto(ex["uos_descriptor_uri"]); d == "" || !c.zip.tiene(d) {
				c.O("§5.7", r, "la capa no trae descriptor: un visor se la salta")
			}
			t, ok := c.alCanonico(capa.marco)
			if !ok {
				continue // ya lo ha dicho la 15
			}
			m, ok := matrizDeNodo(n)
			if !ok {
				c.E("17m", "§5.2", r, "su matriz no son 16 números")
			} else if d := m.distancia(t); !(d <= 1e-3) {
				if m.traspuesta().distancia(t) <= 1e-3 {
					c.E("17m", "§5.2", r, "su matriz está por filas, y glTF la quiere por columnas")
				} else {
					c.E("17m", "§5.2", r, "su matriz no es el registro que lleva la capa al marco canónico (difiere en %.4g)", d)
				}
			}
		}
	}
	for _, a := range c.assets {
		if hayEscena && a.esPLY() && a.capa != 3 && !colgadas[a.uri] {
			c.O("§5.2", a.ruta(), "es una capa de gaussianas y no cuelga de la escena")
		}
	}
}

// ------------------------------------------------------------------------------------------- 17n

func (c *caso) sinDecir() {
	arcada, mordida := false, false
	for _, a := range c.assets {
		arcada = arcada || a.kind == "mesh_gs_scene"
		if a.capa == 3 && len(lista(obj(a.o["regulatory"])["clearances"])) == 0 {
			c.W("17n", "§4.10", a.ruta(), "es de la capa 3 y no dice nada ante ningún regulador")
		}
	}
	canLPS := false
	for _, r := range c.regs {
		mordida = mordida || r.id == "reg.mandible_to_maxilla"
		if len(lista(r.o["fit_for"])) == 0 {
			c.W("17n", "§4.21", "registrations["+r.id+"]", "no dice para qué sirve (fit_for)")
		}
		for _, p := range [][2]string{{r.src, r.dst}, {r.dst, r.src}} {
			if an := texto(c.marcos[p[1]]["anatomical"]); p[0] == c.canon && (an == "LPS" || an == "RAS") {
				canLPS = true
			}
		}
	}
	if arcada && !mordida && texto(c.man["occlusion"]) == "" {
		c.W("17n", "§4.21", "occlusion", "no dice cómo se relacionan las dos arcadas, ni que haya una sola")
	}
	switch an := texto(c.marcos[c.canon]["anatomical"]); {
	case an == "":
		c.R("17n", "§4.22", "canonical_frame", "no declara su convenio anatómico")
	case an == "device" && !canLPS:
		c.R("17n", "§4.22", "canonical_frame", "es un marco de aparato y ningún registro lo une a uno LPS o RAS")
	}
}

// ------------------------------------------------------------------------------------ 17o y 17q

func (c *caso) localizadores() {
	st := texto(c.man["phi_state"])
	for _, a := range c.assets {
		l := lista(a.o["locators"])
		if len(l) == 0 {
			continue
		}
		if !a.externo {
			c.E("17o", "§3.4.3", a.ruta()+".locators", "dice dónde encontrar algo que va dentro")
		}
		for _, x := range l {
			if id, _ := obj(x)["identifying"].(bool); id {
				c.motivo("un localizador identifica al paciente o al centro")
				if st == "pseudonymized" || st == "anonymized" {
					c.E("17o", "§3.4.3", a.ruta()+".locators", "un localizador identifica, y el caso se declara %s", st)
				}
			}
		}
		c.W("17o", "§3.4.3", a.ruta()+".locators", "%d localizadores apuntan fuera, y nadie ha comprobado que respondan", len(l))
	}
}

func (c *caso) marcosDeVolumen() {
	for _, a := range c.assets {
		if a.kind != "volume" {
			continue
		}
		m := c.marcos[a.marco]
		uid := texto(m["dicom_frame_of_reference_uid"])
		if texto(m["anatomical"]) != "LPS" {
			c.E("17q", "§4.22", "frames["+a.marco+"]", "es el marco de un volumen y no declara LPS")
		}
		if uid == "" {
			c.E("17q", "§4.22", "frames["+a.marco+"]", "es el marco de un volumen y no trae su Frame of Reference UID")
		}
		if a.sidecar == "" {
			c.O("§6.1", a.ruta(), "el volumen no trae su sidecar")
			continue
		}
		s, err := c.objeto(a.sidecar)
		if err != nil {
			c.E("17q", "§6.1", a.sidecar, "%v", err)
			continue
		}
		if x := texto(s["dicom_frame_of_reference_uid"]); x != "" && x != uid {
			c.E("17q", "§4.22", a.sidecar, "declara otro Frame of Reference UID que su marco")
		}
		if x := texto(s["frame"]); x != "" && x != a.marco {
			c.E("17q", "§6.1", a.sidecar, "declara otro marco que su asset")
		}
		for _, k := range []string{"value_range", "origin_mm"} {
			if s[k] == nil {
				c.O("§6.1", a.sidecar+"#"+k, "no se conoce")
			}
		}
	}
	for _, r := range c.regs {
		if _, ok := finito(r.o["max_error_mm"]); contiene(cadenas(r.o["fit_for"]), "guided_surgery") && !ok {
			c.E("17q", "§4.21", "registrations["+r.id+"]", "dice servir para cirugía guiada y no da su error máximo")
		}
	}
}

// -------------------------------------------------------------------------------------- 18 y 19

var registradas = map[string]string{"uos_clinical": "2.0", "uos_record": "1.0", "uos_gs_measured": "1.0",
	"uos_clinical_inference": "1.0", "uos_fidelity_provenance": "1.0", "uos_reversible": "1.0",
	"uos_volume_check": "1.0", "uos_volume_reading": "1.0"}

func (c *caso) extensiones() {
	ext := obj(c.man["extensions"])
	usadas, exigidas := cadenas(c.man["extensions_used"]), cadenas(c.man["extensions_required"])
	sabe := func(n string) bool {
		e := obj(ext[n])
		return registradas[n] != "" && (e == nil || texto(e["version"]) == registradas[n])
	}
	for _, n := range usadas {
		if _, hay := ext[n]; !hay {
			c.E("18", "§12", "extensions_used", "nombra una extensión que no está declarada: %s", n)
		}
		if !sabe(n) {
			c.W("19", "§12", "extensions["+n+"]", "este lector no la conoce: el caso se abre, y eso queda sin leer")
		}
	}
	for _, n := range exigidas {
		if !contiene(usadas, n) {
			c.E("18", "§12", "extensions_required", "exige una extensión que no está en extensions_used: %s", n)
		}
		if sabe(n) {
			c.W("19", "§12", "extensions_required", "exige %s: quien no la implemente no debe abrir el caso", n)
		} else {
			c.W("19", "§12", "extensions_required", "exige %s, que este lector no implementa: no lo abre", n)
			c.rehusa = "exige una extensión que este lector no implementa: " + n
		}
	}
	for _, n := range claves(ext) {
		e := obj(ext[n])
		if u, hay := e["uri"].(string); hay && (c.porURI[u] == nil || c.porURI[u].externo) {
			c.E("18", "§12", "extensions["+n+"].uri", "no es la ruta de un asset declarado")
		}
		if !contiene(usadas, n) {
			c.W("19", "§12", "extensions["+n+"]", "está declarada y no está en extensions_used")
		}
		if texto(e["name"]) != n {
			c.O("§12", "extensions["+n+"]", "su name no es el nombre con el que se declara")
		}
	}
}

// -------------------------------------------------------------------------------------- 20 y 21

func (c *caso) unidades() {
	u := func(m objeto) string {
		if s, hay := m["units"].(string); hay {
			return s
		}
		return "mm"
	}
	if u(c.marcos[c.canon]) != "mm" {
		c.E("20", "§3.2", "canonical_frame.units", "no son milímetros")
	}
	for _, m := range claves(c.marcos) {
		if m != c.canon && u(c.marcos[m]) != "mm" {
			c.O("§4.4", "frames["+m+"].units", "no son milímetros")
		}
	}
}

func (c *caso) resumen() {
	tipos := map[string]bool{}
	for _, a := range c.assets {
		tipos[a.kind] = true
	}
	var niveles []string
	e, v, s := tipos["mesh_gs_scene"], tipos["volume"], tipos["signal"]
	for _, n := range []struct {
		ok  bool
		nom string
	}{{e, "UOS-Core"}, {e && v, "UOS-Vol"}, {e && s, "UOS-Sig"}, {e && v && s, "UOS-Full"}} {
		if n.ok {
			niveles = append(niveles, n.nom)
		}
	}
	if !e {
		c.W("21", "§13.1", "", "no tiene escena, así que no llega ni a UOS-Core")
	}
	// UOS-Distributable
	if c.identificado() {
		c.motivo("phi_state es identified")
	}
	if obj(c.man["deidentification"]) == nil {
		c.motivo("no dice qué se hizo para quitar la identidad")
	}
	for _, a := range c.assets {
		if a.esPLY() {
			if d := c.descriptorDe(a); d == nil {
				c.motivo("una capa .ply no trae descriptor, y no se sabe si es medida")
			} else if _, ok := d["measured"].(bool); !ok {
				c.motivo("el descriptor de una capa .ply no dice si es medida")
			}
		}
		if a.capa == 3 && !a.enDerived() {
			c.motivo("hay capa 3 fuera de derived/")
		}
	}
	if c.errores() > 0 {
		c.motivo("no valida")
	}
	c.distribuible = len(c.motivos) == 0
	t := "es UOS-Distributable"
	if !c.distribuible {
		t = "no es UOS-Distributable: " + strings.Join(c.motivos, "; ")
	}
	c.R("21", "§13.1", "", "niveles: %s; versiones en la cadena: %d; vistas: %d; %s", une(niveles), c.version, c.vistas, t)
}
