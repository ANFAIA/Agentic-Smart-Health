package main

// Las comprobaciones de la tabla de §13.3, en su orden.

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"regexp"
	"sort"
	"strings"
	"time"
)

var direccion = regexp.MustCompile(`^sha256:([0-9a-f]{64})$`)
var hex64 = regexp.MustCompile(`^[0-9a-f]{64}$`)

func huella(b []byte) string { h := sha256.Sum256(b); return hex.EncodeToString(h[:]) }

const cadena, firmas = "provenance/chain.json", "provenance/signatures/"

func valida1(b []byte) (c *caso) {
	c = &caso{traducidos: map[string]bool{}, porID: map[string]*asset{}, porURI: map[string]*asset{},
		sidecars: map[string]bool{}, marcos: map[string]objeto{}, ilegible: true}
	defer func() { // lo que no se puede leer es un hallazgo, no un fallo del validador (§13.3)
		if r := recover(); r != nil {
			c.E("4", "§13.3", "", "algo del contenedor no tiene la forma que se esperaba y no se ha podido comprobar entero")
			c.distribuible = false
		}
	}()
	z, err := abreZip(b)
	if err != nil {
		c.E("1", "§2.1", "", "no se puede abrir: %v", err)
		return c
	}
	c.zip = z
	// 1 y 2: si fallan, se para.
	if len(z.entradas) == 0 || z.entradas[0].offset != 0 || z.entradas[0].nombre != "manifest.json" {
		c.E("1", "§2.1", "", "la primera entrada física no es manifest.json")
		return c
	}
	for _, e := range z.entradas {
		if e.metodo != 0 || e.metodoLocal != 0 {
			c.E("2", "§2.1", e.nombre, "va comprimida: solo se admite STORE")
		}
	}
	if c.errores() > 0 {
		return c
	}
	if !c.manifiesto() {
		return c
	}
	c.ilegible = false
	c.nombresDelZip()
	c.contenidos()  // 5, 6, 7, 8
	c.procedencia() // 9, 10, 11, 12, 17l
	c.vistasJSON()  // 13, 14, 17k
	c.geometria()   // 15, 15b, 16
	c.capas()       // 17, 17b, 17c
	c.clinica()     // 17d, 17r
	c.reuneDescriptores()
	c.datosPersonales() // 17e
	c.derivados()       // 17f, 17s
	c.todoDeclarado()   // 17g
	c.salpicaduras()    // 17i
	c.etiquetas()       // 17j
	c.nodos()           // 17m
	c.sinDecir()        // 17n
	c.localizadores()   // 17o
	c.ficha()           // 17p
	c.marcosDeVolumen() // 17q
	c.descriptores()    // 17t, 17u
	c.extensiones()     // 18, 19
	c.unidades()        // 20
	c.fidelidad()       // 20 y 21 de la extensión
	c.resumen()         // 21
	return c
}

// ---------------------------------------------------------------------- 3 y 4: versión y contrato

var formaVersion = regexp.MustCompile(`^(0|[1-9]\d*)\.(0|[1-9]\d*)$`)

func (c *caso) manifiesto() bool {
	b, err := c.zip.lee("manifest.json")
	if err != nil {
		c.E("4", "§4", "manifest.json", "no se puede leer: %v", err)
		return false
	}
	v, err := leeJSON(b)
	if err != nil || obj(v) == nil {
		c.E("4", "§4", "manifest.json", "no es un objeto JSON")
		return false
	}
	c.man, c.manB = obj(v), b
	ver := "0.4"
	if x, hay := c.man["uos_version"]; hay {
		s, ok := x.(string)
		if !ok {
			c.E("4", "§4.1", "uos_version", "no es un texto")
			return false
		}
		ver = s
	} else {
		c.O("§4.1", "uos_version", "el manifiesto no declara versión; se lee como 0.4, que es su valor por defecto")
	}
	switch m := formaVersion.FindStringSubmatch(ver); {
	case m == nil:
		c.E("4", "§15", "uos_version", "no es una versión que se pueda reconocer")
		return false
	case ver == "0.4":
	case ver == "0.3":
		c.es03 = true
		c.traduceManifiesto()
	case m[1] != "0":
		c.E("4", "§15.1", "uos_version", "es de otra versión mayor, y este lector no la implementa")
		return false
	case len(m[2]) == 1 && m[2] < "4":
		c.E("4", "§15.3", "uos_version", "es una versión anterior que este lector no implementa")
		return false
	default:
		c.menor = true
		c.W("4", "§15.2", "uos_version", "declara %s y se lee como 0.4", ver)
		c.W("3", "§13.3", "", "no se comprueba contra el esquema de la 0.4, porque el contenedor es de una versión menor posterior")
	}
	esq := cargaEsquema("uos-manifest-0.4.schema.json")
	var f []fallo
	valida(esq, esq, c.man, "", &f)
	var ignorados []string
	for _, x := range f {
		if x.clase == "extra" && c.menor {
			ignorados = append(ignorados, x.ruta)
			continue
		}
		c.E("4", "§4", x.ruta, "%s", x.texto)
	}
	if len(ignorados) > 0 {
		c.W("4", "§15.2", "", "campos que este lector no conoce y no tiene en cuenta: %s", une(ignorados))
	}
	if len(f) > 0 && !c.menor {
		c.R("3", "§1.5", "manifest.json", "no valida contra el esquema publicado: %d fallos", len(f))
	}
	if c.errores() > 0 {
		return false
	}
	c.desgrana()
	return c.errores() == 0
}

func (c *caso) traduceManifiesto() {
	ext := obj(c.man["extensions"])
	for _, k := range claves(ext) {
		e := obj(ext[k])
		for _, campo := range []string{"name", "schema_id"} {
			if s := texto(e[campo]); s != "" {
				e[campo] = c.nombre(s, "extensions."+k)
			}
		}
		if n := c.nombre(k, "extensions."+k); n != k {
			delete(ext, k)
			ext[n] = e
		}
	}
	for _, campo := range []string{"extensions_used", "extensions_required"} {
		l := lista(c.man[campo])
		for i, x := range l {
			if s := texto(x); s != "" {
				l[i] = c.nombre(s, campo)
			}
		}
	}
}

// desgrana pasa el manifiesto a tipos y aplica las reglas que §13.3 (17h) atribuye al contrato.
func (c *caso) desgrana() {
	for i, x := range lista(c.man["assets"]) {
		o := obj(x)
		a := &asset{o: o, id: texto(o["id"]), kind: texto(o["kind"]), visit: texto(o["visit"]), uri: texto(o["uri"]),
			sha: texto(o["sha256"]), marco: texto(o["frame"]), sidecar: texto(o["sidecar_uri"]), capa: 1,
			partes: lista(o["parts"]), fuentes: cadenas(o["derived_from"])}
		a.bytes, _ = entero(o["bytes"])
		a.externo, _ = o["external"].(bool)
		if n, ok := entero(obj(o["regulatory"])["layer"]); ok {
			a.capa = n
		}
		r := a.ruta()
		if a.id == "" {
			r = fmt.Sprintf("assets[%d]", i)
		}
		if c.porID[a.id] != nil {
			c.E("4", "§4.2", r, "hay dos assets con el mismo id")
		}
		m := direccion.FindStringSubmatch(a.uri)
		switch {
		case a.externo && m == nil:
			c.E("4", "§3.4.3 (17h)", r, "está fuera del contenedor y su uri no es una dirección de contenido")
		case !a.externo && strings.HasPrefix(a.uri, "sha256:"):
			c.E("4", "§3.4.3 (17h)", r, "su uri es una dirección de contenido y no dice external: true")
		case m != nil && m[1] != a.sha:
			c.E("4", "§3.4.3 (17h)", r, "la huella de su uri no es la de su sha256")
		}
		c.fechaContrato(obj(o["acquisition"])["time"], r+".acquisition.time")
		c.assets = append(c.assets, a)
		if c.porID[a.id] == nil {
			c.porID[a.id] = a
		}
		if c.porURI[a.uri] == nil {
			c.porURI[a.uri] = a
		}
		if a.sidecar != "" {
			c.sidecars[a.sidecar] = true
		}
	}
	c.fechaContrato(c.man["created"], "created")
	c.fechaContrato(obj(obj(c.man["subject"])["consent"])["obtained"], "subject.consent.obtained")
	can := obj(c.man["canonical_frame"])
	c.canon = texto(can["id"])
	c.marcos[c.canon] = can
	for _, x := range lista(c.man["frames"]) {
		id := texto(obj(x)["id"])
		if y, ya := c.marcos[id]; ya {
			if !igualJSON(x, y) {
				c.O("§4.4", "frames["+id+"]", "hay dos marcos distintos con el mismo id; se usa el primero")
			}
			continue
		}
		c.marcos[id] = obj(x)
	}
	regs := map[string]bool{}
	for _, x := range lista(c.man["registrations"]) {
		o := obj(x)
		r := registro{o: o, id: texto(o["id"]), src: texto(o["source_frame"]), dst: texto(o["target_frame"]), finita: true}
		for i, n := range lista(o["transform_4x4_row_major"]) {
			f, ok := finito(n)
			r.finita = r.finita && ok
			if i < 16 {
				r.t[i] = f
			}
		}
		if regs[r.id] {
			c.O("§4.3", "registrations["+r.id+"]", "hay dos registros con el mismo id")
		}
		regs[r.id] = true
		c.fechaContrato(o["computed"], "registrations["+r.id+"].computed")
		c.regs = append(c.regs, r)
	}
}

func (c *caso) fechaContrato(v any, ruta string) {
	s, hay := v.(string)
	if !hay {
		return
	}
	if _, estricto, ok := instante(s); !ok {
		c.E("4", "§4.1", ruta, "no es una fecha RFC 3339")
	} else if !estricto {
		c.R("3", "§4.20", ruta, "no es un date-time RFC 3339 completo; se admite porque el ejemplo de la norma también lo escribe así")
	}
}

// --------------------------------------------------------------------------------------- el ZIP

func (c *caso) nombresDelZip() {
	for _, e := range c.zip.entradas {
		n, mal := e.nombre, ""
		for i := 0; i < len(n); i++ {
			if n[i] >= 0x80 || n[i] < 0x20 || n[i] == 0x7f {
				mal = "tiene caracteres que no son ASCII"
			}
		}
		switch {
		case n == "":
			mal = "está vacío"
		case strings.HasPrefix(n, "/"):
			mal = "empieza por /"
		case strings.Contains(n, `\`):
			mal = `usa \ como separador`
		case len(n) > 1 && n[1] == ':':
			mal = "no es relativo"
		case contiene(strings.Split(n, "/"), ".."):
			mal = "tiene un tramo .."
		}
		if mal != "" {
			c.E("17g", "§2.1", "", "el nombre de una entrada %s", mal)
		}
	}
}

// 17g. Se dan por declarados, además de los uri, los sidecar_uri (los nombra el manifiesto),
// views.json (ruta reservada, sin otro sitio donde declararse), la cadena (la miran 9 y 11) y las
// firmas (la 12 manda avisar, no rechazar).
func (c *caso) todoDeclarado() {
	dirs := []string{}
	for _, a := range c.assets {
		if !a.externo && a.esDirectorio() {
			dirs = append(dirs, strings.TrimSuffix(a.uri, "/")+"/")
		}
	}
	visto := map[string]bool{}
	for _, e := range c.zip.entradas {
		n := e.nombre
		if visto[n] {
			c.E("17g", "§2.1", n, "el nombre sale dos veces en el ZIP")
			continue
		}
		visto[n] = true
		if strings.HasSuffix(n, "/") {
			if e.tam > 0 || e.tamC > 0 {
				c.E("17g", "§2.1", n, "es una entrada de directorio y lleva contenido")
			}
			continue
		}
		declarada := n == "manifest.json" || n == "views.json" || n == cadena || strings.HasPrefix(n, firmas) || c.sidecars[n]
		if a := c.porURI[n]; a != nil && !a.externo {
			declarada = true
		}
		for _, d := range dirs {
			declarada = declarada || strings.HasPrefix(n, d) // lo de debajo lo mira la 7
		}
		if !declarada {
			c.E("17g", "§2", n, "está en el ZIP y el manifiesto no la declara")
		} else if c.sidecars[n] && c.porURI[n] == nil {
			c.O("§14.5", n, "el sidecar no está declarado como asset, así que nada da fe de sus bytes")
		}
		if _, err := c.zip.datos(e); err != nil && (n == "views.json" || c.porURI[n] == nil) {
			c.E("17g", "§13.3", n, "no se puede leer: %v", err)
		}
	}
	for range c.zip.ocultas {
		c.E("17g", "§2", "", "hay una entrada escrita en el fichero que el directorio central no nombra")
	}
}

// ------------------------------------------------------------------------------------- 5, 6, 7, 8

func (c *caso) contenidos() {
	var fuera []string
	for _, a := range c.assets {
		r := a.ruta()
		if a.externo {
			fuera = append(fuera, a.id)
		}
		if a.esDirectorio() {
			c.directorio(a)
		} else if !a.externo {
			if b, err := c.zip.lee(a.uri); err != nil {
				c.E("5", "§3.4.1", r, "%s: %v", a.uri, err)
			} else {
				if int64(len(b)) != a.bytes {
					c.E("5", "§3.4.1", r, "declara %d bytes y tiene %d", a.bytes, len(b))
				}
				if huella(b) != a.sha {
					c.E("5", "§3.4.1", r, "el sha256 declarado no es el del fichero")
				}
			}
		}
	}
	if len(fuera) > 0 {
		c.R("6", "§3.4.3", "", "%d originales van por referencia y no dentro: %s", len(fuera), une(fuera))
	}
	for _, a := range c.assets {
		if _, hay := a.o["sidecar_uri"].(string); hay {
			if _, err := c.objeto(a.sidecar); err != nil {
				c.E("8", "§4.2", a.ruta()+".sidecar_uri", "%s: %v", a.sidecar, err)
			}
		}
	}
}

func (c *caso) directorio(a *asset) {
	r := a.ruta()
	if len(a.partes) == 0 {
		c.E("7", "§3.4.2", r, "es un directorio y no lleva parts")
		return
	}
	if d := digestPartes(a.partes); d != a.sha {
		c.E("7", "§3.4.2", r, "el resumen de parts no es su sha256")
	}
	suma, declaradas := int64(0), map[string]bool{}
	pre := a.uri
	if !a.externo && !strings.HasSuffix(pre, "/") {
		c.E("7", "§3.4.2", r, "la serie viaja dentro y su uri no acaba en /")
		pre += "/"
	}
	for _, x := range a.partes {
		p := obj(x)
		n, _ := entero(p["bytes"])
		suma += n
		if a.externo {
			continue
		}
		ruta := pre + texto(p["name"])
		declaradas[ruta] = true
		if b, err := c.zip.lee(ruta); err != nil {
			c.E("7", "§3.4.2", ruta, "la parte declarada no se puede leer: %v", err)
		} else if int64(len(b)) != n || huella(b) != texto(p["sha256"]) {
			c.E("7", "§3.4.2", ruta, "la parte no es la que se declaró")
		}
	}
	if suma != a.bytes {
		c.E("7", "§3.4.2", r, "declara %d bytes y sus partes suman %d", a.bytes, suma)
	}
	if !a.externo {
		for _, e := range c.zip.entradas {
			if strings.HasPrefix(e.nombre, pre) && !strings.HasSuffix(e.nombre, "/") && !declaradas[e.nombre] {
				c.E("7", "§3.4.2", e.nombre, "está en la serie y parts no la declara")
			}
		}
	}
}

func digestPartes(partes []any) string {
	type par struct{ k, v string }
	var l []par
	todas := true
	for _, x := range partes {
		p := obj(x)
		todas = todas && texto(p["sop_instance_uid"]) != "" && texto(p["pixel_data_sha256"]) != ""
	}
	for _, x := range partes {
		p := obj(x)
		if todas {
			l = append(l, par{texto(p["sop_instance_uid"]), texto(p["pixel_data_sha256"])})
		} else {
			l = append(l, par{texto(p["name"]), texto(p["sha256"])})
		}
	}
	sort.SliceStable(l, func(i, j int) bool { return l[i].k < l[j].k })
	var b bytes.Buffer
	for _, p := range l {
		b.WriteString(p.k + "\x00" + p.v + "\n")
	}
	return huella(b.Bytes())
}

// -------------------------------------------------------------------------- 9, 10, 11, 12 y 17l

func (c *caso) procedencia() {
	p := obj(c.man["provenance"])
	previo := texto(p["prev_manifest_sha256"])
	ch, declarada := p["chain"].(string)
	n := 0
	for _, e := range c.zip.entradas {
		if strings.HasPrefix(e.nombre, firmas) && !strings.HasSuffix(e.nombre, "/") {
			n++
		} else if e.nombre == firmas {
			n += 0
		}
	}
	if n > 0 || c.zip.tiene(firmas) {
		c.W("12", "§11.1", firmas, "hay %d firmas que este validador no comprueba", n)
	}
	if !declarada {
		if previo != "" {
			c.W("10", "§11.1", "provenance", "dice cuál es la versión anterior, pero no trae la cadena: la historia no se puede recorrer")
		}
		if c.zip.tiene(cadena) {
			c.E("11", "§11.1", cadena, "está en el ZIP y el manifiesto no la declara")
		}
		return
	}
	if ch != cadena {
		c.E("9", "§11.1", "provenance.chain", "no es %s", cadena)
		if c.zip.tiene(cadena) {
			c.E("11", "§11.1", cadena, "está en el ZIP y el manifiesto no la declara")
		}
		return
	}
	o, err := c.objeto(cadena)
	if err != nil {
		c.E("9", "§11.1", cadena, "%v", err)
		return
	}
	if o["case_id"] != c.man["case_id"] {
		c.E("9", "§11.1", cadena, "es la cadena de otro caso")
	}
	links := lista(o["links"])
	if len(links) == 0 {
		c.E("9", "§11.1", cadena, "no tiene ningún eslabón")
		return
	}
	c.version = len(links)
	var antes time.Time
	previa := ""
	for i, x := range links {
		l, r := obj(x), fmt.Sprintf("%s#links[%d]", cadena, i)
		h := texto(l["manifest_sha256"])
		if !hex64.MatchString(h) {
			c.E("9", "§11.1", r, "no trae la huella de su manifiesto")
		}
		if texto(l["prev_manifest_sha256"]) != previa || l["prev_manifest_sha256"] != nil && !esTipo(l["prev_manifest_sha256"], "string") {
			c.E("9", "§11.1", r, "no apunta al eslabón anterior")
		}
		previa = h
		if v, ok := entero(l["version"]); !ok || v != int64(i+1) {
			c.E("17l", "§11.1", r, "no es la versión %d", i+1)
		}
		t, _, ok := instante(texto(l["created"]))
		if !ok {
			c.E("17l", "§11.1", r, "no dice cuándo se escribió")
			continue
		}
		if t.Before(antes) {
			c.E("17l", "§11.1", r, "es anterior al eslabón que va delante")
		}
		antes = t
	}
	u := obj(links[len(links)-1])
	if texto(u["manifest_sha256"]) != huella(c.manB) {
		c.E("9", "§11.1", cadena, "el último eslabón no es el de este manifiesto")
	}
	if texto(u["prev_manifest_sha256"]) != previo {
		c.E("9", "§11.1", cadena, "el último eslabón y el manifiesto no dicen la misma versión anterior")
	}
	if k, ok := entero(u["assets"]); ok && k != int64(len(c.assets)) {
		c.O("§11.1", cadena, "el último eslabón cuenta %d assets y el manifiesto tiene %d", k, len(c.assets))
	}
}

// --------------------------------------------------------------------------------- 13, 14 y 17k

func terna(v any) (vec, bool) {
	l := lista(v)
	if len(l) != 3 {
		return vec{}, false
	}
	var r vec
	for i := range l {
		f, ok := finito(l[i])
		if !ok {
			return r, false
		}
		r[i] = f
	}
	return r, true
}

func cruz(a, b vec) vec {
	return vec{a[1]*b[2] - a[2]*b[1], a[2]*b[0] - a[0]*b[2], a[0]*b[1] - a[1]*b[0]}
}
func norma(a vec) float64 { return math.Sqrt(a[0]*a[0] + a[1]*a[1] + a[2]*a[2]) }

func (c *caso) vistasJSON() {
	if !c.zip.tiene("views.json") {
		c.R("14", "§10", "", "no hay views.json: no trae vistas guardadas")
		return
	}
	o, err := c.objeto("views.json")
	vs, ok := o["views"].([]any)
	if err != nil || !ok {
		c.E("13", "§10", "views.json", "no se puede leer, o no tiene la lista views")
		return
	}
	c.vistas = len(vs)
	visitas, ids, volumen := map[string]bool{}, map[string]bool{}, false
	for _, v := range lista(c.man["visits"]) {
		visitas[texto(obj(v)["id"])] = true
	}
	for _, a := range c.assets {
		volumen = volumen || a.kind == "volume"
	}
	for i, x := range vs {
		v, r := obj(x), "views.json#"+etiqueta("views", i, x)
		id := texto(v["id"])
		if id == "" {
			c.E("13", "§10", r, "no tiene id")
		} else if ids[id] {
			c.E("13", "§10", r, "repite el id de otra vista")
		}
		ids[id] = true
		if !visitas[texto(v["visit"])] {
			c.E("13", "§10", r, "nombra una visita que el manifiesto no declara")
		}
		if _, ok := v["label"].(string); !ok {
			c.O("§10", r, "no tiene label")
		}
		for _, k := range []string{"mpr", "clip_planes"} {
			if hay := v[k] != nil; hay && !volumen {
				c.E("17k", "§10", r+"."+k, "está, y el caso no tiene volumen")
			} else if !hay && volumen {
				c.E("17k", "§10", r+"."+k, "falta, y el caso tiene volumen")
			}
		}
		cam := obj(v["camera"])
		p, ok1 := terna(cam["position"])
		t, ok2 := terna(cam["target"])
		u, ok3 := terna(cam["up"])
		if !ok1 || !ok2 || !ok3 {
			c.E("13", "§10", r+".camera", "no tiene position, target y up de tres números")
			continue
		}
		d := vec{t[0] - p[0], t[1] - p[1], t[2] - p[2]}
		if n := norma(d) * norma(u); n == 0 || norma(cruz(d, u))/n < 1e-3 {
			c.W("17k", "§10", r+".camera", "up va en la dirección de la mirada")
		}
		if f, hay := cam["fov"]; hay {
			if g, ok := finito(f); !ok {
				c.E("13", "§10", r+".camera.fov", "no es un número")
			} else if g < 5 || g > 120 {
				c.W("17k", "§10", r+".camera.fov", "se sale de lo razonable (de 5 a 120 grados)")
			}
		}
	}
}

// --------------------------------------------------------------------------------- 15, 15b y 16

func (c *caso) mano(m string) string {
	if h := texto(c.marcos[m]["handedness"]); h != "" {
		return h
	}
	return "right"
}

func (c *caso) geometria() {
	for i := range c.regs {
		r := &c.regs[i]
		ruta := "registrations[" + r.id + "]"
		r.listo = true
		for _, m := range []string{r.src, r.dst} {
			if c.marcos[m] == nil {
				c.E("15", "§3.2", ruta, "une un marco que el manifiesto no declara: %s", m)
				r.listo = false
			}
		}
		if mal := r.noRigida(c.mano(r.src) != c.mano(r.dst)); mal != "" {
			c.E("15", "§3.2", ruta, "la transformación no es rígida: %s", mal)
			r.listo = r.listo && r.finita && r.t.det3() != 0
		}
		if strings.HasPrefix(texto(r.o["operator"]), "auto:") && texto(r.o["verified_by"]) == "" {
			c.W("16", "§4.3", ruta, "registro provisional: lo hizo un programa y nadie lo ha revisado")
		}
	}
	for _, m := range claves(c.marcos) {
		if c.mano(m) != "right" {
			c.O("§3.2", "frames["+m+"]", "el marco no es de mano derecha")
		}
	}
	visto := map[string]bool{}
	for _, a := range c.assets {
		if visto[a.marco] {
			continue
		}
		visto[a.marco] = true
		if c.marcos[a.marco] == nil {
			c.E("15", "§3.2", a.ruta(), "está en un marco que el manifiesto no declara: %s", a.marco)
			continue
		}
		cs := c.caminos(a.marco)
		if len(cs) == 0 {
			c.E("15", "§3.2", a.ruta(), "su marco no llega al canónico por ningún registro: %s", a.marco)
			continue
		}
		d := 0.0
		for i := range cs {
			for j := i + 1; j < len(cs); j++ {
				d = math.Max(d, cs[i].t.distancia(cs[j].t))
			}
		}
		if d > 1e-3 {
			c.W("15b", "§3.2", "frames["+a.marco+"]", "hay %d caminos al marco canónico y discrepan en %.4g", len(cs), d)
		}
	}
}

// --------------------------------------------------------------------------------- 17, 17b, 17c

func (c *caso) capas() {
	for _, a := range c.assets {
		r := a.ruta()
		if a.enDerived() && a.capa != 3 {
			c.E("17", "§9", r, "está en derived/ y declara la capa %d", a.capa)
		}
		if !a.enDerived() && a.capa == 3 {
			c.E("17", "§9", r, "declara la capa 3 y no está en derived/")
		}
		if a.capa != 3 && a.esGLB() {
			if g, err := c.glb(a); err != nil {
				c.E("17b", "§5.3", a.uri, "%v", err)
			} else {
				if tieneClave(g.j, "uos_fdi") {
					c.E("17b", "§5.3", a.uri, "lleva uos_fdi, el código de diente de un modelo, y no es de la capa 3")
				}
				for _, p := range g.primitivas() {
					if _, hay := obj(p.o["attributes"])["_REGION_ID"]; hay {
						c.E("17b", "§5.3", a.uri, "lleva el atributo _REGION_ID y no es de la capa 3")
						break
					}
				}
			}
		}
		if a.capa != 3 && a.esPLY() {
			if p, err := c.ply(a); err != nil {
				c.E("17b", "§5.3", a.uri, "%v", err)
			} else if p.tiene("region_id") || contiene(p.otras, "region_id") {
				c.E("17b", "§5.3", a.uri, "lleva la propiedad region_id y no es de la capa 3")
			}
		}
		if a.capa == 2 && len(a.fuentes) == 0 {
			// El manifiesto de `valid.uos` (apéndice C) trae clinical/observations.json en la capa 2 con
			// derived_from vacío, y la norma dice que es válido: ahí la fuente la declara cada valor (17d).
			if !a.externo && a.uri == "clinical/observations.json" {
				c.R("17c", "§3.1", r, "es de la capa 2 y no declara de qué sale; lo declara cada uno de sus valores")
			} else {
				c.E("17c", "§3.1", r, "es de la capa 2 y no declara de qué sale")
			}
		}
		if a.uri == "scene/scene.glb" && !a.externo && len(a.fuentes) == 0 && a.capa != 2 {
			c.O("§5.1", r, "la escena no declara el original del que sale")
		}
	}
	for _, g := range c.regs {
		if strings.HasPrefix(texto(g.o["operator"]), "auto:") && obj(g.o["regulatory"]) == nil {
			c.E("17c", "§3.1", "registrations["+g.id+"]", "lo hizo un programa y no declara regulatory")
		}
	}
}

func tieneClave(v any, k string) bool {
	switch x := v.(type) {
	case objeto:
		for q, w := range x {
			if q == k || tieneClave(w, k) {
				return true
			}
		}
	case []any:
		for _, w := range x {
			if tieneClave(w, k) {
				return true
			}
		}
	}
	return false
}

// ------------------------------------------------------------------------------------ 17d y 17r

func (c *caso) clinica() {
	for _, e := range c.zip.entradas {
		n := e.nombre
		if strings.HasPrefix(n, "clinical/") && strings.HasSuffix(n, ".json") {
			o, err := c.objeto(n)
			if err != nil {
				c.E("17d", "§8", n, "%v", err)
				continue
			}
			c.nombre(texto(o["schema"]), n)
			capa := int64(1)
			if k, ok := entero(obj(o["regulatory"])["layer"]); ok {
				capa = k
				if k == 3 {
					c.E("17d", "§8", n, "declara la capa 3 fuera de derived/")
				}
			}
			for _, k := range claves(o) {
				if k != "regulatory" {
					c.valores(o[k], n+"#"+k, capa, false, "")
				}
			}
			c.mediciones(o, n)
		}
		if strings.HasPrefix(n, "derived/") && strings.HasSuffix(n, ".json") && !c.sidecars[n] {
			o, err := c.objeto(n)
			if err != nil {
				if a := c.porURI[n]; a != nil {
					c.E("17r", "§9", n, "%v", err)
				}
				continue
			}
			if c.nombre(texto(o["schema"]), n) == "uos-clinical/2.0" {
				c.mediciones(o, n)
			}
		}
	}
}

// valores recorre lo que hay en clinical/. La capa y las fuentes se heredan del objeto de fuera: la
// del fichero es la de los valores que no declaran la suya (§8).
func (c *caso) valores(v any, ruta string, capa int64, fuentes bool, _ string) {
	switch x := v.(type) {
	case []any:
		for i, w := range x {
			r := fmt.Sprintf("%s[%d]", ruta, i)
			if f := texto(obj(w)["fdi"]); esFDI(f) {
				r = fmt.Sprintf("%s[%s]", ruta, f)
			}
			c.valores(w, r, capa, fuentes, "")
		}
	case objeto:
		propia := false
		if k, ok := entero(obj(x["regulatory"])["layer"]); ok {
			capa, propia = k, true
		}
		fuentes = fuentes || len(lista(x["derived_from"])) > 0 || texto(x["derived_from"]) != ""
		if propia && capa == 3 {
			c.E("17d", "§8", ruta, "un valor declara la capa 3 fuera de derived/")
		}
		if propia && capa == 2 && !fuentes {
			c.E("17d", "§8", ruta, "un valor de la capa 2 no declara de qué sale")
		}
		if texto(x["derivation"]) == "inferred" && capa == 1 {
			c.E("17d", "§8", ruta, "lo propuso un modelo y se declara de la capa 1")
		}
		for _, k := range claves(x) {
			if k != "regulatory" {
				c.valores(x[k], ruta+"."+k, capa, fuentes, "")
			}
		}
	}
}

func (c *caso) mediciones(o objeto, n string) {
	v, hay := o["measurements"]
	if !hay || v == nil {
		return
	}
	l, ok := v.([]any)
	if !ok {
		c.E("17r", "§8", n+"#measurements", "no es una lista")
		return
	}
	for i, x := range l {
		r := fmt.Sprintf("%s#measurements[%d]", n, i)
		m, ok := x.(objeto)
		if !ok {
			c.E("17r", "§8", r, "no es una medición")
			continue
		}
		e, hay := m["error"]
		if !hay {
			continue
		}
		eo, ok := e.(objeto)
		if !ok {
			c.E("17r", "§8", r+".error", "error no es un objeto: si no se declaró, no se escribe")
			continue
		}
		if k := texto(eo["kind"]); k != "precision" && k != "accuracy" {
			c.E("17r", "§8", r+".error.kind", "no es precision ni accuracy")
		}
		if w, hay := eo["value"]; !hay {
			c.E("17r", "§8", r+".error.value", "falta; si no se sabe, se escribe null")
		} else if f, ok := finito(w); w != nil && (!ok || f < 0) {
			c.E("17r", "§8", r+".error.value", "no es null ni un número de cero en adelante")
		}
		if !legible(texto(eo["method"])) {
			c.E("17r", "§8", r+".error.method", "no dice cómo se calculó")
		}
		if y := extras(eo, "kind", "value", "method"); len(y) > 0 {
			c.E("17r", "§8", r+".error", "lleva claves de más: %d", len(y))
		}
	}
}

// ------------------------------------------------------------------------------------------- 17e

func (c *caso) datosPersonales() {
	d := obj(c.man["deidentification"])
	if !c.identificado() {
		if d == nil {
			c.E("17e", "§4.17", "deidentification", "phi_state no es identified y no dice qué se hizo para quitar la identidad")
		} else {
			ap := cadenas(d["applied_to"])
			for _, a := range c.assets {
				if (a.kind == "volume" || a.kind == "image2d") && !contiene(ap, a.id) {
					c.W("17e", "§4.17", a.ruta(), "no está en applied_to: no se le aplicó ninguna desidentificación")
				}
			}
			if d["date_shift_days"] != nil {
				c.E("17e", "§4.17", "deidentification.date_shift_days", "publica cuánto se movieron las fechas, y eso deshace la medida")
			}
		}
		if !contiene(cadenas(d["options"]), "CleanRecognizableVisualFeatures") {
			for _, a := range c.assets {
				if c.tieneCara(a) {
					c.E("17e", "§4.17", a.ruta(), "lleva la densidad de un volumen, de la que sale la cara, y options no dice CleanRecognizableVisualFeatures")
				}
			}
		}
	}
	alcance := cadenas(obj(obj(c.man["subject"])["consent"])["scope"])
	switch p := texto(c.man["purpose_of_use"]); {
	case p == "":
		c.R("17e", "§4.20", "purpose_of_use", "no declara para qué se emitió")
		c.motivo("no declara para qué se emitió")
	case !contiene(alcance, p):
		c.E("17e", "§4.20", "purpose_of_use", "se emitió para un uso que el consentimiento no incluye")
		c.motivo("el propósito no está en el consentimiento")
	}
}

func (c *caso) motivo(s string) {
	if !contiene(c.motivos, s) {
		c.motivos = append(c.motivos, s)
	}
}

// tieneCara: la capa es medida, o tiene una columna density, medida o no.
func (c *caso) tieneCara(a *asset) bool {
	for _, d := range c.desc {
		if d.capa != a {
			continue
		}
		if m, _ := d.o["measured"].(bool); m || columnaDe(d.o, "density") != nil {
			return true
		}
	}
	if a.esPLY() {
		if p, err := c.ply(a); err == nil && p.tiene("density") {
			return true
		}
	}
	return false
}

func columnaDe(o objeto, n string) objeto {
	for _, x := range lista(o["columns"]) {
		if texto(obj(x)["name"]) == n {
			return obj(x)
		}
	}
	return nil
}
