package main

// La ficha dental (§8.1 y apéndice D). Los campos, las escalas y los convenios salen de tablas/,
// sacadas del propio apéndice D sin copiarlas a mano.

import (
	"embed"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

//go:embed tablas/*.tsv
var tablas embed.FS

const rutaFicha = "clinical/record.json"

type campo struct {
	objetivos  [][]string // cada opción, con sus partes; la del caso entero es la vacía
	repite     bool
	clase      string // texto, uno, varios, cierto, grado, fecha, dia, codigo, numero, natural, dientes, fichero, manifiesto
	ausente    bool
	opciones   []string
	escalas    []string
	otraEscala bool
	unidad     string
	min, max   float64
	identifica bool
}

var campos, escalas, convenios = leeTablas()
var entreTildes = regexp.MustCompile("`([^`]+)`")

func leeTSV(n string) [][]string {
	b, err := tablas.ReadFile("tablas/" + n)
	if err != nil {
		panic(err)
	}
	var r [][]string
	for _, l := range strings.Split(strings.TrimSpace(string(b)), "\n") {
		r = append(r, strings.Split(l, "\t"))
	}
	return r
}

func leeTablas() (map[string]campo, map[string][]string, map[string]string) {
	tildes := regexp.MustCompile("`([^`]+)`")
	cs, es, cv := map[string]campo{}, map[string][]string{}, map[string]string{}
	for _, f := range leeTSV("escalas.tsv") {
		es[f[0]] = strings.Split(f[1], " ")
	}
	for _, f := range leeTSV("convenios.tsv") {
		cv[f[0]] = f[1]
	}
	for _, f := range leeTSV("campos.tsv") {
		var c campo
		obj, rep := strings.CutSuffix(f[1], "; repeats")
		c.repite = rep
		for _, o := range strings.Split(obj, " or ") {
			if o == "case" {
				c.objetivos = append(c.objetivos, nil)
			} else {
				c.objetivos = append(c.objetivos, strings.Split(o, "+"))
			}
		}
		v, aus := strings.CutSuffix(f[2], "; or `absent`")
		c.ausente = aus
		for _, m := range tildes.FindAllStringSubmatch(v, -1) {
			c.opciones = append(c.opciones, m[1])
		}
		rango := func(s string) {
			if _, err := fmt.Sscanf(s, "%g to %g", &c.min, &c.max); err != nil {
				panic("rango que no se entiende: " + s)
			}
		}
		switch {
		case v == "text":
			c.clase = "texto"
		case v == "`true`":
			c.clase = "cierto"
		case strings.HasPrefix(v, "one of "):
			c.clase = "uno"
		case strings.HasPrefix(v, "any of "):
			c.clase = "varios"
		case strings.HasPrefix(v, "grade on "):
			c.clase = "grado"
			g, otra := strings.CutSuffix(strings.TrimPrefix(v, "grade on "), " or any other named scale")
			c.otraEscala, c.escalas = otra, strings.Split(g, " or ")
		case v == "date, year or month":
			c.clase = "fecha"
		case v == "full date":
			c.clase = "dia"
		case v == "typed code":
			c.clase = "codigo"
		case v == "list of teeth":
			c.clase = "dientes"
		case v == "a file of the case":
			c.clase = "fichero"
		case strings.HasPrefix(v, "whole number, "):
			c.clase = "natural"
			rango(strings.TrimPrefix(v, "whole number, "))
		case strings.HasPrefix(v, "number, "):
			c.clase = "numero"
			p := strings.Split(strings.TrimPrefix(v, "number, "), ", ")
			if len(p) == 2 {
				c.unidad = p[0]
			}
			rango(p[len(p)-1])
		case v == "---":
			c.clase = "manifiesto"
		default:
			panic("valor que no se entiende: " + v)
		}
		c.identifica = strings.Contains(f[3], "Identifies the patient")
		cs[f[0]] = c
	}
	return cs, es, cv
}

// legible: tiene algo que leer, no solo espacios o caracteres invisibles.
func legible(s string) bool {
	for _, r := range s {
		if unicode.IsGraphic(r) && !unicode.IsSpace(r) && !unicode.Is(unicode.Z, r) && !unicode.Is(unicode.Cf, r) &&
			!unicode.Is(unicode.Mn, r) && r != 0x2800 && r != 0x3164 && r != 0x115F && r != 0x1160 && r != 0xFFA0 {
			return true
		}
	}
	return false
}

var (
	uuid     = regexp.MustCompile(`^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$`)
	papel    = regexp.MustCompile(`^[a-z][a-z_]*$`)
	romano   = regexp.MustCompile(`^(X{0,3})(IX|IV|V?I{0,3})$`)
	versionC = regexp.MustCompile(`^\d[0-9A-Za-z.\-_]{0,19}$`)
	patrones = map[string]*regexp.Regexp{
		"snomed": regexp.MustCompile(`^\d{6,18}$`),
		"loinc":  regexp.MustCompile(`^\d{1,7}-\d$`),
		"atc":    regexp.MustCompile(`^[A-Z](\d\d([A-Z]([A-Z](\d\d)?)?)?)?$`),
		"omd":    regexp.MustCompile(`^\d\d\.(\d\d|[A-Z]\d)\.\d\d\.\d\d$`),
	}
	cieDiag = regexp.MustCompile(`^[A-Z]\d[0-9A-Z](\.[0-9A-Z]{1,4})?$`)
	ciePro  = regexp.MustCompile(`^[0-9A-HJ-NP-Z]{7}$`)
)

func codigoBueno(s string) bool {
	p := strings.Split(s, "|")
	if len(p) < 2 || len(p) > 3 || len(p) == 3 && !versionC.MatchString(p[1]) {
		return false
	}
	k := p[len(p)-1]
	if p[0] == "icd10es" {
		return cieDiag.MatchString(k) || ciePro.MatchString(k) && (strings.ContainsAny(k, "0123456789") || strings.HasSuffix(k, "ZZ"))
	}
	r := patrones[p[0]] // hl7 no se escribe nunca a mano
	return r != nil && r.MatchString(k) && (p[0] != "snomed" || verhoeff(k))
}

func verhoeff(s string) bool {
	d := [10][10]int{}
	for i := 0; i < 10; i++ { // el grupo diédrico D5
		for j := 0; j < 10; j++ {
			switch {
			case i < 5 && j < 5:
				d[i][j] = (i + j) % 5
			case i < 5:
				d[i][j] = (i+j-5)%5 + 5
			case j < 5:
				d[i][j] = (i-5-j+5)%5 + 5
			default:
				d[i][j] = (i - j + 5) % 5
			}
		}
	}
	p := [8][10]int{{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 5, 7, 6, 2, 8, 3, 0, 9, 4}}
	for i := 2; i < 8; i++ {
		for j := 0; j < 10; j++ {
			p[i][j] = p[i-1][p[1][j]]
		}
	}
	c := 0
	for i := 0; i < len(s); i++ {
		c = d[c][p[i%8][int(s[len(s)-1-i]-'0')]]
	}
	return c == 0
}

func anyo(s string) bool {
	n, err := strconv.Atoi(s)
	return len(s) == 4 && err == nil && n >= 1900 && n <= 2100
}

func fechaFicha(s string) bool { // día, mes o año
	switch len(s) {
	case 4:
		return anyo(s)
	case 7:
		return anyo(s[:4]) && fechaEntera(s+"-01")
	}
	return diaFicha(s)
}
func diaFicha(s string) bool { return fechaEntera(s) && anyo(s[:4]) }

func (c *caso) declarado(uri string) bool { return c.porURI[uri] != nil }

func (c *caso) ficha() {
	ext := obj(obj(c.man["extensions"])["uos_record"])
	hay := c.zip.tiene(rutaFicha)
	if !hay && ext == nil {
		return
	}
	antes := c.errores()
	defer func() {
		if c.errores() > antes {
			c.motivo("la ficha dental no se ha podido dar por buena")
		}
	}()
	e := func(r, f string, a ...any) { c.E("17p", "§8.1", r, f, a...) }
	switch {
	case ext == nil:
		e(rutaFicha, "está la ficha y no su extensión, uos_record")
	case !hay:
		e("extensions[uos_record]", "está la extensión y no la ficha")
		return
	case texto(ext["uri"]) != rutaFicha:
		e("extensions[uos_record].uri", "no lleva a %s", rutaFicha)
	}
	o, err := c.objeto(rutaFicha)
	if err != nil {
		e(rutaFicha, "%v", err)
		return
	}
	if texto(o["schema"]) != "uos-record/1.0" {
		e(rutaFicha+"#schema", "no es uos-record/1.0")
	}
	if n := len(extras(o, "schema", "purpose", "conventions", "vocabulary", "notices", "entries")); n > 0 {
		e(rutaFicha, "lleva %d claves que la norma no admite", n)
	}
	cv := obj(o["conventions"])
	bien := len(cv) == len(convenios)
	for k, t := range convenios {
		bien = bien && cv[k] == any(t)
	}
	if !bien {
		e(rutaFicha+"#conventions", "no es el texto exacto del apéndice D.3")
	}
	if p := o["purpose"]; p != nil {
		if !contiene([]string{"treatment", "lab_manufacturing", "second_opinion", "research", "model_training"}, texto(p)) {
			e(rutaFicha+"#purpose", "no es uno de los propósitos de §4.20")
		} else if m := texto(c.man["purpose_of_use"]); m != "" && m != texto(p) {
			e(rutaFicha+"#purpose", "no es el propósito del manifiesto")
		}
	}
	c.avisosFicha(o, e)
	c.vocabulario(o, e)
	l, ok := o["entries"].([]any)
	if !ok {
		e(rutaFicha+"#entries", "no es una lista")
		return
	}
	c.entradas(l, e)
}

func (c *caso) entradas(l []any, e func(string, string, ...any)) {
	ids, claves, conValor, ninguno := map[string]bool{}, map[string]bool{}, map[string]bool{}, map[string]string{}
	sinRevisar := 0
	for i, x := range l {
		r := fmt.Sprintf("%s#entries[%d]", rutaFicha, i)
		o, ok := x.(objeto)
		if !ok {
			e(r, "no es un objeto")
			continue
		}
		if n := len(extras(o, "id", "field", "target", "status", "value", "unit", "scale", "observed", "author", "source_ref", "reviewed", "personal")); n > 0 {
			e(r, "lleva %d claves que la norma no admite", n)
		}
		id := texto(o["id"])
		if !uuid.MatchString(id) {
			e(r+".id", "falta, o no es un UUID")
		} else if id = strings.ToLower(id); ids[id] {
			e(r+".id", "es el de otra entrada")
		}
		ids[id] = true
		nom := texto(o["field"])
		f, ok := campos[nom]
		if !ok {
			e(r+".field", "no está en la tabla de campos")
			continue
		}
		r = fmt.Sprintf("%s#entries[%d:%s]", rutaFicha, i, nom)
		if f.clase == "manifiesto" {
			e(r, "es un dato que va en el manifiesto, no en la ficha")
			continue
		}
		est := texto(o["status"])
		sabido := est == "known"
		if !contiene([]string{"known", "absent", "unknown", "not_asked"}, est) {
			e(r+".status", "no es uno de los cuatro estados")
		}
		if est == "absent" && !f.ausente {
			e(r+".status", "absent no es una respuesta para este campo")
		}
		tg, base := c.objetivo(o["target"], f, sabido, r, e)
		k := nom + "\x00" + tg
		if claves[k] {
			e(r, "otra entrada responde a lo mismo")
		}
		claves[k] = true
		if f.repite && f.clase == "texto" {
			q := nom + "\x00" + base
			if sabido {
				conValor[q] = true
			} else if est == "absent" {
				ninguno[q] = r
			}
		}
		if (o["value"] != nil) != sabido {
			e(r+".value", "tiene que haber valor cuando el estado es known, y solo entonces")
		}
		libre := false
		if sabido && o["value"] != nil {
			libre = c.valorFicha(o, nom, f, r, e)
		} else if o["scale"] != nil || o["unit"] != nil {
			e(r, "lleva escala o unidad y no tiene valor")
		}
		if v := o["observed"]; v != nil && !diaFicha(texto(v)) {
			e(r+".observed", "no es una fecha entre 1900 y 2100")
		}
		if v := o["author"]; v != nil && !papel.MatchString(texto(v)) {
			e(r+".author", "no es un papel")
		}
		if v := o["source_ref"]; v != nil && !c.declarado(texto(v)) {
			if direccion.MatchString(texto(v)) {
				c.W("17p", "§8.1", r+".source_ref", "es la huella de un documento que ningún asset declara")
			} else {
				e(r+".source_ref", "no es el uri de un asset declarado")
			}
		}
		rev, hayRev := o["reviewed"].(bool)
		if v := o["reviewed"]; v != nil && !hayRev {
			e(r+".reviewed", "no es verdadero ni falso")
		}
		if hayRev && !rev {
			c.motivo("la ficha tiene texto que nadie ha revisado")
		}
		if libre && !rev {
			sinRevisar++
		}
		if p, ok := o["personal"].(bool); p {
			e(r+".personal", "es una nota privada, y no puede viajar")
		} else if o["personal"] != nil && !ok {
			e(r+".personal", "no es verdadero ni falso")
		}
		if f.identifica && !c.identificado() {
			e(r, "identifica al paciente, y el caso no se declara identified")
		}
	}
	for _, q := range sortedKeys(ninguno) {
		if conValor[q] {
			e(ninguno[q], "dice que no hay ninguno y otra entrada da uno")
		}
	}
	if sinRevisar > 0 && !c.identificado() {
		c.W("17p", "§8.1", rutaFicha, "%d textos libres que nadie ha revisado, en un caso que no es identified", sinRevisar)
	}
}

func sortedKeys(m map[string]string) []string { return claves(m) }

var partesDe = map[string][]string{
	"arch": {"upper", "lower"}, "sextant": {"upper_right", "upper_front", "upper_left", "lower_left", "lower_front", "lower_right"},
	"surface": {"M", "D", "O", "I", "B", "L", "cervical", "root"}, "site": {"MB", "B", "DB", "ML", "L", "DL"},
	"root": {"single", "mesial", "distal", "mesiobuccal", "distobuccal", "palatal"}, "entrance": {"B", "L", "M", "D"},
}

// objetivo comprueba target y da dos claves: la suya, con el item, y la misma sin el item.
func (c *caso) objetivo(v any, f campo, sabido bool, r string, e func(string, string, ...any)) (string, string) {
	r += ".target"
	t := obj(v)
	if v != nil && t == nil {
		e(r, "no es un objeto")
		return "?", "?"
	}
	hay := c.formaObjetivo(t, r, e)
	if item, ok := entero(t["item"]); t["item"] != nil && ok && item >= 1 && !f.repite {
		e(r+".item", "lleva número, y este campo no se repite")
	}
	vale := false
	for _, op := range f.objetivos {
		if sabido {
			vale = vale || mismas(hay, op)
			continue
		}
		// Sin valor puede referirse a algo más ancho: deja partes fuera, o da el sextante o la arcada.
		vale = vale || dentro(hay, op)
		var ancho []string
		boca := false
		for _, p := range op {
			if contiene([]string{"tooth", "surface", "site", "root", "entrance", "sextant"}, p) {
				boca = true
			} else {
				ancho = append(ancho, p)
			}
		}
		if boca {
			vale = vale || dentro(hay, append([]string{"arch"}, ancho...)) || dentro(hay, append([]string{"sextant"}, ancho...))
		}
	}
	if !contiene(hay, "tooth") && (contiene(hay, "surface") || contiene(hay, "site") || contiene(hay, "root") || contiene(hay, "entrance")) {
		vale = false
	}
	if !vale {
		e(r, "no es a lo que se refiere este campo")
	}
	var b strings.Builder
	for _, k := range append([]string{"supernumerary"}, hay...) {
		if k == "supernumerary" && t[k] != true {
			continue
		}
		fmt.Fprintf(&b, "%s=%v;", k, t[k])
	}
	item := int64(1)
	if n, ok := entero(t["item"]); ok {
		item = n
	}
	return fmt.Sprintf("%s#%d", b.String(), item), b.String()
}

// formaObjetivo mira cada parte por separado y devuelve las que hay, sin item ni supernumerary.
func (c *caso) formaObjetivo(t objeto, r string, e func(string, string, ...any)) []string {
	var hay []string
	for _, k := range claves(t) {
		v := t[k]
		if v == nil {
			continue
		}
		ok := false
		switch k {
		case "arch", "sextant", "surface", "site", "root", "entrance":
			ok = contiene(partesDe[k], texto(v))
		case "tooth":
			ok = esFDI(texto(v))
		case "supernumerary":
			_, ok = v.(bool)
			ok = ok && (v == false || t["tooth"] != nil)
		case "order", "lesion", "item":
			n, es := entero(v)
			ok = es && n >= 1
		case "image":
			n, err := strconv.Atoi(texto(v))
			ok = err == nil && n >= 1 || c.declarado(texto(v))
		default:
			e(r, "lleva una clave que la norma no admite")
			continue
		}
		if !ok {
			e(r+"."+k, "no es un valor de la tabla")
		}
		if k != "supernumerary" && k != "item" {
			hay = append(hay, k)
		}
	}
	return hay
}

func dentro(a, b []string) bool {
	for _, x := range a {
		if !contiene(b, x) {
			return false
		}
	}
	return true
}
func mismas(a, b []string) bool { return len(a) == len(b) && dentro(a, b) }

// valorFicha comprueba el valor contra su fila y dice si es texto libre, o un grado en una escala
// que no está en la tabla.
func (c *caso) valorFicha(o objeto, nom string, f campo, r string, e func(string, string, ...any)) (libre bool) {
	v, t := o["value"], texto(o["value"])
	mal := func(s string) { e(r+".value", "%s", s) }
	if u := o["unit"]; f.unidad != "" && texto(u) != f.unidad {
		e(r+".unit", "no lleva la unidad de la tabla, %s", f.unidad)
	} else if f.unidad == "" && u != nil {
		e(r+".unit", "este campo no lleva unidad")
	}
	if f.clase != "grado" && o["scale"] != nil {
		e(r+".scale", "este campo no lleva escala")
	}
	unica := func(vale func(string) bool) bool {
		l, ok := v.([]any)
		visto := map[string]bool{}
		for _, x := range l {
			s, es := x.(string)
			if !es || visto[s] || !vale(s) {
				return false
			}
			visto[s] = true
		}
		return ok && len(l) > 0
	}
	switch f.clase {
	case "texto":
		if !legible(t) || utf8.RuneCountInString(t) > 2000 {
			mal("no es un texto con algo que leer, de hasta 2000 caracteres")
		}
		return true
	case "uno":
		if !contiene(f.opciones, t) {
			mal("no es una de las opciones del campo")
		}
	case "varios":
		if !unica(func(s string) bool { return contiene(f.opciones, s) }) {
			mal("no es una lista de opciones del campo, sin repetir y sin estar vacía")
		}
	case "dientes":
		if !unica(esFDI) {
			mal("no es una lista de dientes, sin repetir y sin estar vacía")
		}
	case "cierto":
		if v != true {
			mal("solo puede ser true")
		}
	case "fecha":
		n, es := entero(v)
		if !fechaFicha(t) && !(es && n >= 1900 && n <= 2100) {
			mal("no es un día, un mes o un año entre 1900 y 2100")
		}
	case "dia":
		if !diaFicha(t) {
			mal("no es una fecha completa entre 1900 y 2100")
		}
	case "codigo":
		if !codigoBueno(t) {
			mal("no es sistema|código, o el código no encaja con su sistema")
		}
	case "fichero":
		if !c.declarado(t) {
			mal("no es el uri de un asset declarado")
		}
	case "natural":
		if n, ok := entero(v); !ok || float64(n) < f.min || float64(n) > f.max {
			mal("no es un número entero dentro de su intervalo")
		}
	case "numero":
		if n, ok := finito(v); !ok || n < f.min || n > f.max {
			mal("no es un número dentro de su intervalo")
		}
	case "grado":
		esc := texto(o["scale"])
		if !legible(esc) {
			e(r+".scale", "un grado tiene que decir su escala")
			return false
		}
		vs := escalas[esc+", "+nom]
		if vs == nil {
			vs = escalas[esc]
		}
		switch {
		case !contiene(f.escalas, esc) && !f.otraEscala:
			e(r+".scale", "este campo no admite esa escala")
		case vs != nil:
			if !contiene(vs, t) {
				mal("no es un grado de su escala")
			}
		default:
			mays := len(t) >= 1 && len(t) <= 3 && strings.Trim(t, "ABCDEFGHIJKLMNOPQRSTUVWXYZ") == ""
			if t == "" || utf8.RuneCountInString(t) > 10 || strings.ContainsFunc(t, unicode.IsSpace) ||
				!(strings.ContainsAny(t, "0123456789") || romano.MatchString(t) || mays) {
				mal("no tiene forma de grado")
			}
			return true
		}
	}
	return false
}

func (c *caso) avisosFicha(o objeto, e func(string, string, ...any)) {
	v := o["notices"]
	if v == nil {
		return
	}
	l, ok := v.([]any)
	if !ok {
		e(rutaFicha+"#notices", "no es una lista")
		return
	}
	textos := func(v any) bool {
		l, ok := v.([]any)
		for _, x := range l {
			ok = ok && legible(texto(x))
		}
		return ok
	}
	for i, x := range l {
		r := fmt.Sprintf("%s#notices[%d]", rutaFicha, i)
		n := obj(x)
		if n == nil {
			e(r, "no es un objeto")
			continue
		}
		if len(extras(n, "action", "fields", "state", "targets", "values", "note", "source")) > 0 {
			e(r, "lleva claves que la norma no admite")
		}
		a, st := texto(n["action"]), texto(n["state"])
		if a != "block" && a != "warn" {
			e(r+".action", "no es block ni warn")
		}
		if a == "block" {
			c.motivo("la ficha trae un aviso que bloquea el envío")
		}
		if !contiene([]string{"blank", "unknown", "not_asked", "outdated", "unusual", "unchecked"}, st) {
			e(r+".state", "no es un estado de la tabla")
		}
		if !textos(n["fields"]) {
			e(r+".fields", "no es una lista de campos")
		}
		if !textos(n["source"]) {
			e(r+".source", "no dice qué fuente lo pide")
		}
		if n["values"] != nil && !textos(n["values"]) {
			e(r+".values", "no es una lista")
		}
		if n["note"] != nil && !legible(texto(n["note"])) {
			e(r+".note", "no es un texto")
		}
		if len(lista(n["fields"])) == 0 && n["note"] == nil {
			e(r, "no nombra ningún campo ni lo explica en note")
		}
		if st == "unchecked" && (len(lista(n["values"])) == 0 || n["note"] != nil) {
			e(r, "un aviso unchecked dice en values qué depende de la pregunta, y no lleva note")
		}
		if w := n["targets"]; w != nil {
			tl, ok := w.([]any)
			if !ok {
				e(r+".targets", "no es una lista")
			}
			for j, y := range tl {
				if obj(y) == nil {
					e(fmt.Sprintf("%s.targets[%d]", r, j), "no es un objeto")
					continue
				}
				c.formaObjetivo(obj(y), fmt.Sprintf("%s.targets[%d]", r, j), e)
			}
		}
	}
}

func (c *caso) vocabulario(o objeto, e func(string, string, ...any)) {
	v, r := o["vocabulary"], rutaFicha+"#vocabulary"
	if v == nil {
		return
	}
	w := obj(v)
	sis, ok := w["systems"].(objeto)
	cod, ok2 := w["codes"].([]any)
	_, ok3 := w["attribution"].([]any)
	if !ok || !ok2 || !ok3 || !legible(texto(w["mapping"])) || len(extras(w, "mapping", "systems", "codes", "attribution")) > 0 {
		e(r, "no tiene la forma de la tabla D.5")
		return
	}
	for i, x := range cod {
		k := obj(x)
		_, hayS := sis[texto(k["system"])]
		if _, ok := k["when"].(objeto); !ok || !hayS || texto(k["code"]) == "" || texto(k["display"]) == "" ||
			len(extras(k, "when", "scale", "system", "code", "display")) > 0 {
			e(fmt.Sprintf("%s.codes[%d]", r, i), "no tiene la forma de la tabla D.5")
		}
	}
}
