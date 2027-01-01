package main

import (
	"errors"
	"regexp"
	"strings"
	"time"
)

type asset struct {
	o                                objeto
	id, kind, visit, uri, sha, marco string
	sidecar                          string
	bytes, capa                      int64
	externo                          bool
	partes                           []any
	fuentes                          []string
}

func (a *asset) ruta() string { return "assets[" + a.id + "]" }

// esDirectorio: lleva parts[], o su uri acaba en «/», o es un volumen, que según §6 es siempre una
// serie con una entrada por corte.
func (a *asset) esDirectorio() bool {
	return len(a.partes) > 0 || strings.HasSuffix(a.uri, "/") || a.kind == "volume" && a.externo
}

type caso struct {
	zip           *archivo
	man           objeto
	manB          []byte
	es03, menor   bool
	traducidos    map[string]bool
	assets        []*asset
	porID, porURI map[string]*asset
	sidecars      map[string]bool
	marcos        map[string]objeto
	canon         string
	regs          []registro
	desc          []*descriptor
	hallazgos     []hallazgo
	distribuible  bool
	motivos       []string
	vistas        int
	version       int
	ilegible      bool // no se llegó a leer el manifiesto
	rehusa        string
}

// descriptor de una capa de gaussianas (§5.6), sea un .gs.json o el .meta.json de la apariencia.
type descriptor struct {
	ruta string
	o    objeto
	capa *asset
}

var legado = map[string]string{ // §15.3
	"histora_clinical": "uos_clinical", "histora_clinical_inference": "uos_clinical_inference",
	"histora_gs_measured": "uos_gs_measured", "histora_reversible": "uos_reversible",
	"histora-clinical/2.0": "uos-clinical/2.0", "histora-clinical-inference/1.0": "uos-clinical-inference/1.0",
	"histora-reversible/1.0": "uos-reversible/1.0", "histora-twin/1.0": "uos-twin/1.0",
	"histora-twin-fitted/1.0": "uos-twin-fitted/1.0", "histora-gs-appearance/1.0": "uos-gs-appearance/1.0",
}

// nombre traduce los de 0.3, solo en un contenedor que declara 0.3, y avisa una vez de cada uno.
func (c *caso) nombre(s, ruta string) string {
	n, hay := legado[s]
	if !c.es03 || !hay {
		return s
	}
	if !c.traducidos[s] {
		c.traducidos[s] = true
		c.W("4", "§15.3", ruta, "nombre de la 0.3 leído como el de la 0.4: %s → %s", s, n)
	}
	return n
}

func (c *caso) json(ruta string) (any, error) {
	b, err := c.zip.lee(ruta)
	if err != nil {
		return nil, err
	}
	return leeJSON(b)
}

func (c *caso) objeto(ruta string) (objeto, error) {
	v, err := c.json(ruta)
	if err != nil {
		return nil, err
	}
	if o := obj(v); o != nil {
		return o, nil
	}
	return nil, errors.New("no es un objeto JSON")
}

func (c *caso) identificado() bool { return texto(c.man["phi_state"]) == "identified" }

var soloFecha = regexp.MustCompile(`^\d{4}-\d{2}-\d{2}$`)

// instante lee un date-time. La norma pide RFC 3339, pero su propio ejemplo de `obtained` (§4.20) es
// una fecha sola: se admite, y se cuenta como medianoche UTC.
func instante(s string) (t time.Time, estricto, ok bool) {
	if t, err := time.Parse(time.RFC3339Nano, strings.ToUpper(s)); err == nil {
		return t, true, true
	}
	for _, f := range []string{"2006-01-02T15:04:05.999999999", "2006-01-02"} {
		if t, err := time.Parse(f, s); err == nil {
			return t, false, true
		}
	}
	return time.Time{}, false, false
}

func fechaEntera(s string) bool {
	_, err := time.Parse("2006-01-02", s)
	return err == nil
}

// iso3950: permanentes 11–48 y temporales 51–85, sin el 0.
func iso3950(n int64) bool {
	d, u := n/10, n%10
	return d >= 1 && d <= 4 && u >= 1 && u <= 8 || d >= 5 && d <= 8 && u >= 1 && u <= 5
}

func esFDI(s string) bool {
	return len(s) == 2 && s[0] >= '0' && s[0] <= '9' && s[1] >= '0' && s[1] <= '9' && iso3950(int64(s[0]-'0')*10+int64(s[1]-'0'))
}

func (c *caso) glb(a *asset) (*glb, error) {
	b, err := c.zip.lee(a.uri)
	if err != nil {
		return nil, err
	}
	return abreGLB(b)
}

func (c *caso) ply(a *asset) (*ply, error) {
	b, err := c.zip.lee(a.uri)
	if err != nil {
		return nil, err
	}
	return abrePLY(b)
}

func (a *asset) esGLB() bool {
	return !a.externo && (strings.HasSuffix(strings.ToLower(a.uri), ".glb") || texto(a.o["media_type"]) == "model/gltf-binary")
}
func (a *asset) esPLY() bool {
	return !a.externo && strings.HasSuffix(strings.ToLower(a.uri), ".ply")
}
func (a *asset) enDerived() bool { return !a.externo && strings.HasPrefix(a.uri, "derived/") }
