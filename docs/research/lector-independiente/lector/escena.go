package main

// Lo justo de glTF binario y de PLY para comprobar y leer (§5).

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"errors"
	"fmt"
	"math"
	"strconv"
	"strings"
)

type glb struct {
	j   objeto
	bin []byte
}

// errNoLeido: es glTF correcto, pero este lector no sabe leerlo (comprimido, disperso o fuera del GLB).
var errNoLeido = errors.New("va comprimido, disperso o fuera del GLB, y este lector no lo lee")

func abreGLB(b []byte) (*glb, error) {
	if len(b) < 20 || string(b[:4]) != "glTF" || binary.LittleEndian.Uint32(b[4:]) != 2 {
		return nil, errors.New("no es un GLB de glTF 2.0")
	}
	if int(binary.LittleEndian.Uint32(b[8:])) != len(b) {
		return nil, errors.New("el GLB declara un tamaño que no es el suyo")
	}
	g := &glb{}
	for p, i := 12, 0; p < len(b); i++ {
		if p+8 > len(b) {
			return nil, errors.New("GLB cortado")
		}
		l, t := int(binary.LittleEndian.Uint32(b[p:])), binary.LittleEndian.Uint32(b[p+4:])
		if p+8+l > len(b) {
			return nil, errors.New("GLB cortado")
		}
		d := b[p+8 : p+8+l]
		switch {
		case i == 0:
			v, err := leeJSON(bytes.TrimRight(d, " \x00"))
			if t != 0x4E4F534A || err != nil || obj(v) == nil {
				return nil, errors.New("el primer trozo del GLB no es su JSON")
			}
			g.j = obj(v)
		case t == 0x004E4942 && g.bin == nil:
			g.bin = d
		}
		p += 8 + l
	}
	return g, nil
}

type primitiva struct {
	malla, n int
	o        objeto
}

func (g *glb) primitivas() []primitiva {
	var r []primitiva
	for i, m := range lista(g.j["meshes"]) {
		for k, p := range lista(obj(m)["primitives"]) {
			r = append(r, primitiva{i, k, obj(p)})
		}
	}
	return r
}

const khr = "KHR_gaussian_splatting"

func (p primitiva) splat() objeto { return obj(obj(p.o["extensions"])[khr]) }
func (p primitiva) esSplat() bool {
	_, hay := obj(p.o["extensions"])[khr]
	return hay
}

type columna struct {
	n, comp int
	v       []float64
	crudo   []byte // los bytes de los elementos, seguidos
	flotan  bool
}

var componentes = map[string]int{"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT2": 4, "MAT3": 9, "MAT4": 16}

func (g *glb) cuenta(acc any) (int, error) {
	i, ok := entero(acc)
	l := lista(g.j["accessors"])
	if !ok || i < 0 || int(i) >= len(l) {
		return 0, errors.New("nombra un accessor que no existe")
	}
	n, ok := entero(obj(l[i])["count"])
	if !ok || n < 0 {
		return 0, errors.New("tiene un accessor sin count")
	}
	return int(n), nil
}

func (g *glb) lee(acc any) (*columna, error) {
	n, err := g.cuenta(acc)
	if err != nil {
		return nil, err
	}
	i, _ := entero(acc)
	a := obj(lista(g.j["accessors"])[i])
	if a["sparse"] != nil {
		return nil, errNoLeido
	}
	comp := componentes[texto(a["type"])]
	ct, _ := entero(a["componentType"])
	tam := map[int64]int{5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}[ct]
	if comp == 0 || tam == 0 {
		return nil, errors.New("tiene un accessor de un tipo que glTF no define")
	}
	bi, hay := entero(a["bufferView"])
	vistas, buffers := lista(g.j["bufferViews"]), lista(g.j["buffers"])
	if !hay {
		return nil, errNoLeido // sin bufferView los datos los pone una extensión, o son todo ceros
	}
	if bi < 0 || int(bi) >= len(vistas) {
		return nil, errors.New("nombra un bufferView que no existe")
	}
	bv := obj(vistas[bi])
	if len(obj(bv["extensions"])) > 0 {
		return nil, errNoLeido
	}
	bu, _ := entero(bv["buffer"])
	if bu < 0 || int(bu) >= len(buffers) {
		return nil, errors.New("nombra un buffer que no existe")
	}
	if b := obj(buffers[bu]); b["uri"] != nil || bu != 0 {
		return nil, errNoLeido
	}
	o1, _ := entero(bv["byteOffset"])
	o2, _ := entero(a["byteOffset"])
	largo, _ := entero(bv["byteLength"])
	paso, _ := entero(bv["byteStride"])
	if paso == 0 {
		paso = int64(comp * tam)
	}
	ult := o2
	if n > 0 {
		ult = o2 + paso*int64(n-1) + int64(comp*tam)
	}
	if o1 < 0 || o2 < 0 || paso < int64(comp*tam) || ult > largo || o1+largo > int64(len(g.bin)) {
		return nil, errors.New("tiene un accessor que se sale de sus datos")
	}
	if n > len(g.bin) {
		return nil, errors.New("tiene un accessor que se sale de sus datos")
	}
	norm, _ := a["normalized"].(bool)
	c := &columna{n: n, comp: comp, v: make([]float64, 0, n*comp), flotan: ct == 5126}
	for k := 0; k < n; k++ {
		p := o1 + o2 + paso*int64(k)
		e := g.bin[p : p+int64(comp*tam)]
		c.crudo = append(c.crudo, e...)
		for q := 0; q < comp; q++ {
			c.v = append(c.v, numero(e[q*tam:], ct, norm))
		}
	}
	return c, nil
}

func numero(e []byte, ct int64, norm bool) float64 {
	le := binary.LittleEndian
	var v, tope float64
	switch ct {
	case 5126:
		return float64(math.Float32frombits(le.Uint32(e)))
	case 5120:
		v, tope = float64(int8(e[0])), 127
	case 5121:
		v, tope = float64(e[0]), 255
	case 5122:
		v, tope = float64(int16(le.Uint16(e))), 32767
	case 5123:
		v, tope = float64(le.Uint16(e)), 65535
	case 5125:
		v, tope = float64(le.Uint32(e)), 4294967295
	}
	if norm {
		return math.Max(v/tope, -1)
	}
	return v
}

// vertices cuenta los de la malla, o los de la nube si no hay malla. Varias primitivas pueden
// compartir un mismo accessor, y entonces se cuenta una vez.
func (g *glb) vertices() (int, any, error) {
	for _, quiereMalla := range []bool{true, false} {
		total, vistos, primero := 0, map[int64]bool{}, any(nil)
		for _, p := range g.primitivas() {
			if p.esSplat() == quiereMalla {
				continue
			}
			pos := obj(p.o["attributes"])["POSITION"]
			i, ok := entero(pos)
			if !ok || vistos[i] {
				continue
			}
			n, err := g.cuenta(pos)
			if err != nil {
				return 0, nil, err
			}
			vistos[i] = true
			if primero == nil {
				primero = pos
			}
			total += n
		}
		if primero != nil {
			if len(vistos) > 1 {
				primero = nil
			}
			return total, primero, nil
		}
	}
	return 0, nil, errors.New("no tiene ningún POSITION que contar")
}

func (g *glb) shaPosiciones(acc any) (string, error) {
	c, err := g.lee(acc)
	if err != nil {
		return "", err
	}
	h := sha256.Sum256(c.crudo)
	return hex.EncodeToString(h[:]), nil
}

// ---------------------------------------------------------------------------------------------- PLY

type propiedad struct{ nombre, tipo string }

type ply struct {
	formato     string
	comentarios []string
	n           int // vértices
	props       []propiedad
	otras       []string // propiedades de los demás elementos
	datos       []byte
	primero     bool // el elemento vertex es el primero, así que se sabe dónde empieza
	lista       bool // alguna propiedad de vertex es una lista
}

var tamPLY = map[string]int{"char": 1, "uchar": 1, "int8": 1, "uint8": 1, "short": 2, "ushort": 2, "int16": 2, "uint16": 2,
	"int": 4, "uint": 4, "int32": 4, "uint32": 4, "float": 4, "float32": 4, "double": 8, "float64": 8}

func abrePLY(b []byte) (*ply, error) {
	if !bytes.HasPrefix(b, []byte("ply")) {
		return nil, errors.New("no es un PLY")
	}
	p := &ply{n: -1}
	pos, elem, nElem := 0, "", 0
	for {
		f := bytes.IndexByte(b[pos:], '\n')
		if f < 0 {
			return nil, errors.New("la cabecera del PLY no termina")
		}
		l := strings.TrimRight(string(b[pos:pos+f]), "\r")
		pos += f + 1
		c := strings.Fields(l)
		if len(c) == 0 || l == "ply" {
			continue
		}
		switch c[0] {
		case "comment", "obj_info":
			p.comentarios = append(p.comentarios, strings.TrimSpace(strings.TrimPrefix(l, c[0])))
		case "format":
			if len(c) < 2 {
				return nil, errors.New("el PLY no dice su formato")
			}
			p.formato = c[1]
		case "element":
			if len(c) != 3 {
				return nil, errors.New("el PLY tiene un elemento mal escrito")
			}
			n, err := strconv.Atoi(c[2])
			if err != nil || n < 0 {
				return nil, errors.New("el PLY tiene un elemento sin cuenta")
			}
			elem = c[1]
			if elem == "vertex" {
				p.n, p.primero = n, nElem == 0
			}
			nElem++
		case "property":
			if len(c) < 3 {
				return nil, errors.New("el PLY tiene una propiedad mal escrita")
			}
			if elem == "vertex" {
				p.props = append(p.props, propiedad{c[len(c)-1], c[1]})
				p.lista = p.lista || c[1] == "list"
				if c[1] != "list" && tamPLY[c[1]] == 0 {
					return nil, errors.New("el PLY tiene una propiedad de un tipo desconocido")
				}
			} else {
				p.otras = append(p.otras, c[len(c)-1])
			}
		case "end_header":
			if p.n < 0 {
				return nil, errors.New("el PLY no tiene vértices")
			}
			p.datos = b[pos:]
			return p, p.cabe()
		}
	}
}

func (p *ply) paso() int {
	s := 0
	for _, q := range p.props {
		s += tamPLY[q.tipo]
	}
	return s
}

func (p *ply) cabe() error {
	if p.n > 0 && len(p.props) == 0 || p.n > len(p.datos) { // un vértice ocupa al menos un byte
		return errors.New("al PLY le faltan datos: está cortado")
	}
	switch p.formato {
	case "binary_little_endian", "binary_big_endian":
		if !p.lista && p.primero && p.n*p.paso() > len(p.datos) {
			return errors.New("al PLY le faltan datos: está cortado")
		}
	case "ascii":
	default:
		return errors.New("el PLY tiene un formato que no existe")
	}
	return nil
}

func (p *ply) tiene(nombre string) bool {
	for _, q := range p.props {
		if q.nombre == nombre {
			return true
		}
	}
	return false
}

// columnas lee las que se piden, o falla si falta alguna.
func (p *ply) columnas(nombres ...string) ([][]float64, error) {
	if p.lista || !p.primero {
		return nil, errors.New("el PLY tiene una forma que este lector no lee")
	}
	r := make([][]float64, len(nombres))
	des, tipo, orden := make([]int, len(nombres)), make([]string, len(nombres)), make([]int, len(nombres))
	for i, w := range nombres {
		r[i], des[i] = make([]float64, p.n), -1
		o := 0
		for k, q := range p.props {
			if q.nombre == w {
				des[i], tipo[i], orden[i] = o, q.tipo, k
			}
			o += tamPLY[q.tipo]
		}
		if des[i] < 0 {
			return nil, fmt.Errorf("el PLY no tiene la columna %s", w)
		}
	}
	if p.formato == "ascii" {
		c := strings.Fields(string(p.datos))
		if len(c) < p.n*len(p.props) {
			return nil, errors.New("al PLY le faltan datos: está cortado")
		}
		for k := 0; k < p.n; k++ {
			for i := range nombres {
				v, err := strconv.ParseFloat(c[k*len(p.props)+orden[i]], 64)
				if err != nil {
					return nil, errors.New("el PLY tiene algo que no es un número")
				}
				r[i][k] = v
			}
		}
		return r, nil
	}
	var bo binary.ByteOrder = binary.LittleEndian
	if p.formato == "binary_big_endian" {
		bo = binary.BigEndian
	}
	paso := p.paso()
	for k := 0; k < p.n; k++ {
		f := p.datos[k*paso : (k+1)*paso]
		for i := range nombres {
			r[i][k] = valorPLY(f[des[i]:], tipo[i], bo)
		}
	}
	return r, nil
}

func valorPLY(b []byte, t string, bo binary.ByteOrder) float64 {
	switch t {
	case "char", "int8":
		return float64(int8(b[0]))
	case "uchar", "uint8":
		return float64(b[0])
	case "short", "int16":
		return float64(int16(bo.Uint16(b)))
	case "ushort", "uint16":
		return float64(bo.Uint16(b))
	case "int", "int32":
		return float64(int32(bo.Uint32(b)))
	case "uint", "uint32":
		return float64(bo.Uint32(b))
	case "float", "float32":
		return float64(math.Float32frombits(bo.Uint32(b)))
	}
	return math.Float64frombits(bo.Uint64(b))
}

// shaPosiciones, para un PLY: x, y, z como float32 little-endian, seguidos. La norma solo define la
// huella para un accessor POSITION de glTF.
func (p *ply) shaPosiciones() (string, error) {
	c, err := p.columnas("x", "y", "z")
	if err != nil {
		return "", err
	}
	h := sha256.New()
	var b [4]byte
	for k := 0; k < p.n; k++ {
		for i := 0; i < 3; i++ {
			binary.LittleEndian.PutUint32(b[:], math.Float32bits(float32(c[i][k])))
			h.Write(b[:])
		}
	}
	return hex.EncodeToString(h.Sum(nil)), nil
}
