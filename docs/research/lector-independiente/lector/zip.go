package main

// Lectura del ZIP a mano (§2.1). No se usa archive/zip porque hacen falta tres cosas que no enseña:
// cuál es la primera entrada FÍSICA, si la cabecera local y el directorio central dicen lo mismo, y
// si hay una entrada escrita en el fichero que el directorio central calla.

import (
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"sort"
)

type entrada struct {
	nombre      string
	metodo      uint16
	metodoLocal uint16
	flags       uint16
	crc         uint32
	tamC, tam   uint64
	offset      uint64 // de la cabecera local
	inicio      uint64 // de los datos
	problema    string // por qué no se puede leer, o ""
}

type archivo struct {
	crudo    []byte
	entradas []*entrada // en orden físico
	porNom   map[string]*entrada
	ocultas  []string // cabeceras locales que el directorio central no nombra
}

func abreZip(b []byte) (*archivo, error) {
	const eocdMin = 22
	if len(b) < eocdMin {
		return nil, errors.New("demasiado corto para ser un ZIP")
	}
	fin := -1
	for i := len(b) - eocdMin; i >= 0 && i >= len(b)-eocdMin-65535; i-- {
		if binary.LittleEndian.Uint32(b[i:]) == 0x06054b50 && i+eocdMin+int(binary.LittleEndian.Uint16(b[i+20:])) <= len(b) {
			fin = i
			break
		}
	}
	if fin < 0 {
		return nil, errors.New("no hay directorio central: no es un ZIP o está cortado")
	}
	n := uint64(binary.LittleEndian.Uint16(b[fin+10:]))
	cdTam := uint64(binary.LittleEndian.Uint32(b[fin+12:]))
	cdOff := uint64(binary.LittleEndian.Uint32(b[fin+16:]))
	if fin >= 20 && binary.LittleEndian.Uint32(b[fin-20:]) == 0x07064b50 { // ZIP64
		p := binary.LittleEndian.Uint64(b[fin-12:])
		if p+56 <= uint64(len(b)) && binary.LittleEndian.Uint32(b[p:]) == 0x06064b50 {
			n = binary.LittleEndian.Uint64(b[p+32:])
			cdTam = binary.LittleEndian.Uint64(b[p+40:])
			cdOff = binary.LittleEndian.Uint64(b[p+48:])
		}
	}
	if cdOff > uint64(len(b)) || cdTam > uint64(len(b))-cdOff {
		return nil, errors.New("el directorio central apunta fuera del fichero")
	}
	a := &archivo{crudo: b, porNom: map[string]*entrada{}}
	p := cdOff
	for i := uint64(0); i < n; i++ {
		if p+46 > uint64(len(b)) || binary.LittleEndian.Uint32(b[p:]) != 0x02014b50 {
			return nil, fmt.Errorf("directorio central dañado en la entrada %d", i)
		}
		h := b[p:]
		ln, lx, lc := uint64(binary.LittleEndian.Uint16(h[28:])), uint64(binary.LittleEndian.Uint16(h[30:])), uint64(binary.LittleEndian.Uint16(h[32:]))
		if p+46+ln+lx+lc > uint64(len(b)) {
			return nil, fmt.Errorf("directorio central cortado en la entrada %d", i)
		}
		e := &entrada{
			nombre: string(h[46 : 46+ln]), flags: binary.LittleEndian.Uint16(h[8:]), metodo: binary.LittleEndian.Uint16(h[10:]),
			crc: binary.LittleEndian.Uint32(h[16:]), tamC: uint64(binary.LittleEndian.Uint32(h[20:])),
			tam: uint64(binary.LittleEndian.Uint32(h[24:])), offset: uint64(binary.LittleEndian.Uint32(h[42:])),
		}
		zip64(h[46+ln:46+ln+lx], e)
		a.entradas = append(a.entradas, e)
		p += 46 + ln + lx + lc
	}
	sort.SliceStable(a.entradas, func(i, j int) bool { return a.entradas[i].offset < a.entradas[j].offset })
	for _, e := range a.entradas {
		a.cabeceraLocal(e)
		if _, ya := a.porNom[e.nombre]; !ya {
			a.porNom[e.nombre] = e
		}
	}
	a.buscaOcultas(cdOff)
	return a, nil
}

func zip64(x []byte, e *entrada) {
	for len(x) >= 4 {
		id, l := binary.LittleEndian.Uint16(x), int(binary.LittleEndian.Uint16(x[2:]))
		x = x[4:]
		if l > len(x) {
			return
		}
		if id == 1 {
			c := x[:l]
			for _, v := range []*uint64{&e.tam, &e.tamC, &e.offset} {
				if *v == 0xffffffff && len(c) >= 8 {
					*v = binary.LittleEndian.Uint64(c)
					c = c[8:]
				}
			}
		}
		x = x[l:]
	}
}

func (a *archivo) cabeceraLocal(e *entrada) {
	b := a.crudo
	if e.offset+30 > uint64(len(b)) || binary.LittleEndian.Uint32(b[e.offset:]) != 0x04034b50 {
		e.problema = "no tiene cabecera local"
		return
	}
	h := b[e.offset:]
	ln, lx := uint64(binary.LittleEndian.Uint16(h[26:])), uint64(binary.LittleEndian.Uint16(h[28:]))
	e.metodoLocal = binary.LittleEndian.Uint16(h[8:])
	e.inicio = e.offset + 30 + ln + lx
	switch {
	case e.inicio > uint64(len(b)) || e.tamC > uint64(len(b))-e.inicio:
		e.problema = "sus datos se salen del fichero"
	case string(h[30:30+ln]) != e.nombre:
		e.problema = "la cabecera local y el directorio central le dan nombres distintos"
	case (e.flags|binary.LittleEndian.Uint16(h[6:]))&0x1 != 0:
		e.problema = "está cifrada"
	case e.metodo == 0 && e.tam != e.tamC:
		e.problema = "va sin comprimir y declara dos tamaños distintos"
	}
}

// buscaOcultas recorre los huecos entre entradas: lo que hay ahí y empieza como una entrada es una
// que el directorio central no nombra.
func (a *archivo) buscaOcultas(cdOff uint64) {
	pos := uint64(0)
	mira := func(hasta uint64) {
		if pos+30 <= hasta && hasta <= uint64(len(a.crudo)) && binary.LittleEndian.Uint32(a.crudo[pos:]) == 0x04034b50 {
			ln := uint64(binary.LittleEndian.Uint16(a.crudo[pos+26:]))
			if pos+30+ln <= hasta {
				a.ocultas = append(a.ocultas, string(a.crudo[pos+30:pos+30+ln]))
			}
		}
	}
	for _, e := range a.entradas {
		if e.offset > pos {
			mira(e.offset)
		}
		if f := e.inicio + e.tamC; f > pos && e.inicio > 0 {
			pos = f
		}
	}
	if cdOff > pos {
		mira(cdOff)
	}
}

var errFalta = errors.New("no está en el ZIP")

// lee da los bytes de una entrada, o por qué no se puede. Solo STORE: el resto no llega aquí.
func (a *archivo) lee(nombre string) ([]byte, error) {
	e := a.porNom[nombre]
	if e == nil {
		return nil, errFalta
	}
	return a.datos(e)
}

func (a *archivo) datos(e *entrada) ([]byte, error) {
	if e.problema != "" {
		return nil, errors.New(e.problema)
	}
	d := a.crudo[e.inicio : e.inicio+e.tamC]
	if crc32.ChecksumIEEE(d) != e.crc {
		return nil, errors.New("está dañada: no cuadra su CRC-32")
	}
	return d, nil
}

func (a *archivo) tiene(nombre string) bool { return a.porNom[nombre] != nil }
