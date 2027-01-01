package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
)

type Ply struct {
	Props    []string
	Types    []string
	Rows     []map[string]float64
	Comments []string
}

func parsePLY(b []byte) (Ply, error) {
	var p Ply
	i := bytes.Index(b, []byte("end_header"))
	if i < 0 {
		return p, fmt.Errorf("sin end_header")
	}
	he := i + len("end_header")
	if he < len(b) && b[he] == '\r' {
		he++
	}
	if he < len(b) && b[he] == '\n' {
		he++
	}
	lines := strings.Split(string(b[:i]), "\n")
	fmtx := ""
	n := 0
	vert := false
	for _, l := range lines {
		f := strings.Fields(strings.TrimSpace(l))
		if len(f) == 0 {
			continue
		}
		switch f[0] {
		case "format":
			if len(f) > 1 {
				fmtx = f[1]
			}
		case "comment":
			p.Comments = append(p.Comments, strings.TrimSpace(strings.TrimPrefix(strings.TrimSpace(l), "comment")))
		case "element":
			vert = len(f) > 2 && f[1] == "vertex"
			if vert {
				n, _ = strconv.Atoi(f[2])
			}
		case "property":
			if vert && len(f) >= 3 && f[1] != "list" {
				p.Types = append(p.Types, f[1])
				p.Props = append(p.Props, f[2])
			}
		}
	}
	if n < 0 || n > 50000000 {
		return p, fmt.Errorf("conteo PLY inválido")
	}
	p.Rows = make([]map[string]float64, 0, n)
	data := b[he:]
	if fmtx == "ascii" {
		r := strings.NewReader(string(data))
		for j := 0; j < n; j++ {
			var row map[string]float64
			row = map[string]float64{}
			for k, name := range p.Props {
				var s string
				if _, e := fmt.Fscan(r, &s); e != nil {
					return p, e
				}
				v, e := strconv.ParseFloat(s, 64)
				if e != nil {
					return p, e
				}
				row[name] = v
				_ = k
			}
			p.Rows = append(p.Rows, row)
		}
		return p, nil
	}
	if fmtx != "binary_little_endian" {
		return p, fmt.Errorf("format PLY no admitido: %s", fmtx)
	}
	r := bytes.NewReader(data)
	for j := 0; j < n; j++ {
		row := map[string]float64{}
		for k, name := range p.Props {
			t := p.Types[k]
			var v float64
			var e error
			switch t {
			case "char", "int8":
				var x int8
				e = binary.Read(r, binary.LittleEndian, &x)
				v = float64(x)
			case "uchar", "uint8":
				var x uint8
				e = binary.Read(r, binary.LittleEndian, &x)
				v = float64(x)
			case "short", "int16":
				var x int16
				e = binary.Read(r, binary.LittleEndian, &x)
				v = float64(x)
			case "ushort", "uint16":
				var x uint16
				e = binary.Read(r, binary.LittleEndian, &x)
				v = float64(x)
			case "int", "int32":
				var x int32
				e = binary.Read(r, binary.LittleEndian, &x)
				v = float64(x)
			case "uint", "uint32":
				var x uint32
				e = binary.Read(r, binary.LittleEndian, &x)
				v = float64(x)
			case "float", "float32":
				var x float32
				e = binary.Read(r, binary.LittleEndian, &x)
				v = float64(x)
			case "double", "float64":
				var x float64
				e = binary.Read(r, binary.LittleEndian, &x)
				v = x
			default:
				return p, fmt.Errorf("tipo PLY %s no soportado", t)
			}
			if e != nil {
				return p, e
			}
			if math.IsNaN(v) || math.IsInf(v, 0) {
				return p, fmt.Errorf("PLY nonfinite")
			}
			row[name] = v
		}
		p.Rows = append(p.Rows, row)
	}
	return p, nil
}
func (p Ply) has(s string) bool {
	for _, x := range p.Props {
		if x == s {
			return true
		}
	}
	return false
}
func readFull(r io.Reader) ([]byte, error) { return io.ReadAll(r) }
