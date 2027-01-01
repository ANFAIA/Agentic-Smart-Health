package main

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
)

type GLB struct {
	Doc map[string]any
	Bin []byte
}

func parseGLB(b []byte) (GLB, error) {
	var g GLB
	if len(b) < 20 || string(b[:4]) != "glTF" || binary.LittleEndian.Uint32(b[4:8]) != 2 {
		return g, fmt.Errorf("GLB header inválido")
	}
	ln := int(binary.LittleEndian.Uint32(b[8:12]))
	if ln > len(b) || ln < 20 {
		return g, fmt.Errorf("GLB length inválida")
	}
	off := 12
	for off+8 <= ln {
		n := int(binary.LittleEndian.Uint32(b[off : off+4]))
		typ := binary.LittleEndian.Uint32(b[off+4 : off+8])
		off += 8
		if n < 0 || off+n > ln {
			return g, fmt.Errorf("chunk GLB truncado")
		}
		switch typ {
		case 0x4e4f534a:
			if e := json.Unmarshal(b[off:off+n], &g.Doc); e != nil {
				return g, e
			}
		case 0x004e4942:
			g.Bin = b[off : off+n]
		}
		off += n
	}
	if g.Doc == nil {
		return g, fmt.Errorf("sin JSON GLB")
	}
	return g, nil
}
func (g GLB) accessor(idx int) ([][]float64, error) {
	acs := arr(g.Doc["accessors"])
	bvs := arr(g.Doc["bufferViews"])
	if idx < 0 || idx >= len(acs) {
		return nil, fmt.Errorf("accessor fuera de rango")
	}
	a := obj(acs[idx])
	if a["sparse"] != nil {
		return nil, fmt.Errorf("sparse accessor no comprobable")
	}
	if _, ok := num(a["bufferView"]); !ok {
		return nil, fmt.Errorf("accessor sin bufferView")
	}
	vi := int(number(a["bufferView"]))
	if vi < 0 || vi >= len(bvs) {
		return nil, fmt.Errorf("bufferView fuera de rango")
	}
	bv := obj(bvs[vi])
	bufferIndex := int(number(bv["buffer"]))
	buffers := arr(g.Doc["buffers"])
	if bufferIndex != 0 || len(buffers) == 0 || str(obj(buffers[bufferIndex])["uri"]) != "" {
		return nil, fmt.Errorf("buffer externo al BIN de GLB no comprobable")
	}
	bo := int(number(bv["byteOffset"]))
	ao := int(number(a["byteOffset"]))
	count := int(number(a["count"]))
	ct := int(number(a["componentType"]))
	typ := str(a["type"])
	comps := map[string]int{"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}[typ]
	sz := map[int]int{5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4}[ct]
	if comps == 0 || sz == 0 {
		return nil, fmt.Errorf("accessor type no soportado")
	}
	if count < 0 {
		return nil, fmt.Errorf("count accessor inválido")
	}
	stride := int(number(bv["byteStride"]))
	if stride == 0 {
		stride = comps * sz
	}
	if stride < comps*sz {
		return nil, fmt.Errorf("byteStride menor que el elemento")
	}
	normalized := boolean(a["normalized"])
	out := make([][]float64, count)
	for i := 0; i < count; i++ {
		out[i] = make([]float64, comps)
		for j := 0; j < comps; j++ {
			p := bo + ao + i*stride + j*sz
			if p < 0 || p+sz > len(g.Bin) {
				return nil, fmt.Errorf("accessor fuera de BIN")
			}
			switch ct {
			case 5120:
				out[i][j] = float64(int8(g.Bin[p]))
			case 5121:
				out[i][j] = float64(g.Bin[p])
			case 5122:
				out[i][j] = float64(int16(binary.LittleEndian.Uint16(g.Bin[p:])))
			case 5123:
				out[i][j] = float64(binary.LittleEndian.Uint16(g.Bin[p:]))
			case 5125:
				out[i][j] = float64(binary.LittleEndian.Uint32(g.Bin[p:]))
			case 5126:
				out[i][j] = float64(math.Float32frombits(binary.LittleEndian.Uint32(g.Bin[p:])))
			}
			if normalized {
				switch ct {
				case 5120:
					out[i][j] = math.Max(-1, out[i][j]/127)
				case 5121:
					out[i][j] /= 255
				case 5122:
					out[i][j] = math.Max(-1, out[i][j]/32767)
				case 5123:
					out[i][j] /= 65535
				case 5125:
					out[i][j] /= 4294967295
				case 5126:
					return nil, fmt.Errorf("float accessor no puede ser normalized")
				}
			}
		}
	}
	return out, nil
}
func (g GLB) componentType(idx int) int {
	acs := arr(g.Doc["accessors"])
	if idx < 0 || idx >= len(acs) {
		return 0
	}
	return int(number(obj(acs[idx])["componentType"]))
}
func attrs(g GLB) []map[string]any {
	var out []map[string]any
	for _, m := range arr(g.Doc["meshes"]) {
		for _, pr := range arr(obj(m)["primitives"]) {
			out = append(out, obj(obj(pr)["attributes"]))
		}
	}
	return out
}
func attrIndex(v any) (int, bool) { n, ok := v.(float64); return int(n), ok }
