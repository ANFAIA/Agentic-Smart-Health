package main

import (
	"fmt"
	"math"
	"sort"
	"strings"
)

type Mat [16]float64

func ident() Mat { return Mat{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1} }
func mul(a, b Mat) (c Mat) {
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			for k := 0; k < 4; k++ {
				c[i*4+j] += a[i*4+k] * b[k*4+j]
			}
		}
	}
	return
}
func invRigid(a Mat) Mat {
	var c Mat
	for i := 0; i < 3; i++ {
		for j := 0; j < 3; j++ {
			c[i*4+j] = a[j*4+i]
		}
	}
	for i := 0; i < 3; i++ {
		c[i*4+3] = -(c[i*4]*a[3] + c[i*4+1]*a[7] + c[i*4+2]*a[11])
	}
	c[15] = 1
	return c
}

type edge struct {
	id, from, to string
	t            Mat
}

func (v *Validator) graph() []edge {
	out := []edge{}
	for _, r := range v.regs {
		raw := arr(r["transform_4x4_row_major"])
		if len(raw) != 16 {
			continue
		}
		var t Mat
		for i, x := range raw {
			t[i] = number(x)
		}
		out = append(out, edge{str(r["id"]), str(r["source_frame"]), str(r["target_frame"]), t})
	}
	return out
}
func (v *Validator) transform(from, to string) (Mat, bool) {
	if from == to {
		return ident(), true
	}
	es := v.graph()
	type state struct {
		f   string
		t   Mat
		ids string
	}
	q := []state{{from, ident(), ""}}
	seen := map[string]bool{from: true}
	for len(q) > 0 {
		s := q[0]
		q = q[1:]
		ns := []state{}
		for _, e := range es {
			if e.from == s.f {
				ns = append(ns, state{e.to, mul(e.t, s.t), s.ids + "/" + e.id})
			} else if e.to == s.f {
				ns = append(ns, state{e.from, mul(invRigid(e.t), s.t), s.ids + "/" + e.id})
			}
		}
		sort.Slice(ns, func(i, j int) bool { return ns[i].ids < ns[j].ids })
		for _, n := range ns {
			if n.f == to {
				return n.t, true
			}
			if !seen[n.f] {
				seen[n.f] = true
				q = append(q, n)
			}
		}
	}
	return ident(), false
}
func (v *Validator) checkFrames() {
	cf := str(obj(v.m["canonical_frame"])["id"])
	for _, id := range []string{cf} {
		_ = id
	}
	for _, r := range v.regs {
		for _, k := range []string{"source_frame", "target_frame"} {
			f := str(r[k])
			if _, ok := v.frames[f]; !ok {
				v.add("15", "error", "§6 Marcos", "Registro nombra frame no declarado", "registrations[]."+k, false)
			}
		}
		raw := arr(r["transform_4x4_row_major"])
		if len(raw) != 16 {
			v.add("15", "error", "§6 Marcos", "Transform debe tener 16 coeficientes", "registrations[].transform_4x4_row_major", false)
			continue
		}
		var a Mat
		for i, x := range raw {
			a[i] = number(x)
			if math.IsNaN(a[i]) || math.IsInf(a[i], 0) {
				v.add("15", "error", "§6 Marcos", "Transform no finita", "registrations[].transform_4x4_row_major", false)
			}
		}
		if math.Abs(a[12])+math.Abs(a[13])+math.Abs(a[14])+math.Abs(a[15]-1) > 0.002 {
			v.add("15", "error", "§6 Marcos", "Última fila no homogénea", "registrations[].transform_4x4_row_major", false)
		}
		for i := 0; i < 3; i++ {
			for j := 0; j < 3; j++ {
				dot := 0.
				for k := 0; k < 3; k++ {
					dot += a[i*4+k] * a[j*4+k]
				}
				target := 0.
				if i == j {
					target = 1
				}
				if math.Abs(dot-target) > 0.002 {
					v.add("15", "error", "§6 Marcos", "Matriz no rígida (RRᵀ)", "registrations[].transform_4x4_row_major", false)
				}
			}
		}
		det := a[0]*(a[5]*a[10]-a[6]*a[9]) - a[1]*(a[4]*a[10]-a[6]*a[8]) + a[2]*(a[4]*a[9]-a[5]*a[8])
		fromHand := str(v.frames[str(r["source_frame"])]["handedness"])
		toHand := str(v.frames[str(r["target_frame"])]["handedness"])
		if det < 0 && fromHand == toHand {
			v.add("15", "error", "§6 Marcos", "Transform refleja sin diferencia declarada de handedness", "registrations["+str(r["id"])+"].transform_4x4_row_major", false)
		}
	}
	for id, a := range v.assets {
		f := str(a["frame"])
		if _, ok := v.frames[f]; !ok {
			v.add("15", "error", "§6 Marcos", "Asset usa frame no declarado", "assets["+id+"].frame", false)
		} else if _, ok := v.transform(f, cf); !ok {
			v.add("15", "error", "§6 Marcos", "Frame de asset no alcanza canonical", "assets["+id+"].frame", false)
		} else {
			v.checkPathDisagreement(id, f, cf)
		}
	}
	// basic conventions and duplicate registration/frame ids
	seen := map[string]bool{}
	for _, r := range v.regs {
		id := str(r["id"])
		if seen[id] {
			v.add("17v", "warning", "§6 Marcos", "ID de registro duplicado", "registrations["+id+"]", true)
		}
		seen[id] = true
		if strings.HasPrefix(str(r["operator"]), "auto:") && r["verified_by"] == nil {
			v.add("16", "warning", "§7 Registro", "Registro provisional no revisado", "registrations["+id+"]", false)
		}
	}
	for id, f := range v.frames {
		if str(f["units"]) != "" && str(f["units"]) != "mm" {
			if id == cf {
				v.add("20", "error", "§6 Marcos", "canonical_frame.units debe ser mm", "canonical_frame.units", false)
			} else {
				v.add("17v", "warning", "§6 Marcos", "Frame no está en mm", "frames["+id+"].units", true)
			}
		}
		if str(f["handedness"]) != "" && str(f["handedness"]) != "right" {
			v.add("17v", "warning", "§6 Marcos", "Frame no es right-handed", "frames["+id+"].handedness", true)
		}
	}
}
func (v *Validator) checkRegistrationAndManifest() {
	m := v.m
	ext := obj(m["extensions"])
	used := strset(arr(m["extensions_used"]))
	req := strset(arr(m["extensions_required"]))
	for x := range used {
		if _, ok := ext[x]; !ok {
			v.add("18", "error", "§15 Extensiones", "extensions_used no está declarado", "extensions_used["+x+"]", false)
		}
	}
	for x := range req {
		if !used[x] {
			v.add("18", "error", "§15 Extensiones", "required no aparece en used", "extensions_required["+x+"]", false)
		}
	}
	for name, x := range ext {
		e := obj(x)
		if u := str(e["uri"]); u != "" {
			found := false
			for _, a := range v.assets {
				if str(a["uri"]) == u {
					found = true
				}
			}
			if !found {
				v.add("18", "error", "§15 Extensiones", "URI extensión no es asset declarado", "extensions["+name+"].uri", false)
			}
		}
		if !used[name] {
			v.add("19", "warning", "§15 Extensiones", "Extensión declarada pero no usada", "extensions["+name+"]", true)
		}
	}
	for x := range req {
		v.add("19", "warning", "§15 Extensiones", "Extensión requerida: el lector debe saberla", "extensions_required["+x+"]", true)
	}
	if m["purpose_of_use"] == nil {
		v.add("17e", "warning", "§12 Uso", "purpose_of_use no declarado", "purpose_of_use", false)
	} else {
		scope := strset(arr(obj(obj(m["subject"])["consent"])["scope"]))
		if !scope[str(m["purpose_of_use"])] {
			v.add("17e", "error", "§12 Uso", "purpose_of_use no está en el consentimiento", "purpose_of_use", false)
		}
	}
	hasBiteRegistration := false
	for _, r := range v.regs {
		if str(r["id"]) == "reg.mandible_to_maxilla" && str(r["method"]) == "bite_scan" {
			hasBiteRegistration = true
		}
	}
	if m["occlusion"] == nil && !hasBiteRegistration {
		v.add("17n", "warning", "§12 Oclusión", "Occlusion no declarado", "occlusion", true)
	}
	// frame convention warnings, bite and fitness
	cf := obj(m["canonical_frame"])
	useful := cf["anatomical"] != nil && str(cf["anatomical"]) != "device" && str(cf["anatomical"]) != ""
	if !useful {
		for id, f := range v.frames {
			if id == str(cf["id"]) || str(f["anatomical"]) == "" || str(f["anatomical"]) == "device" {
				continue
			}
			if _, ok := v.transform(id, str(cf["id"])); ok {
				useful = true
				break
			}
		}
	}
	if !useful {
		v.add("17n", "warning", "§12 Convención", "Canonical frame sin convención anatómica útil", "canonical_frame.anatomical", true)
	}
}
func strset(a []any) map[string]bool {
	m := map[string]bool{}
	for _, x := range a {
		m[str(x)] = true
	}
	return m
}

func (v *Validator) checkPathDisagreement(assetID, from, to string) {
	if from == to {
		return
	}
	edges := v.graph()
	paths := make([]Mat, 0, 4)
	steps := 0
	var visit func(string, Mat, map[string]bool)
	visit = func(frame string, composed Mat, seen map[string]bool) {
		if len(paths) >= 20000 || steps >= 20000 {
			return
		}
		steps++
		if frame == to {
			paths = append(paths, composed)
			return
		}
		for _, e := range edges {
			var next string
			var trans Mat
			if e.from == frame {
				next, trans = e.to, e.t
			} else if e.to == frame {
				next, trans = e.from, invRigid(e.t)
			} else {
				continue
			}
			if seen[next] {
				continue
			}
			seen[next] = true
			visit(next, mul(trans, composed), seen)
			delete(seen, next)
		}
	}
	visit(from, ident(), map[string]bool{from: true})
	if steps >= 20000 {
		v.add("15b", "warning", "§6 Marcos", "Se alcanzó el límite de 20000 pasos al explorar rutas", "assets["+assetID+"].frame", false)
	}
	if len(paths) < 2 {
		return
	}
	spread := 0.0
	for i := 1; i < len(paths); i++ {
		for j := 0; j < 16; j++ {
			spread = math.Max(spread, math.Abs(paths[0][j]-paths[i][j]))
		}
	}
	if spread > 1e-3 {
		v.add("15b", "warning", "§6 Marcos", fmt.Sprintf("Rutas de registro discrepan; spread máximo %.6g", spread), "assets["+assetID+"].frame", false)
	}
}
