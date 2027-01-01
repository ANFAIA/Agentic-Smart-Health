package main

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"math"
	"strings"
	"time"
)

func (v *Validator) checkPhi() {
	phi := str(v.m["phi_state"])
	de := obj(v.m["deidentification"])
	opts := strset(arr(de["options"]))
	if (phi == "pseudonymized" || phi == "anonymized") && v.m["deidentification"] == nil {
		v.add("17e", "error", "§11 PHI", "Estado desidentificado requiere deidentification", "deidentification", false)
	}
	if de["date_shift_days"] != nil && phi != "identified" {
		v.add("17e", "error", "§11 PHI", "date_shift_days solo permitido en identified", "deidentification.date_shift_days", false)
	}
	applied := strset(arr(de["applied_to"]))
	for id, a := range v.assets {
		kind := str(a["kind"])
		if (kind == "volume" || kind == "image2d") && !applied[id] {
			v.add("17e", "warning", "§11 PHI", "Asset no figura en deidentification.applied_to", "assets["+id+"]", false)
		}
		for _, loc := range arr(a["locators"]) {
			l := obj(loc)
			if len(arr(a["locators"])) > 0 {
				v.add("17o", "warning", "§8 Locator", "Locator apunta fuera del contenedor y no se resolvió", "assets["+id+"].locators", true)
			}
			if !boolean(a["external"]) {
				v.add("17o", "error", "§8 Locator", "Locator en asset no externo", "assets["+id+"].locators", false)
			}
			if boolean(l["identifying"]) && (phi == "pseudonymized" || phi == "anonymized") {
				v.add("17o", "error", "§8 Locator", "Locator identificativo incompatible con phi_state", "assets["+id+"].locators", false)
			}
		}
	}
	if phi == "identified" || phi == "quarantined" {
		v.distributable = false
		v.reasons = append(v.reasons, "phi_state is "+phi)
	}
	if v.m["deidentification"] == nil {
		v.distributable = false
		v.reasons = append(v.reasons, "deidentification absent")
	}
	if v.m["purpose_of_use"] == nil {
		v.distributable = false
		v.reasons = append(v.reasons, "purpose_of_use absent")
	}
	if phi == "pseudonymized" || phi == "anonymized" {
		for id, a := range v.assets {
			isGaussian := v.isGaussianPayload(a)
			measured, density := false, false
			su := str(a["sidecar_uri"])
			if su != "" {
				d, _ := v.jsonFile(su)
				dm := obj(d)
				measured = boolean(dm["measured"])
				density = dm["density"] != nil
				for _, c := range arr(dm["columns"]) {
					if str(obj(c)["name"]) == "density" {
						density = true
					}
				}
			}
			uri := str(a["uri"])
			if strings.HasSuffix(uri, ".ply") {
				if p, e := parsePLY(v.bytes(uri)); e == nil && p.has("density") {
					density = true
				}
			}
			if isGaussian && (measured || density) && !opts["CleanRecognizableVisualFeatures"] {
				v.add("17e", "error", "§11 PHI", "Gaussian de volumen sin CleanRecognizableVisualFeatures", "assets["+id+"]", false)
			}
			if strings.HasSuffix(uri, ".ply") && su == "" {
				v.distributable = false
				v.reasons = append(v.reasons, "PLY descriptor absent")
			}
		}
	}
	if m := v.m["purpose_of_use"]; m != nil {
		scope := strset(arr(obj(obj(v.m["subject"])["consent"])["scope"]))
		if !scope[str(m)] {
			v.distributable = false
			v.reasons = append(v.reasons, "purpose_of_use not consented")
		}
	}
}
func (v *Validator) isGaussianPayload(a map[string]any) bool {
	uri := str(a["uri"])
	if strings.HasSuffix(uri, ".ply") {
		p, e := parsePLY(v.bytes(uri))
		if e != nil {
			return false
		}
		return p.has("density") || (p.has("scale_0") && p.has("rot_0"))
	}
	if strings.HasSuffix(uri, ".glb") {
		g, e := parseGLB(v.bytes(uri))
		if e != nil {
			return false
		}
		for _, primitive := range allPrims(g.Doc) {
			if obj(obj(primitive)["extensions"])["KHR_gaussian_splatting"] != nil {
				return true
			}
		}
	}
	return false
}
func (v *Validator) checkPayloads() { // layer 3 location, descriptor/PLY content, segmentations
	for id, a := range v.assets {
		uri := str(a["uri"])
		layer := number(obj(a["regulatory"])["layer"])
		if layer == 0 {
			layer = 1
		}
		under := strings.HasPrefix(uri, "derived/")
		if under && layer != 3 {
			v.add("17", "error", "§5 Inferencia", "Asset derived/ no declara capa 3", "assets["+id+"].regulatory", false)
		}
		if layer == 3 && !under {
			v.add("17", "error", "§5 Inferencia", "Capa 3 fuera de derived/", "assets["+id+"].regulatory", false)
		}
		for _, source := range arr(a["derived_from"]) {
			if _, ok := v.assets[str(source)]; !ok {
				v.add("17f", "error", "§17 Inferencia", "derived_from no declarado", "assets["+id+"].derived_from", false)
			}
		}
		if under {
			if str(a["sidecar_uri"]) == "" {
				v.add("17f", "error", "§17 Inferencia", "Asset derived sin sidecar", "assets["+id+"].sidecar_uri", false)
			} else {
				d, e := v.jsonFile(str(a["sidecar_uri"]))
				if e != nil {
					v.add("17f", "error", "§17 Inferencia", "Sidecar derived ilegible", str(a["sidecar_uri"]), false)
				} else {
					dm := obj(d)
					modelName := str(obj(dm["model"])["name"])
					unresolvedClinical := str(dm["schema"]) == "uos-clinical-inference/1.0" && str(dm["source_status"]) == "unresolved"
					if modelName == "" || (len(arr(dm["source_assets"])) == 0 && !unresolvedClinical) || dm["encoding"] == nil {
						v.add("17f", "error", "§17 Inferencia", "Sidecar derived carece model/source_assets/encoding", str(a["sidecar_uri"]), false)
					}
					for _, src := range arr(dm["source_assets"]) {
						if _, ok := v.assets[str(src)]; !ok {
							v.add("17f", "error", "§17 Inferencia", "source_assets no declarado", str(a["sidecar_uri"]), false)
						}
					}
					if len(arr(dm["source_assets"])) == 0 && unresolvedClinical {
						v.add("17f", "warning", "§17 Inferencia", "Provenance incompleta: source_status unresolved", str(a["sidecar_uri"]), false)
					}
					for _, label := range arr(obj(dm["labels"])["present"]) {
						n := fdiNumber(label)
						if n != 0 && !validFDI(n) {
							v.add("17f", "error", "§17 Inferencia", "labels.present contiene código FDI inválido", str(a["sidecar_uri"]), false)
							break
						}
					}
				}
			}
		}
		if strings.HasSuffix(uri, ".ply") {
			b := v.bytes(uri)
			if b == nil {
				continue
			}
			p, e := parsePLY(b)
			if e != nil {
				v.add("17b", "error", "§10 PLY", "PLY no se puede leer: "+e.Error(), uri, false)
				continue
			}
			if layer != 3 && p.has("region_id") {
				v.add("17b", "error", "§10 PLY", "Payload no capa3 contiene region_id", uri, false)
			}
			su := str(a["sidecar_uri"])
			if su == "" {
				if strings.HasPrefix(uri, "scene/") {
					v.add("17w", "warning", "§10 PLY", "PLY sin descriptor", uri, false)
				}
				continue
			}
			d0, e := v.jsonFile(su)
			if e != nil {
				continue
			}
			d := obj(d0)
			if int(number(d["n_primitives"])) != len(p.Rows) || str(d["frame"]) != str(a["frame"]) {
				v.add("17w", "warning", "§10 Descriptor", "Descriptor difiere en frame/count", su, false)
			}
			if str(d["profile"]) == "uos-twin/1.0" && obj(d["subsampling"])["occupancy"] == nil {
				v.add("17w", "warning", "§10 Descriptor", "uos-twin sin occupancy", su, false)
			}
			if d["measured"] == false {
				for _, c := range arr(d["columns"]) {
					if boolean(obj(c)["measured"]) {
						v.add("17u", "warning", "§10 Descriptor", "Column measured=true bajo measured=false", su, false)
						break
					}
				}
			}
			if dd := obj(d["density"]); dd != nil {
				read := str(dd["reading"])
				prof := str(d["profile"])
				if read == "" {
					if prof == "uos-twin/1.0" {
						read = "sample"
					} else if prof == "uos-twin-fitted/1.0" {
						read = "sum"
					}
				}
				if read == "" || !p.has("density") {
					v.add("17t", "error", "§10 Descriptor", "Densidad no interpretable o columna ausente", su, false)
				}
				if g := dd["grey_range"]; g != nil && len(arr(g)) != 2 {
					v.add("17t", "error", "§10 Descriptor", "grey_range debe tener dos números", su, false)
				}
			}
			if cg := d["color_gain"]; cg != nil {
				n := number(cg)
				if n <= 0 || math.IsNaN(n) || math.IsInf(n, 0) {
					v.add("17t", "error", "§10 Descriptor", "color_gain debe ser finito y > 0", su, false)
				}
			}
		}
		// glTF validation and scene extraneous labels
		if strings.HasSuffix(uri, ".glb") {
			b := v.bytes(uri)
			g, e := parseGLB(b)
			if e != nil {
				v.add("17i", "error", "§9 glTF", "GLB inválido: "+e.Error(), uri, false)
				continue
			}
			if uri == "scene/scene.glb" {
				scenes := arr(g.Doc["scenes"])
				if len(scenes) == 0 || len(arr(obj(scenes[0])["nodes"])) != 1 {
					v.add("17", "error", "§9 Escena", "scene[0] debe tener exactamente un root node", uri, false)
				} else {
					root := int(number(arr(obj(scenes[0])["nodes"])[0]))
					nodes := arr(g.Doc["nodes"])
					if root < 0 || root >= len(nodes) || obj(nodes[root])["mesh"] == nil {
						v.add("17", "error", "§9 Escena", "Root node no lleva la malla canónica", uri, false)
					}
				}
			}
			for _, pr0 := range allPrims(g.Doc) {
				pr := obj(pr0)
				att := obj(pr["attributes"])
				if layer != 3 && (att["_REGION_ID"] != nil || obj(pr["extras"])["uos_fdi"] != nil) {
					v.add("17b", "error", "§10 Picking", "GLB de capa no3 contiene FDI", uri, false)
				}
				ex := obj(pr["extensions"])["KHR_gaussian_splatting"]
				if ex != nil {
					ext := obj(ex)
					if str(ext["kernel"]) != "ellipse" || !(str(ext["colorSpace"]) == "srgb_rec709_display" || str(ext["colorSpace"]) == "lin_rec709_display") {
						v.add("17w", "warning", "§10 Splat", "kernel/colorSpace inválido o ausente", uri, false)
					}
					if pr["mode"] == nil || number(pr["mode"]) != 0 {
						v.add("17w", "warning", "§10 Splat", "Splat primitive no usa POINTS", uri, false)
					}
					degrees := map[int]map[int]bool{}
					for name := range att {
						const prefix = "KHR_gaussian_splatting:SH_DEGREE_"
						if !strings.HasPrefix(name, prefix) {
							continue
						}
						var degree, coefficient int
						if _, er := fmt.Sscanf(strings.TrimPrefix(name, prefix), "%d_COEF_%d", &degree, &coefficient); er == nil {
							if degrees[degree] == nil {
								degrees[degree] = map[int]bool{}
							}
							degrees[degree][coefficient] = true
						}
					}
					maxDegree := -1
					for degree := range degrees {
						if degree > maxDegree {
							maxDegree = degree
						}
					}
					for degree := 0; degree <= maxDegree; degree++ {
						coeffs := degrees[degree]
						if degree > 3 || len(coeffs) != 2*degree+1 {
							v.add("17i", "error", "§10 Splat", "Grado SH incompleto", uri, false)
							continue
						}
						for coeff := 0; coeff < 2*degree+1; coeff++ {
							if !coeffs[coeff] {
								v.add("17i", "error", "§10 Splat", "Grado SH presente pero incompleto", uri, false)
							}
						}
					}
					expectedCount := -1
					for _, key := range []string{"POSITION", "KHR_gaussian_splatting:SCALE", "KHR_gaussian_splatting:OPACITY", "KHR_gaussian_splatting:ROTATION", "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0"} {
						ix, ok := attrIndex(att[key])
						if !ok {
							v.add("17i", "error", "§10 Splat", "Falta atributo obligatorio "+key, uri, false)
							continue
						}
						vals, e := g.accessor(ix)
						if e != nil {
							sev := "error"
							if accessorUnsupported(g, ix) {
								sev = "warning"
							}
							v.add("17i", sev, "§10 Splat", "Accessor no comprobable: "+e.Error(), uri, false)
							continue
						}
						wantType := map[string]string{"POSITION": "VEC3", "KHR_gaussian_splatting:SCALE": "VEC3", "KHR_gaussian_splatting:OPACITY": "SCALAR", "KHR_gaussian_splatting:ROTATION": "VEC4", "KHR_gaussian_splatting:SH_DEGREE_0_COEF_0": "VEC3"}[key]
						if gltfAccessorType(g, ix) != wantType {
							v.add("17i", "error", "§10 Splat", "Tipo de accessor incorrecto para "+key, uri, false)
							continue
						}
						if expectedCount < 0 {
							expectedCount = len(vals)
						} else if len(vals) != expectedCount {
							v.add("17i", "error", "§10 Splat", "Accessors no comparten número de Gaussianas", uri, false)
						}
						for _, row := range vals {
							for _, x := range row {
								if math.IsNaN(x) || math.IsInf(x, 0) {
									v.add("17i", "error", "§10 Splat", "Accessor contiene valor no finito", uri, false)
								}
							}
							if strings.HasSuffix(key, "SCALE") {
								for _, x := range row {
									if x < 0 {
										v.add("17i", "error", "§10 Splat", "Scale negativa", uri, false)
									}
								}
							}
							if strings.HasSuffix(key, "OPACITY") && (row[0] < 0 || row[0] > 1) {
								v.add("17i", "error", "§10 Splat", "Opacity fuera de [0,1]", uri, false)
							}
							if strings.HasSuffix(key, "ROTATION") {
								sum := 0.
								for _, x := range row {
									sum += x * x
								}
								tolerance := 1e-3
								if g.componentType(ix) != 5126 {
									tolerance = 1e-2
								}
								if math.Abs(math.Sqrt(sum)-1) > tolerance {
									v.add("17i", "error", "§10 Splat", "Quaternion no unitario", uri, false)
								}
							}
						}
					}
				}
			}
		}
	}
}
func allPrims(doc map[string]any) []any {
	out := []any{}
	for _, m := range arr(doc["meshes"]) {
		out = append(out, arr(obj(m)["primitives"])...)
	}
	return out
}
func gltfAccessorType(g GLB, index int) string {
	acs := arr(g.Doc["accessors"])
	if index < 0 || index >= len(acs) {
		return ""
	}
	return str(obj(acs[index])["type"])
}
func accessorUnsupported(g GLB, index int) bool {
	acs := arr(g.Doc["accessors"])
	if index < 0 || index >= len(acs) {
		return false
	}
	a := obj(acs[index])
	if a["sparse"] != nil {
		return true
	}
	vi, ok := num(a["bufferView"])
	if !ok {
		return true
	}
	bvs := arr(g.Doc["bufferViews"])
	if int(vi) < 0 || int(vi) >= len(bvs) {
		return false
	}
	bv := obj(bvs[int(vi)])
	if obj(bv["extensions"])["EXT_meshopt_compression"] != nil {
		return true
	}
	bi := int(number(bv["buffer"]))
	buffers := arr(g.Doc["buffers"])
	if bi < 0 || bi >= len(buffers) {
		return false
	}
	return str(obj(buffers[bi])["uri"]) != "" || bi != 0
}
func (v *Validator) checkViews() {
	if v.files["views.json"] == nil {
		v.add("14", "warning", "§14 Vistas", "No hay views.json", "", true)
		return
	}
	x, e := v.jsonFile("views.json")
	if e != nil {
		v.add("13", "error", "§14 Vistas", "views.json ilegible", "views.json", false)
		return
	}
	views, isArray := obj(x)["views"].([]any)
	if !isArray {
		v.add("13", "error", "§14 Vistas", "views.json debe contener un array views", "views.json.views", false)
		return
	}
	seen := map[string]bool{}
	hasVol := false
	for _, a := range v.assets {
		if str(a["kind"]) == "volume" {
			hasVol = true
		}
	}
	for i, vw := range views {
		path := fmt.Sprintf("views[%d]", i)
		w := obj(vw)
		if w == nil {
			v.add("13", "error", "§14 Vistas", "View debe ser un objeto", path, false)
			continue
		}
		id := str(w["id"])
		if id == "" {
			v.add("13", "error", "§14 Vistas", "View sin id de texto", path+".id", false)
		}
		if id != "" && seen[id] {
			v.add("13", "error", "§14 Vistas", "ID duplicado", path+".id", false)
		}
		if id != "" {
			seen[id] = true
		}
		if _, ok := w["label"].(string); !ok {
			v.add("13", "error", "§14 Vistas", "View sin label de texto", path+".label", false)
		}
		visit, visitOK := w["visit"].(string)
		if !visitOK || !v.visits[visit] {
			v.add("13", "error", "§14 Vistas", "Visit de view no declarada", path+".visit", false)
		}
		cam := obj(w["camera"])
		if cam == nil {
			v.add("13", "error", "§14 Vistas", "camera debe ser un objeto", path+".camera", false)
		}
		pos, tgt := arr(cam["position"]), arr(cam["target"])
		up := arr(cam["up"])
		if len(pos) != 3 || len(tgt) != 3 || len(up) != 3 {
			v.add("13", "error", "§14 Vistas", "camera requiere position, target y up de tres números", path+".camera", false)
		}
		for _, vec := range [][]any{pos, tgt, up} {
			for _, component := range vec {
				if _, ok := num(component); !ok {
					v.add("13", "error", "§14 Vistas", "camera contiene coordenada no numérica", path+".camera", false)
				}
			}
		}
		if rawFOV, hasFOV := cam["fov"]; hasFOV {
			if _, ok := num(rawFOV); !ok {
				v.add("13", "error", "§14 Vistas", "camera.fov debe ser numérico", path+".camera.fov", false)
			}
		}
		if len(pos) == 3 && len(tgt) == 3 {
			d := 0.
			for j := 0; j < 3; j++ {
				dx := number(pos[j]) - number(tgt[j])
				d += dx * dx
			}
			if d == 0 {
				v.add("13", "error", "§14 Vistas", "Cámara mira desde su propia posición", path+".camera", false)
			}
		}
		if layers, exists := w["layers"]; exists {
			lm, ok := layers.(map[string]any)
			if !ok {
				v.add("13", "error", "§14 Vistas", "layers debe ser un mapa", path+".layers", false)
			} else {
				for name, raw := range lm {
					if name != "mesh" && name != "gs" && name != "volume" {
						continue
					}
					props := obj(raw)
					if props == nil {
						v.add("13", "error", "§14 Vistas", "estado de layer debe ser un objeto", path+".layers."+name, false)
						continue
					}
					if _, ok := props["visible"].(bool); !ok {
						v.add("13", "error", "§14 Vistas", "layer.visible debe ser booleano", path+".layers."+name+".visible", false)
					}
					if opacity, hasOpacity := props["opacity"]; !hasOpacity {
						v.add("13", "error", "§14 Vistas", "layer.opacity requerido", path+".layers."+name+".opacity", false)
					} else if n, ok := num(opacity); !ok || n < 0 || n > 1 {
						v.add("13", "error", "§14 Vistas", "layer.opacity debe estar entre 0 y 1", path+".layers."+name+".opacity", false)
					}
				}
			}
		}
		if rawMPR, exists := w["mpr"]; exists && rawMPR != nil {
			if _, ok := rawMPR.(map[string]any); !ok {
				v.add("13", "error", "§14 Vistas", "mpr debe ser objeto o null", path+".mpr", false)
			}
		}
		if rawClip, exists := w["clip_planes"]; exists && rawClip != nil {
			if _, ok := rawClip.([]any); !ok {
				v.add("13", "error", "§14 Vistas", "clip_planes debe ser array o null", path+".clip_planes", false)
			}
		}
		hasMPR, hasClip := w["mpr"] != nil, w["clip_planes"] != nil
		if hasVol && !hasMPR && !hasClip {
			v.add("17k", "error", "§14 Vistas", "Con volumen, debe declararse mpr, clip_planes o ambos", path, false)
		}
		if !hasVol && (hasMPR || hasClip) {
			v.add("17k", "error", "§14 Vistas", "Sin volumen, mpr/clip_planes deben ser null/ausentes", path, false)
		}
		if len(pos) == 3 && len(tgt) == 3 {
			dir := [3]float64{number(tgt[0]) - number(pos[0]), number(tgt[1]) - number(pos[1]), number(tgt[2]) - number(pos[2])}
			up := arr(cam["up"])
			if len(up) == 3 {
				dot := number(up[0])*dir[0] + number(up[1])*dir[1] + number(up[2])*dir[2]
				lnD := math.Sqrt(dir[0]*dir[0] + dir[1]*dir[1] + dir[2]*dir[2])
				lnU := math.Sqrt(number(up[0])*number(up[0]) + number(up[1])*number(up[1]) + number(up[2])*number(up[2]))
				if lnD == 0 || lnU == 0 || math.Abs(dot/(lnD*lnU)) > 0.999 {
					v.add("17k", "warning", "§14 Vistas", "camera.up paralelo a la dirección de vista", path+".camera.up", false)
				}
			}
			fov, ok := num(cam["fov"])
			if !ok {
				fov = 35
			}
			if fov < 1 || fov > 179 {
				v.add("17k", "warning", "§14 Vistas", "camera.fov fuera de 1–179 grados", path+".camera.fov", false)
			}
		}
	}
}
func (v *Validator) checkChain() {
	prov := obj(v.m["provenance"])
	chain := str(prov["chain"])
	prev := prov["prev_manifest_sha256"]
	if chain != "" {
		if chain != "provenance/chain.json" {
			v.add("9", "error", "§13 Provenance", "chain debe ser provenance/chain.json", "provenance.chain", false)
		}
		x, e := v.jsonFile(chain)
		if e != nil {
			v.add("9", "error", "§13 Provenance", "chain ausente/ilegible", chain, false)
		} else {
			cm := obj(x)
			if str(cm["case_id"]) != str(v.m["case_id"]) {
				v.add("9", "error", "§13 Provenance", "case_id chain no coincide", chain, false)
			}
			links := arr(cm["links"])
			if len(links) == 0 {
				v.add("9", "error", "§13 Provenance", "chain.links vacío", chain, false)
			} else {
				var previousHash string
				var previousCreated time.Time
				for i, l := range links {
					lm := obj(l)
					if number(lm["version"]) != float64(i+1) {
						v.add("17l", "error", "§13 Provenance", "version de chain no es i+1", chain, false)
					}
					manifestHash := str(lm["manifest_sha256"])
					linkPrev := str(lm["prev_manifest_sha256"])
					if !lowerHex64(manifestHash) {
						v.add("9", "error", "§13 Provenance", "manifest_sha256 de link inválido", chain, false)
					}
					if i == 0 && linkPrev != "" {
						v.add("9", "error", "§13 Provenance", "primer link de chain declara un prev inexistente", chain, false)
					}
					if i > 0 && linkPrev != previousHash {
						v.add("9", "error", "§13 Provenance", "Links de chain no enlazan hashes consecutivos", chain, false)
					}
					created, ce := time.Parse(time.RFC3339Nano, str(lm["created"]))
					if ce != nil {
						v.add("9", "error", "§13 Provenance", "created de link no es date-time", chain, false)
					} else if i > 0 && created.Before(previousCreated) {
						v.add("17l", "error", "§13 Provenance", "created de chain retrocede", chain, false)
					}
					previousCreated = created
					previousHash = manifestHash
				}
				last := obj(links[len(links)-1])
				if str(last["prev_manifest_sha256"]) != str(prev) {
					v.add("9", "error", "§13 Provenance", "prev_manifest_sha256 del último link no coincide", chain, false)
				}
				b := v.bytes("manifest.json")
				h := sha256.Sum256(b)
				if hex.EncodeToString(h[:]) != str(last["manifest_sha256"]) {
					v.add("9", "error", "§13 Provenance", "hash manifest no coincide con último link de chain", chain, false)
				}
			}
		}
	} else if prev != nil {
		v.add("10", "warning", "§13 Provenance", "Prev manifest sin chain: historial no recorrible", "provenance.prev_manifest_sha256", false)
	}
	if v.files["provenance/chain.json"] != nil && chain != "provenance/chain.json" {
		v.add("11", "error", "§13 Provenance", "Chain ZIP no declarado", "provenance/chain.json", false)
	}
	signatureDirectoryPresent := false
	for n := range v.files {
		if strings.HasPrefix(n, "provenance/signatures/") {
			signatureDirectoryPresent = true
			if !strings.HasSuffix(n, "/") {
				v.signatureCount++
			}
		}
	}
	if signatureDirectoryPresent {
		v.add("12", "warning", "§13 Provenance", fmt.Sprintf("%d firmas presentes, no verificadas", v.signatureCount), "provenance/signatures/", false)
	}
}
func (v *Validator) checkDistribution() { // normal flags + record gate + errors
	if v.m["purpose_of_use"] == nil {
		v.distributable = false
		v.reasons = append(v.reasons, "purpose_of_use absent")
	}
	for _, f := range v.findings {
		if f.Severity == "error" {
			v.distributable = false
		}
	}
	for id, a := range v.assets {
		if v.isGaussianPayload(a) && str(a["sidecar_uri"]) == "" {
			v.distributable = false
			v.reasons = append(v.reasons, "Gaussian PLY descriptor absent in "+id)
		}
		for _, loc := range arr(a["locators"]) {
			if boolean(obj(loc)["identifying"]) {
				v.distributable = false
				v.reasons = append(v.reasons, "identifying locator in "+id)
			}
		}
		if strings.HasPrefix(str(a["uri"]), "derived/") && number(obj(a["regulatory"])["layer"]) != 3 {
			v.distributable = false
		}
	}
	if raw := v.bytes("clinical/record.json"); raw != nil {
		x, e := parseJSON(raw)
		if e == nil {
			record := obj(x)
			purpose := str(record["purpose"])
			if purpose == "" {
				purpose = str(v.m["purpose_of_use"])
			}
			priority := ""
			for _, entry := range arr(record["entries"]) {
				en := obj(entry)
				if str(en["field"]) == "priority" && str(en["status"]) == "known" {
					priority = str(en["value"])
				}
			}
			for _, n := range arr(record["notices"]) {
				notice := obj(n)
				block := str(notice["action"]) == "block"
				if block && purpose != "lab_manufacturing" && oneOf(str(notice["state"]), "unknown", "not_asked") {
					block = false
				}
				if block && oneOf(purpose, "treatment", "second_opinion") && oneOf(priority, "urgent", "asap", "stat") {
					block = false
				}
				if block {
					v.distributable = false
					v.reasons = append(v.reasons, "record has block notice")
				}
			}
			for _, en := range arr(obj(x)["entries"]) {
				if enm := obj(en); enm["reviewed"] == false {
					v.distributable = false
					v.reasons = append(v.reasons, "record has unreviewed entry")
				}
			}
		}
	}
}
