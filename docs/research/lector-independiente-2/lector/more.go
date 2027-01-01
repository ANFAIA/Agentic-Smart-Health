package main

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"strings"
	"time"
)

func (v *Validator) checkMore() {
	v.checkVolumeContract()
	v.checkFidelity()
	v.checkSegBins()
	v.checkSceneNodes()
	v.checkClinicalFiles()
	v.checkRecordFull()
	v.checkProfileWarnings()
}

func (v *Validator) checkFidelity() {
	if !hasExtension(v.m, "uos_fidelity_provenance") {
		return
	}
	uri := str(obj(obj(v.m["extensions"])["uos_fidelity_provenance"])["uri"])
	if uri == "" {
		for _, a := range v.assets {
			if strings.HasPrefix(str(a["uri"]), "metadata/") && strings.Contains(str(a["uri"]), "fidelity-provenance") {
				uri = str(a["uri"])
				break
			}
		}
	}
	if uri == "" {
		v.add("20", "error", "§5 Fidelidad", "Extensión fidelity sin payload embebido", "extensions.uos_fidelity_provenance.uri", false)
		return
	}
	val, e := v.jsonFile(uri)
	if e != nil {
		v.add("20", "error", "§5 Fidelidad", "JSON de fidelity ilegible", uri, false)
		return
	}
	sb := v.bytes("schemas/uos-fidelity-provenance-1.0.schema.json")
	if sb == nil {
		f, er := osOpen("schemas/uos-fidelity-provenance-1.0.schema.json")
		if er == nil {
			sb, _ = io.ReadAll(f)
			f.Close()
		}
	}
	var sc map[string]any
	if len(sb) == 0 || json.Unmarshal(sb, &sc) != nil {
		v.add("20", "error", "§5 Fidelidad", "Schema fidelity ausente o ilegible", "schemas/uos-fidelity-provenance-1.0.schema.json", false)
		return
	}
	for _, msg := range (schemaCheck{defs: obj(sc["$defs"])}).check(val, sc, uri) {
		v.add("20", "error", "§5 Fidelidad", msg, uri, false)
	}
	records := obj(obj(val)["assets"])
	fidelityID := assetIDForURI(v.assets, uri)
	expectedIDs := map[string]bool{}
	for id, a := range v.assets {
		if id == fidelityID {
			continue
		}
		expectedIDs[id] = true
		raw, ok := records[id]
		if !ok {
			v.add("20", "error", "§5 Fidelidad", "Asset ausente del registro de fidelity", "metadata.assets["+id+"]", false)
			continue
		}
		rec := obj(raw)
		sources := strset(arr(rec["sources"]))
		manifestSources := strset(arr(a["derived_from"]))
		sourceStatus := str(rec["source_status"])
		if sourceStatus == "" {
			sourceStatus = "unresolved"
		}
		if !sameStringSet(sources, manifestSources) {
			v.add("21", "error", "§5 Procedencia", "Fidelity sources difieren de derived_from", "metadata.assets["+id+"]", false)
		}
		if number(obj(a["regulatory"])["layer"]) == 2 && len(manifestSources) == 0 && sourceStatus != "unresolved" {
			v.add("17c", "error", "§5 Capas", "Asset layer2 sin derived_from debe declarar source_status unresolved", "metadata.assets["+id+"].source_status", false)
		}
		if hasDuplicateString(arr(rec["sources"])) {
			v.add("21", "error", "§5 Procedencia", "Fidelity sources contiene referencias repetidas", "metadata.assets["+id+"].sources", false)
		}
		historyUnknown := true
		if b, ok := rec["prior_history_unknown"].(bool); ok {
			historyUnknown = b
		}
		if sourceStatus == "unresolved" && !historyUnknown {
			v.add("20", "error", "§5 Fidelidad", "Fuente unresolved no puede declarar historia conocida", "metadata.assets["+id+"].prior_history_unknown", false)
		}
		if historyUnknown {
			v.add("20", "warning", "§5 Fidelidad", "Historia previa desconocida", "metadata.assets["+id+"]", true)
		}
		p := obj(rec["process"])
		if p != nil && (str(p["reproducibility"]) == "" || str(p["reproducibility"]) == "unknown" || p["repeatability"] == nil || str(obj(p["repeatability"])["state"]) == "" || str(obj(p["repeatability"])["state"]) == "unknown") {
			v.add("21", "warning", "§5 Procedencia", "Reproducibilidad/repeatability desconocida", "metadata.assets["+id+"]", true)
		}
		v.checkFidelityClaims(id, rec)
		v.checkFidelityLosses(id, rec)
	}
	for id := range records {
		if !expectedIDs[id] {
			v.add("20", "error", "§5 Fidelidad", "Registro de fidelity no corresponde a asset declarado", "metadata.assets["+id+"]", false)
		}
	}
	v.checkFidelityInheritance(records, expectedIDs)
}

func (v *Validator) checkFidelityClaims(assetID string, rec map[string]any) {
	var walk func(any, string)
	walk = func(value any, at string) {
		switch item := value.(type) {
		case map[string]any:
			state := str(item["state"])
			evidence := arr(item["evidence"])
			_, hasValue := item["value"]
			_, isMetric := item["name"]
			_, isLoss := item["origin_asset"]
			_, isAssessment := item["task"]
			isClaim := !isMetric && !isLoss && !isAssessment && (hasValue || item["state"] != nil)
			if isClaim && state == "" {
				state = "unknown"
			}
			if isClaim && state == "unknown" && item["value"] != nil {
				v.add("20", "error", "§5 Fidelidad", "Claim unknown no puede contener value", at+".value", false)
			}
			if isClaim && state == "verified" && len(evidence) == 0 {
				v.add("20", "error", "§5 Fidelidad", "Claim verified requiere evidence", at+".evidence", false)
			}
			if isMetric && state == "unknown" && item["value"] != nil {
				v.add("20", "error", "§5 Fidelidad", "Metric unknown no puede declarar un value", at+".value", false)
			}
			if conclusion, exists := item["conclusion"]; exists {
				if state == "" {
					state = "unknown"
				}
				if state == "unknown" && str(conclusion) != "unknown" {
					v.add("20", "error", "§5 Fidelidad", "ClinicalAssessment unknown no puede sostener una conclusión", at+".conclusion", false)
				}
				if str(conclusion) != "unknown" && len(evidence) == 0 {
					v.add("20", "error", "§5 Fidelidad", "ClinicalAssessment requiere evidence para su conclusión", at+".evidence", false)
				}
			}
			for key, child := range item {
				if key == "evidence" || key == "reproducibility_evidence" || key == "reviews" {
					for i, evidenceItem := range arr(child) {
						e := obj(evidenceItem)
						ref := str(e["reference_asset"])
						if _, ok := v.assets[ref]; !ok {
							v.add("20", "error", "§5 Fidelidad", "Evidence referencia asset no declarado", fmt.Sprintf("%s[%d].reference_asset", at+"."+key, i), false)
						}
					}
				}
				walk(child, at+"."+key)
			}
		case []any:
			for i, child := range item {
				walk(child, fmt.Sprintf("%s[%d]", at, i))
			}
		}
	}
	walk(rec, "metadata.assets["+assetID+"]")
}

func (v *Validator) checkFidelityLosses(assetID string, rec map[string]any) {
	for _, key := range []string{"introduced_losses", "inherited_losses"} {
		seen := map[string]bool{}
		for i, raw := range arr(rec[key]) {
			loss := obj(raw)
			id := str(loss["id"])
			p := fmt.Sprintf("metadata.assets[%s].%s[%d]", assetID, key, i)
			if seen[id] {
				v.add("20", "error", "§5 Fidelidad", "Identificador de loss repetido en el asset", p+".id", false)
			}
			seen[id] = true
			origin := str(loss["origin_asset"])
			if _, ok := v.assets[origin]; !ok {
				v.add("20", "error", "§5 Fidelidad", "Loss referencia origin_asset no declarado", p+".origin_asset", false)
			}
		}
	}
}

func (v *Validator) checkFidelityInheritance(records map[string]any, expectedIDs map[string]bool) {
	state := map[string]uint8{}
	reportedCycles := map[string]bool{}
	var visit func(string)
	visit = func(id string) {
		if state[id] == 2 {
			return
		}
		if state[id] == 1 {
			if !reportedCycles[id] {
				reportedCycles[id] = true
				v.add("21", "error", "§5 Procedencia", "Ciclo en derived_from/fidelity sources", "assets["+id+"].derived_from", false)
			}
			return
		}
		state[id] = 1
		for _, source := range arr(v.assets[id]["derived_from"]) {
			if _, ok := expectedIDs[str(source)]; ok {
				visit(str(source))
			}
		}
		state[id] = 2
	}
	for id := range expectedIDs {
		visit(id)
	}
	introduced := map[string]string{}
	for assetID := range expectedIDs {
		rec := obj(records[assetID])
		for _, raw := range arr(rec["introduced_losses"]) {
			loss := obj(raw)
			id := str(loss["id"])
			if old, exists := introduced[id]; exists && old != assetID {
				v.add("20", "error", "§5 Fidelidad", "Loss event id se introduce en más de un asset", "metadata.assets["+assetID+"].introduced_losses", false)
			} else {
				introduced[id] = assetID
			}
		}
	}
	for assetID := range expectedIDs {
		asset := v.assets[assetID]
		rec := obj(records[assetID])
		want := map[string]any{}
		unknownSourceHistory := false
		for _, sourceID := range arr(asset["derived_from"]) {
			sourceKey := str(sourceID)
			sourceRec := obj(records[sourceKey])
			if sourceRec == nil {
				continue
			}
			if sourceRec["prior_history_unknown"] != false || str(sourceRec["source_status"]) == "unresolved" {
				unknownSourceHistory = true
			}
			for _, key := range []string{"introduced_losses", "inherited_losses"} {
				for _, raw := range arr(sourceRec[key]) {
					loss := obj(raw)
					id := str(loss["id"])
					if prior, exists := want[id]; exists && !same(prior, loss) {
						v.add("20", "error", "§5 Fidelidad", "Loss id tiene contenido distinto en dos fuentes", "metadata.assets["+assetID+"].inherited_losses", false)
					} else {
						want[id] = loss
					}
				}
			}
		}
		got := map[string]any{}
		for _, raw := range arr(rec["inherited_losses"]) {
			loss := obj(raw)
			got[str(loss["id"])] = loss
		}
		for id, expected := range want {
			actual, exists := got[id]
			if !exists {
				v.add("20", "error", "§5 Fidelidad", "Loss heredada ausente", "metadata.assets["+assetID+"].inherited_losses", false)
			} else if !same(expected, actual) {
				v.add("20", "error", "§5 Fidelidad", "Loss heredada modificada", "metadata.assets["+assetID+"].inherited_losses["+id+"]", false)
			}
		}
		for id := range got {
			if _, exists := want[id]; !exists {
				v.add("20", "error", "§5 Fidelidad", "Loss heredada no procede de sus fuentes", "metadata.assets["+assetID+"].inherited_losses["+id+"]", false)
			}
		}
		if unknownSourceHistory && rec["prior_history_unknown"] == false {
			v.add("20", "error", "§5 Fidelidad", "Derivado elimina la incertidumbre de historia heredada", "metadata.assets["+assetID+"].prior_history_unknown", false)
		}
	}
}

func sameStringSet(a, b map[string]bool) bool {
	if len(a) != len(b) {
		return false
	}
	for key := range a {
		if !b[key] {
			return false
		}
	}
	return true
}

func hasDuplicateString(values []any) bool {
	seen := map[string]bool{}
	for _, value := range values {
		s := str(value)
		if seen[s] {
			return true
		}
		seen[s] = true
	}
	return false
}
func assetIDForURI(as map[string]map[string]any, u string) string {
	for id, a := range as {
		if str(a["uri"]) == u {
			return id
		}
	}
	return ""
}

func (v *Validator) checkSegBins() {
	for _, a := range v.assets {
		uri := str(a["uri"])
		isSeg := strings.HasPrefix(uri, "derived/seg_")
		if !isSeg && str(a["sidecar_uri"]) == "" {
			continue
		}
		side := str(a["sidecar_uri"])
		var d map[string]any
		if side != "" {
			d0, e := v.jsonFile(side)
			if e == nil {
				d = obj(d0)
			}
		}
		enc := obj(d["encoding"])
		dtype := str(enc["dtype"])
		if isSeg && !strings.HasSuffix(uri, ".bin") {
			v.add("17j", "warning", "§10 Segmentación", "Formato de segmentación distinto de int16-le; índices no comprobados", uri, false)
			continue
		}
		if isSeg && dtype != "int16-le" {
			v.add("17j", "error", "§10 Segmentación", "dtype debe ser int16-le", side, false)
			continue
		}
		if dtype != "int16-le" {
			continue
		}
		b := v.bytes(uri)
		if b == nil {
			if boolean(a["external"]) {
				v.add("17j", "warning", "§10 Segmentación", "Payload int16-le externo: bytes e índices no comprobables", uri, false)
			} else {
				v.add("17j", "error", "§10 Segmentación", "Payload int16-le ausente", uri, false)
			}
			continue
		}
		countValue, countExists := enc["count"]
		countNumber, countIsNumber := num(countValue)
		if !countExists || !countIsNumber || countNumber < 0 || countNumber != math.Trunc(countNumber) || countNumber > float64(math.MaxInt/2) {
			v.add("17j", "error", "§10 Segmentación", "encoding.count debe ser entero no negativo", side, false)
			continue
		}
		count := int(countNumber)
		if len(b) != count*2 {
			v.add("17j", "error", "§10 Segmentación", "encoding.count no coincide con bytes", uri, false)
			continue
		}
		labels := map[int16]bool{}
		for i := 0; i < len(b); i += 2 {
			code := int16(binary.LittleEndian.Uint16(b[i:]))
			if code != 0 && !validFDI(int(code)) {
				v.add("17j", "error", "§10 Segmentación", "Código FDI inválido", fmt.Sprintf("%s[%d]", uri, i/2), false)
				break
			}
			labels[code] = true
		}
		var source map[string]any
		for _, sourceID := range arr(d["source_assets"]) {
			candidate := v.assets[str(sourceID)]
			if candidate == nil {
				continue
			}
			su := str(candidate["uri"])
			mt := str(candidate["media_type"])
			if strings.HasSuffix(su, ".ply") || strings.HasSuffix(su, ".glb") || strings.Contains(mt, "ply") || strings.Contains(mt, "gltf-binary") {
				source = candidate
				break
			}
		}
		if source == nil {
			v.add("17j", "warning", "§10 Segmentación", "El asset indexado no es GLB/PLY; count geométrico no comprobado", uri, false)
		} else if boolean(source["external"]) {
			v.add("17j", "warning", "§10 Segmentación", "Asset origen externo: count no comprobable", uri, false)
		} else {
			su := str(source["uri"])
			indexedCount := -1
			if strings.HasSuffix(su, ".ply") || strings.Contains(str(source["media_type"]), "ply") {
				p, er := parsePLY(v.bytes(su))
				if er == nil {
					indexedCount = len(p.Rows)
				}
			} else {
				g, er := parseGLB(v.bytes(su))
				if er == nil {
					indexedCount = 0
					for _, pr := range allPrims(g.Doc) {
						ix, ok := attrIndex(obj(obj(pr)["attributes"])["POSITION"])
						if ok {
							vals, ae := g.accessor(ix)
							if ae == nil {
								indexedCount += len(vals)
							} else {
								indexedCount = -1
								break
							}
						}
					}
				}
			}
			if indexedCount < 0 {
				v.add("17j", "warning", "§10 Segmentación", "Asset origen no se pudo leer para comprobar count", uri, false)
			} else if indexedCount != count {
				v.add("17j", "error", "§10 Segmentación", "encoding.count no coincide con geometría origen", uri, false)
			}
		}
		if expected := str(enc["source_positions_sha256"]); expected != "" {
			if source == nil || !strings.HasSuffix(str(source["uri"]), ".glb") {
				v.add("17j", "warning", "§10 Segmentación", "source_positions_sha256 solo se puede comprobar en GLB", uri, false)
			} else if boolean(source["external"]) {
				v.add("17j", "warning", "§10 Segmentación", "POSITION del asset externo no comprobable", uri, false)
			} else {
				v.checkPositionHash(uri, source, expected)
			}
		}
		modelOutput, modelOutputPresent := d["model_output"]
		if modelOutputPresent && str(modelOutput) != "changed" && str(modelOutput) != "unchanged" && str(modelOutput) != "unverifiable" {
			v.add("17s", "error", "§17 Segmentación", "model_output inválido", side, false)
		}
		correctionValue, correctionsPresent := d["corrections"]
		corrections, correctionsObject := correctionValue.(map[string]any)
		if correctionsPresent && (!correctionsObject || len(corrections) == 0) {
			v.add("17s", "error", "§17 Segmentación", "corrections debe ser un objeto no vacío", side, false)
		}
		if str(modelOutput) == "unchanged" && correctionsPresent {
			v.add("17s", "error", "§17 Segmentación", "unchanged no puede tener corrections", side, false)
		}
		if str(modelOutput) == "changed" && !correctionsPresent {
			v.add("17s", "error", "§17 Segmentación", "changed requiere corrections", side, false)
		}
		if correctionsObject {
			for tooth, correction := range corrections {
				toothNum := mustInt(tooth)
				if !validFDI(toothNum) || !labels[int16(toothNum)] {
					v.add("17s", "error", "§17 Segmentación", "Corrección de diente no presente en códigos", side, false)
				}
				c := obj(correction)
				if c["by"] != "dentist" && c["by"] != "hygienist" && c["by"] != "technician" {
					v.add("17s", "error", "§17 Segmentación", "corrections.by inválido", side, false)
				}
				if _, de := time.Parse("2006-01-02", str(c["date"])); de != nil {
					v.add("17s", "error", "§17 Segmentación", "corrections.date inválida", side, false)
				}
				if strings.TrimSpace(str(c["source"])) == "" {
					v.add("17s", "error", "§17 Segmentación", "corrections.source vacío", side, false)
				}
				changed, ok := num(c["vertices_changed"])
				if !ok || changed < 0 || changed != math.Trunc(changed) || changed > float64(count) {
					v.add("17s", "error", "§17 Segmentación", "vertices_changed debe ser entero no negativo y no superar count", side, false)
				}
				for key := range c {
					if key != "by" && key != "date" && key != "source" && key != "vertices_changed" {
						v.add("17s", "error", "§17 Segmentación", "Clave desconocida en correction", side+".corrections["+tooth+"]", false)
					}
				}
			}
		}
	}
}
func (v *Validator) checkPositionHash(uri string, src map[string]any, expected string) {
	g, e := parseGLB(v.bytes(str(src["uri"])))
	if e != nil {
		return
	}
	h := sha256.New()
	for _, pr := range allPrims(g.Doc) {
		ix, ok := attrIndex(obj(obj(pr)["attributes"])["POSITION"])
		if !ok {
			continue
		}
		vals, e := g.accessor(ix)
		if e != nil {
			continue
		}
		for _, row := range vals {
			for _, x := range row {
				_ = binary.Write(h, binary.LittleEndian, float32(x))
			}
		}
	}
	if hex.EncodeToString(h.Sum(nil)) != expected {
		v.add("17j", "error", "§10 Segmentación", "source_positions_sha256 no coincide", uri, false)
	}
}
func validFDI(n int) bool {
	quadrant, tooth := n/10, n%10
	if quadrant >= 1 && quadrant <= 4 {
		return tooth >= 1 && tooth <= 8
	}
	if quadrant >= 5 && quadrant <= 8 {
		return tooth >= 1 && tooth <= 5
	}
	return false
}
func mustInt(s string) int { var n int; _, _ = fmt.Sscanf(s, "%d", &n); return n }
func fdiNumber(v any) int {
	if n, ok := num(v); ok && n == math.Trunc(n) {
		return int(n)
	}
	if s, ok := v.(string); ok {
		return mustInt(s)
	}
	return -1
}

func (v *Validator) checkSceneNodes() {
	seenGaussianURI := map[string]bool{}
	for _, scene := range v.assets {
		uri := str(scene["uri"])
		if !strings.HasSuffix(uri, ".glb") {
			continue
		}
		isScene := uri == "scene/scene.glb"
		g, e := parseGLB(v.bytes(uri))
		if e != nil {
			continue
		}
		root := -1
		if uri == "scene/scene.glb" {
			scenes := arr(g.Doc["scenes"])
			if len(scenes) > 0 {
				roots := arr(obj(scenes[0])["nodes"])
				if len(roots) == 1 {
					root = int(number(roots[0]))
				}
			}
		}
		rootChildren := map[int]bool{}
		nodes := arr(g.Doc["nodes"])
		if root >= 0 && root < len(nodes) {
			for _, child := range arr(obj(nodes[root])["children"]) {
				rootChildren[int(number(child))] = true
			}
		}
		for i, n0 := range nodes {
			node := obj(n0)
			extras := obj(node["extras"])
			rawGSURI, hasGSURI := extras["uos_gs_uri"]
			gsURI := str(rawGSURI)
			if hasGSURI && gsURI == "" {
				v.add("17m", "error", "§9 Escena", "uos_gs_uri debe ser una URI de asset", fmt.Sprintf("%s.nodes[%d].extras.uos_gs_uri", uri, i), false)
			}
			if gsURI == "" {
				continue
			}
			if isScene {
				seenGaussianURI[gsURI] = true
			}
			var source map[string]any
			for _, a := range v.assets {
				if str(a["uri"]) == gsURI {
					source = a
					break
				}
			}
			if source == nil {
				v.add("17m", "error", "§9 Escena", "uos_gs_uri no nombra asset declarado", fmt.Sprintf("%s.nodes[%d]", uri, i), false)
				continue
			}
			if isScene {
				seenGaussianURI[str(source["uri"])] = true
			}
			if isScene && strings.HasPrefix(str(source["uri"]), "derived/") {
				v.add("17w", "warning", "§9 Escena", "Nodo scene referencia payload layer 3", fmt.Sprintf("%s.nodes[%d]", uri, i), false)
			} else if isScene && !strings.HasPrefix(str(source["uri"]), "derived/") && (root < 0 || !rootChildren[i]) {
				v.add("17", "error", "§9 Escena", "Gaussian layer fuera de derived debe ser hija directa del root", fmt.Sprintf("%s.nodes[%d]", uri, i), false)
			}
			expected, ok := v.transform(str(source["frame"]), str(obj(v.m["canonical_frame"])["id"]))
			if !ok {
				continue
			}
			actual := ident()
			if rawValue, exists := node["matrix"]; exists {
				raw := arr(rawValue)
				if len(raw) != 16 {
					v.add("17m", "error", "§9 Escena", "Node matrix debe tener 16 coeficientes", fmt.Sprintf("%s.nodes[%d].matrix", uri, i), false)
					continue
				}
				for r := 0; r < 4; r++ {
					for c := 0; c < 4; c++ {
						value, ok := num(raw[c*4+r])
						if !ok || math.IsNaN(value) || math.IsInf(value, 0) {
							v.add("17m", "error", "§9 Escena", "Node matrix contiene coeficiente no numérico o no finito", fmt.Sprintf("%s.nodes[%d].matrix", uri, i), false)
							value = 0
						}
						actual[r*4+c] = value
					}
				}
			}
			for j := range expected {
				tol := 1e-4 + 1e-5*math.Abs(expected[j])
				if math.Abs(actual[j]-expected[j]) > tol {
					v.add("17m", "error", "§9 Escena", "Matriz de nodo no coincide con registro transpuesto", fmt.Sprintf("%s.nodes[%d].matrix", uri, i), false)
					break
				}
			}
		}
	}
	for _, a := range v.assets {
		assetURI := str(a["uri"])
		if strings.HasSuffix(assetURI, ".ply") && number(obj(a["regulatory"])["layer"]) != 3 && !seenGaussianURI[assetURI] {
			v.add("17w", "warning", "§9 Escena", "PLY no nombrado por ningún nodo de scene", assetURI, false)
		}
	}
}
func (v *Validator) checkClinicalFiles() {
	for name := range v.files {
		if !strings.HasPrefix(name, "clinical/") || !strings.HasSuffix(name, ".json") || name == "clinical/record.json" {
			continue
		}
		x, e := v.jsonFile(name)
		if e != nil {
			v.add("17d", "error", "§11 Clínico", "Payload clínico ilegible", name, false)
			continue
		}
		defaultLayer := number(obj(obj(x)["regulatory"])["layer"])
		v.walkClinical(name, x, defaultLayer, false)
	}
	for name := range v.files {
		if !strings.HasPrefix(name, "derived/clinical_") || !strings.HasSuffix(name, ".json") {
			continue
		}
		x, e := v.jsonFile(name)
		if e != nil {
			v.add("17r", "error", "§17 Inferencia", "Payload clínico derived ilegible", name, false)
			continue
		}
		v.walkClinical(name, x, 3, true)
	}
}

func (v *Validator) walkClinical(name string, value any, inheritedLayer float64, derived bool) {
	var walk func(any, string, float64, bool)
	walk = func(x any, at string, currentLayer float64, inMeasurements bool) {
		switch item := x.(type) {
		case map[string]any:
			layer := currentLayer
			if reg, exists := item["regulatory"]; exists {
				if n, ok := num(obj(reg)["layer"]); ok {
					layer = n
				}
			}
			if !derived && layer == 3 && item["value"] != nil {
				v.add("17d", "error", "§11 Clínico", "Valor layer3 fuera de derived", at, false)
			}
			if !derived && str(item["derivation"]) == "inferred" && layer == 1 {
				v.add("17d", "error", "§11 Clínico", "Valor inferred layer1", at, false)
			}
			if !derived && inMeasurements && str(item["derivation"]) == "inferred" {
				v.add("17d", "error", "§11 Clínico", "Measurement inferred fuera de derived", at, false)
			}
			if !derived && item["value"] != nil && layer == 2 && len(arr(item["derived_from"])) == 0 {
				v.add("17d", "error", "§11 Clínico", "Valor layer2 sin derived_from", at, false)
			}
			if alternatives, ok := item["alternatives"].([]any); ok && len(alternatives) > 1 && !clinicalAlternativeSelected(item, alternatives) {
				v.add("21", "warning", "§17 Inferencia", "Varias observaciones alternativas sin selección", at+".alternatives", false)
			}
			if errorValue, exists := item["error"]; exists {
				v.validateMeasurementError(name, at+".error", errorValue)
			}
			for key, child := range item {
				childMeasurements := inMeasurements || key == "measurements"
				walk(child, at+"."+key, layer, childMeasurements)
			}
		case []any:
			for i, child := range item {
				walk(child, fmt.Sprintf("%s[%d]", at, i), currentLayer, inMeasurements)
			}
		}
	}
	walk(value, name, inheritedLayer, false)
}

func clinicalAlternativeSelected(value map[string]any, alternatives []any) bool {
	if selected := value["selected"]; selected != nil {
		if b, ok := selected.(bool); !ok || b {
			return true
		}
	}
	if value["value"] != nil {
		return true
	}
	selectedCount := 0
	for _, raw := range alternatives {
		if b, ok := obj(raw)["selected"].(bool); ok && b {
			selectedCount++
		}
	}
	return selectedCount == 1
}

func (v *Validator) validateMeasurementError(name, at string, value any) {
	m, ok := value.(map[string]any)
	if !ok {
		v.add("17r", "error", "§11 Clínico", "error debe ser un objeto", at, false)
		return
	}
	if len(m) != 3 {
		v.add("17r", "error", "§11 Clínico", "error debe contener exactamente kind, value y method", at, false)
	}
	if str(m["kind"]) != "precision" && str(m["kind"]) != "accuracy" {
		v.add("17r", "error", "§11 Clínico", "error.kind inválido", at+".kind", false)
	}
	if m["value"] != nil {
		if n, ok := num(m["value"]); !ok || n < 0 || math.IsNaN(n) || math.IsInf(n, 0) {
			v.add("17r", "error", "§11 Clínico", "error.value debe ser null o un número no negativo", at+".value", false)
		}
	} else if _, exists := m["value"]; !exists {
		v.add("17r", "error", "§11 Clínico", "error.value requerido", at+".value", false)
	}
	if strings.TrimSpace(str(m["method"])) == "" {
		v.add("17r", "error", "§11 Clínico", "error.method requerido", at+".method", false)
	}
	for key := range m {
		if key != "kind" && key != "value" && key != "method" {
			v.add("17r", "error", "§11 Clínico", "Clave desconocida en error", at+"."+key, false)
		}
	}
}
func (v *Validator) checkProfileWarnings() {
	for _, r := range v.regs {
		if len(arr(r["fit_for"])) == 0 {
			v.add("17n", "warning", "§12 Ajuste", "Registro sin fit_for declarado", "registrations["+str(r["id"])+"].fit_for", true)
		}
		if strings.HasPrefix(str(r["operator"]), "auto:") && r["regulatory"] == nil {
			v.add("17c", "error", "§5 Capas", "Registro auto: sin regulatory", "registrations["+str(r["id"])+"].regulatory", false)
		}
	}
	for id, a := range v.assets {
		if number(obj(a["regulatory"])["layer"]) == 3 && len(arr(obj(a["regulatory"])["clearances"])) == 0 {
			v.add("17n", "warning", "§12 Regulatory", "Asset layer3 sin clearance", "assets["+id+"].regulatory", true)
		}
	}
}

func (v *Validator) checkVolumeContract() {
	for id, a := range v.assets {
		if str(a["kind"]) != "volume" {
			continue
		}
		frameID := str(a["frame"])
		frame := v.frames[frameID]
		if str(frame["anatomical"]) != "LPS" || str(frame["dicom_frame_of_reference_uid"]) == "" {
			v.add("17q", "error", "§12 Volumen", "Volume requiere frame LPS y dicom_frame_of_reference_uid", "assets["+id+"].frame", false)
		}
		su := str(a["sidecar_uri"])
		if su == "" {
			v.add("17w", "warning", "§12 Volumen", "Volume sin sidecar", "assets["+id+"].sidecar_uri", false)
			continue
		}
		val, e := v.jsonFile(su)
		if e != nil {
			continue
		}
		d := obj(val)
		if str(d["frame"]) != frameID || str(d["dicom_frame_of_reference_uid"]) != str(frame["dicom_frame_of_reference_uid"]) {
			v.add("17q", "error", "§12 Volumen", "Frame/UID del sidecar no coincide con manifest", su, false)
		}
	}
	for _, r := range v.regs {
		for _, use := range arr(r["fit_for"]) {
			if str(use) == "guided_surgery" && r["max_error_mm"] == nil {
				v.add("17q", "error", "§12 Registro", "guided_surgery requiere max_error_mm", "registrations["+str(r["id"])+"].max_error_mm", false)
			}
		}
	}
}
