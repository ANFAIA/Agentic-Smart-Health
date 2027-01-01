package main

import (
	"archive/zip"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"path"
	"sort"
	"strings"
)

type Finding struct {
	Severity string `json:"severity"`
	Section  string `json:"section"`
	Message  string `json:"message"`
	Path     string `json:"path"`
}
type Output struct {
	Verdict       string    `json:"verdict"`
	Findings      []Finding `json:"findings"`
	Distributable bool      `json:"distributable"`
	ExternalCount int       `json:"external_count"`
}
type Validator struct {
	z              *zip.ReadCloser
	files          map[string]*zip.File
	findings       []Finding
	routine        []bool
	external       []string
	distributable  bool
	reasons        []string
	m              map[string]any
	version        string
	assets         map[string]map[string]any
	assetPath      map[string]string
	visits         map[string]bool
	signatureCount int
	frames         map[string]map[string]any
	regs           []map[string]any
	schema         map[string]any
	higherMinor    bool
	refusedMajor   bool
	translated     map[string]bool
}

func (v *Validator) add(check, sev, section, msg, p string, routine bool) {
	v.findings = append(v.findings, Finding{sev, section, msg, p})
	v.routine = append(v.routine, routine)
	if sev == "error" {
		v.distributable = false
		v.reasons = append(v.reasons, msg)
	}
}
func (v *Validator) bytes(name string) []byte {
	f := v.files[name]
	if f == nil {
		return nil
	}
	r, e := f.Open()
	if e != nil {
		return nil
	}
	b, _ := io.ReadAll(r)
	r.Close()
	return b
}
func (v *Validator) jsonFile(name string) (any, error) {
	b := v.bytes(name)
	if b == nil {
		return nil, fmt.Errorf("no existe")
	}
	x, e := parseJSON(b)
	if e != nil {
		return nil, e
	}
	if v.version == "0.3" {
		x = v.translateLegacy(name, x)
	}
	return x, nil
}
func runValidate(file string) Output {
	v := &Validator{findings: []Finding{}, routine: []bool{}, distributable: true, assets: map[string]map[string]any{}, assetPath: map[string]string{}, visits: map[string]bool{}, frames: map[string]map[string]any{}, translated: map[string]bool{}}
	z, e := zip.OpenReader(file)
	if e != nil {
		return Output{Verdict: "error", Findings: []Finding{{"error", "§3 Contenedor", "El archivo no es un ZIP legible", file}}, Distributable: false}
	}
	defer z.Close()
	v.z = z
	v.files = map[string]*zip.File{}
	for _, f := range z.File {
		if _, ok := v.files[f.Name]; ok {
			v.add("17g", "error", "§4/§15 Manifiesto", "Nombre de entrada duplicado", f.Name, false)
		} else {
			v.files[f.Name] = f
		}
	}
	if len(z.File) == 0 || z.File[0].Name != "manifest.json" {
		return Output{Verdict: "error", Findings: append(v.findings, Finding{"error", "§3 Contenedor", "La primera entrada física debe ser manifest.json", "manifest.json"}), Distributable: false}
	}
	for _, f := range z.File {
		if f.Method != zip.Store {
			v.add("2", "error", "§3 Contenedor", "Entrada ZIP comprimida; se requiere STORE", f.Name, false)
			return v.output()
		}
		if strings.HasPrefix(f.Name, "/") || strings.Contains(f.Name, "\\") || path.IsAbs(f.Name) || !ascii(f.Name) {
			v.add("17g", "error", "§3 Contenedor", "Nombre de entrada no ASCII o no relativo", f.Name, false)
		}
		for _, part := range strings.Split(f.Name, "/") {
			if part == ".." {
				v.add("17g", "error", "§3 Contenedor", "Nombre contiene segmento ..", f.Name, false)
			}
		}
		if strings.HasSuffix(f.Name, "/") && f.UncompressedSize64 != 0 {
			v.add("17g", "error", "§15 Manifiesto", "Entrada directorio contiene datos", f.Name, false)
		}
	}
	raw := v.bytes("manifest.json")
	val, er := parseManifestJSON(raw)
	if er != nil {
		v.add("4", "error", "§7 Manifiesto", "JSON inválido o clave repetida: "+er.Error(), "manifest.json", false)
		return v.output()
	}
	v.m = obj(val)
	v.version = str(v.m["uos_version"])
	if v.version == "" {
		v.add("4", "error", "§7 Manifiesto", "uos_version requerida", "manifest.json", false)
	}
	v.versionBranch()
	if v.refusedMajor {
		return v.output()
	}
	if v.version == "0.3" {
		v.m = obj(v.translateLegacy("manifest.json", v.m))
	}
	var contract map[string]any
	if e := json.Unmarshal(manifestContractSchema, &contract); e != nil {
		v.add("4", "error", "§7 Manifiesto", "Schema de contrato integrado ilegible", "manifest.json", false)
		return v.output()
	}
	contractCheck := schemaCheck{defs: obj(contract["$defs"])}
	contractErrors := []string{}
	if v.version == "0.4" || v.version == "0.3" || v.higherMinor {
		contractErrors = contractCheck.check(v.m, contract, "manifest.json")
	} else {
		v.add("3", "warning", "§16 Versionado", "Schema 0.4 no aplicado a esta versión anterior", "uos_version", false)
	}
	for _, e := range contractErrors {
		if v.higherMinor && strings.Contains(e, "propiedad desconocida") {
			v.add("4", "warning", "§16 Versionado", "Campo de versión superior ignorado: "+strings.TrimPrefix(e, "manifest.json."), "manifest.json", false)
		} else {
			v.add("4", "error", "§7 Manifiesto", e, "manifest.json", false)
		}
	}
	if v.higherMinor {
		v.add("3", "warning", "§16 Versionado", "Manifest de versión "+v.version+" leído como UOS 0.4; se omite check 3", "uos_version", false)
	} else if v.version == "0.4" || v.version == "0.3" {
		schemaBytes := []byte(nil)
		if sf, se := osOpen("schemas/uos-manifest-0.4.schema.json"); se == nil {
			schemaBytes, _ = io.ReadAll(sf)
			_ = sf.Close()
		}
		if len(schemaBytes) == 0 {
			v.add("3", "warning", "§4 Artefactos normativos", "No se pudo leer el schema UOS 0.4", "schemas/uos-manifest-0.4.schema.json", false)
		} else {
			var published map[string]any
			if json.Unmarshal(schemaBytes, &published) != nil {
				v.add("3", "warning", "§4 Artefactos normativos", "Schema UOS 0.4 publicado ilegible", "schemas/uos-manifest-0.4.schema.json", false)
			} else {
				publishedErrors := (schemaCheck{defs: obj(published["$defs"])}).check(v.m, published, "manifest.json")
				contractSet := map[string]bool{}
				for _, e := range contractErrors {
					contractSet[e] = true
				}
				for _, e := range publishedErrors {
					if !contractSet[e] {
						v.add("3", "warning", "§4 Artefactos normativos", "El schema publicado no coincide con el contrato: "+e, "schemas/uos-manifest-0.4.schema.json", false)
					}
				}
			}
		}
	}
	assets := arr(v.m["assets"])
	for _, av := range assets {
		a := obj(av)
		id := str(a["id"])
		if id == "" {
			continue
		}
		if _, ok := v.assets[id]; ok {
			v.add("4", "error", "§7 Manifiesto", "ID de asset duplicado", "assets["+id+"]", false)
		}
		v.assets[id] = a
		v.assetPath[id] = str(a["uri"])
	}
	for _, vv := range arr(v.m["visits"]) {
		id := str(obj(vv)["id"])
		if v.visits[id] {
			v.add("17v", "warning", "§7 Manifiesto", "ID de visita duplicado", "visits["+id+"]", true)
		}
		v.visits[id] = true
	}
	canonical := obj(v.m["canonical_frame"])
	cf := str(canonical["id"])
	v.frames[cf] = canonical
	for _, f := range arr(v.m["frames"]) {
		fm := obj(f)
		id := str(fm["id"])
		if _, ok := v.frames[id]; ok {
			v.add("17v", "warning", "§6 Marcos", "ID de frame duplicado", "frames["+id+"]", true)
		}
		v.frames[id] = fm
	}
	for _, r := range arr(v.m["registrations"]) {
		v.regs = append(v.regs, obj(r))
	}
	// Check 5, 6, 7, 8, 17c and references.
	for id, a := range v.assets {
		uri := str(a["uri"])
		external := boolean(a["external"])
		if !lowerHex64(str(a["sha256"])) {
			v.add("4", "error", "§7 Manifiesto", "sha256 debe ser 64 caracteres hexadecimales minúsculos", "assets["+id+"].sha256", false)
		}
		if su := str(a["sidecar_uri"]); su != "" {
			x, e := v.jsonFile(su)
			if e != nil {
				v.add("8", "error", "§15 Sidecars", "sidecar_uri no existe o no es JSON", su, false)
			} else if _, ok := x.(map[string]any); !ok {
				v.add("8", "error", "§15 Sidecars", "Sidecar debe ser objeto JSON", su, false)
			}
		}
		if external {
			v.external = append(v.external, id)
			hash := str(a["sha256"])
			if !strings.HasPrefix(uri, "sha256:") || len(uri) != 71 || !lowerHex64(hash) || strings.TrimPrefix(uri, "sha256:") != hash {
				v.add("4", "error", "§8 Identidad", "Asset externo debe usar content address igual a sha256", "assets["+id+"].uri", false)
			}
		} else {
			if strings.HasPrefix(uri, "sha256:") {
				v.add("4", "error", "§8 Identidad", "Asset interno debe tener URI de ruta", "assets["+id+"].uri", false)
			} else if !safeAssetPath(uri) {
				v.add("4", "error", "§7 Manifiesto", "URI de asset no es una ruta relativa válida", "assets["+id+"].uri", false)
			} else if strings.HasSuffix(uri, "/") {
				v.validateDirectory(id, a, uri)
			} else {
				b := v.bytes(uri)
				if b == nil {
					v.add("5", "error", "§8 Identidad", "Asset embebido ausente", uri, false)
				} else {
					h := sha256.Sum256(b)
					if hex.EncodeToString(h[:]) != str(a["sha256"]) {
						v.add("5", "error", "§8 Identidad", "SHA-256 no coincide", uri, false)
					}
					if float64(len(b)) != number(a["bytes"]) {
						v.add("5", "error", "§8 Identidad", "Tamaño no coincide", uri, false)
					}
				}
			}
		}
		if number(obj(a["regulatory"])["layer"]) == 2 && len(arr(a["derived_from"])) == 0 {
			if !hasExtension(v.m, "uos_fidelity_provenance") {
				v.add("17c", "error", "§5 Capas", "Asset capa 2 sin derived_from", "assets["+id+"]", false)
			}
		}
		if vid := str(a["visit"]); vid != "" && !v.visits[vid] {
			v.add("17v", "warning", "§7 Visitas", "Asset nombra visita no declarada", "assets["+id+"].visit", true)
		}
	}
	sort.Strings(v.external)
	externalList := strings.Join(v.external, ", ")
	if externalList == "" {
		externalList = "ninguno"
	}
	v.add("6", "warning", "§8 Identidad", fmt.Sprintf("%d assets externos: %s", len(v.external), externalList), "", true)
	v.checkExhaustive()
	v.checkFrames()
	v.checkRegistrationAndManifest()
	v.checkPhi()
	v.checkPayloads()
	v.checkMore()
	v.checkViews()
	v.checkChain()
	v.checkDistribution()
	return v.output()
}
func mustOpen(p string) io.ReadCloser {
	f, e := osOpen(p)
	if e != nil {
		return nil
	}
	return f
}
func ascii(s string) bool {
	for _, c := range s {
		if c > 127 {
			return false
		}
	}
	return true
}
func lowerHex64(s string) bool {
	if len(s) != 64 {
		return false
	}
	for _, c := range s {
		if !(c >= '0' && c <= '9') && !(c >= 'a' && c <= 'f') {
			return false
		}
	}
	return true
}
func safeAssetPath(s string) bool {
	if s == "" || !ascii(s) || strings.HasPrefix(s, "/") || strings.Contains(s, "\\") || path.IsAbs(s) {
		return false
	}
	trimmed := strings.TrimSuffix(s, "/")
	if trimmed == "" || path.Clean(trimmed) != trimmed {
		return false
	}
	for _, part := range strings.Split(trimmed, "/") {
		if part == "" || part == "." || part == ".." {
			return false
		}
	}
	return true
}
func hasExtension(m map[string]any, n string) bool { _, ok := obj(m["extensions"])[n]; return ok }
func (v *Validator) output() Output {
	verdict := "valid"
	for i, f := range v.findings {
		if f.Severity == "error" {
			verdict = "error"
			break
		}
		if f.Severity == "warning" && !v.routine[i] {
			verdict = "warning"
		}
	}
	type findingWithRoutine struct {
		finding Finding
		routine bool
	}
	items := make([]findingWithRoutine, len(v.findings))
	for i, finding := range v.findings {
		items[i] = findingWithRoutine{finding: finding, routine: v.routine[i]}
	}
	sort.SliceStable(items, func(i, j int) bool {
		if items[i].finding.Severity != items[j].finding.Severity {
			return items[i].finding.Severity == "error"
		}
		if items[i].finding.Section != items[j].finding.Section {
			return items[i].finding.Section < items[j].finding.Section
		}
		if items[i].finding.Path != items[j].finding.Path {
			return items[i].finding.Path < items[j].finding.Path
		}
		return items[i].finding.Message < items[j].finding.Message
	})
	findings := make([]Finding, len(items))
	for i, item := range items {
		findings[i] = item.finding
	}
	return Output{Verdict: verdict, Findings: findings, Distributable: v.distributable, ExternalCount: len(v.external)}
}
func (v *Validator) versionBranch() {
	p := strings.Split(v.version, ".")
	if len(p) != 2 {
		return
	}
	maj := 0
	min := 0
	fmt.Sscanf(p[0], "%d", &maj)
	fmt.Sscanf(p[1], "%d", &min)
	if maj > 0 {
		v.add("4", "error", "§16 Versionado", "Versión major posterior no compatible", "uos_version", false)
		v.refusedMajor = true
	} else if min > 4 {
		v.higherMinor = true
	}
}

func (v *Validator) translateLegacy(source string, value any) any {
	aliases := map[string]string{
		"histora_clinical":               "uos_clinical",
		"histora_clinical_inference":     "uos_clinical_inference",
		"histora_gs_measured":            "uos_gs_measured",
		"histora_reversible":             "uos_reversible",
		"histora-clinical/2.0":           "uos-clinical/2.0",
		"histora-clinical-inference/1.0": "uos-clinical-inference/1.0",
		"histora-reversible/1.0":         "uos-reversible/1.0",
		"histora-twin/1.0":               "uos-twin/1.0",
		"histora-twin-fitted/1.0":        "uos-twin-fitted/1.0",
		"histora-gs-appearance/1.0":      "uos-gs-appearance/1.0",
	}
	var walk func(string, string, any) any
	walk = func(path, key string, x any) any {
		if old, ok := x.(string); ok {
			translateValue := key == "schema_id" || key == "schema" || key == "profile" || key == "extensions_used" || key == "extensions_required"
			if key == "extensions_used" || key == "extensions_required" {
				translateValue = true
			}
			if next, exists := aliases[old]; exists && translateValue {
				dedupeKey := path + "\x00" + old
				if !v.translated[dedupeKey] {
					v.translated[dedupeKey] = true
					v.add("4", "warning", "§16 Versionado", "Alias 0.3 leído: "+old+" → "+next, path, false)
				}
				return next
			}
			return old
		}
		if arrValue, ok := x.([]any); ok {
			out := make([]any, len(arrValue))
			for i, item := range arrValue {
				out[i] = walk(fmt.Sprintf("%s[%d]", path, i), key, item)
			}
			return out
		}
		if mapValue, ok := x.(map[string]any); ok {
			out := make(map[string]any, len(mapValue))
			for childKey, item := range mapValue {
				newKey := childKey
				childPath := path + "." + childKey
				if key == "extensions" {
					if alias, exists := aliases[childKey]; exists {
						newKey = alias
						childPath = path + "." + alias
						dedupeKey := path + "\x00" + childKey
						if !v.translated[dedupeKey] {
							v.translated[dedupeKey] = true
							v.add("4", "warning", "§16 Versionado", "Alias 0.3 leído: "+childKey+" → "+alias, path+"."+childKey, false)
						}
					}
				}
				out[newKey] = walk(childPath, childKey, item)
			}
			return out
		}
		return x
	}
	return walk(source, "", value)
}
func (v *Validator) validateDirectory(id string, a map[string]any, prefix string) {
	parts := arr(a["parts"])
	if len(parts) == 0 {
		v.add("7", "error", "§8 Directorios", "Directory asset sin parts", "assets["+id+"].parts", false)
		return
	}
	listed := map[string]bool{}
	var total int64
	for _, x := range parts {
		p := obj(x)
		name := str(p["name"])
		full := prefix + name
		listed[full] = true
		b := v.bytes(full)
		if b == nil {
			v.add("7", "error", "§8 Directorios", "Part ausente", full, false)
			continue
		}
		h := sha256.Sum256(b)
		if hex.EncodeToString(h[:]) != str(p["sha256"]) || float64(len(b)) != number(p["bytes"]) {
			v.add("7", "error", "§8 Directorios", "Hash o bytes de part no coincide", full, false)
		}
		total += int64(len(b))
	}
	for n := range v.files {
		if strings.HasPrefix(n, prefix) && !strings.HasSuffix(n, "/") && !listed[n] {
			v.add("7", "error", "§8 Directorios", "Archivo no declarado bajo directorio", n, false)
		}
	}
	if float64(total) != number(a["bytes"]) {
		v.add("7", "error", "§8 Directorios", "Suma de bytes del directorio no coincide", "assets["+id+"]", false)
	}
	h := sha256.New()
	allUID := true
	for _, x := range parts {
		p := obj(x)
		if str(p["sop_instance_uid"]) == "" || str(p["pixel_data_sha256"]) == "" {
			allUID = false
		}
	}
	sorted := append([]any{}, parts...)
	sort.Slice(sorted, func(i, j int) bool {
		a, b := obj(sorted[i]), obj(sorted[j])
		if allUID {
			return str(a["sop_instance_uid"]) < str(b["sop_instance_uid"])
		}
		return str(a["name"]) < str(b["name"])
	})
	for _, x := range sorted {
		p := obj(x)
		if allUID {
			fmt.Fprintf(h, "%s\x00%s\n", str(p["sop_instance_uid"]), str(p["pixel_data_sha256"]))
		} else {
			fmt.Fprintf(h, "%s\x00%s\n", str(p["name"]), str(p["sha256"]))
		}
	}
	if hex.EncodeToString(h.Sum(nil)) != str(a["sha256"]) {
		v.add("7", "error", "§8 Directorios", "Digest parts no coincide", "assets["+id+"].sha256", false)
	}
}
func (v *Validator) checkExhaustive() {
	decl := map[string]bool{"manifest.json": true}
	if v.files["views.json"] != nil {
		decl["views.json"] = true
	}
	if v.files["provenance/chain.json"] != nil && str(obj(v.m["provenance"])["chain"]) == "provenance/chain.json" {
		decl["provenance/chain.json"] = true
	}
	for _, a := range v.assets {
		uri := str(a["uri"])
		if !boolean(a["external"]) {
			decl[uri] = true
			for _, p := range arr(a["parts"]) {
				decl[path.Clean(strings.TrimSuffix(uri, "/")+"/"+str(obj(p)["name"]))] = true
			}
		}
		if su := str(a["sidecar_uri"]); su != "" {
			decl[su] = true
		}
	}
	for n := range v.files {
		if strings.HasPrefix(n, "provenance/signatures/") {
			decl[n] = true
		}
		if !decl[n] && !strings.HasSuffix(n, "/") {
			v.add("17g", "error", "§15 Integridad", "Entrada ZIP sin declarar", n, false)
		}
	}
}
