package main

import (
	"encoding/json"
	"fmt"
	"math"
	"net/url"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"time"
	"unicode"
)

var (
	recordUUIDRE    = regexp.MustCompile(`(?i)^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)
	unitRE          = regexp.MustCompile(`number,\s*([^,;]+)`)
	rangeRE         = regexp.MustCompile(`(-?[0-9]+(?:\.[0-9]+)?)\s+to\s+(-?[0-9]+(?:\.[0-9]+)?)`)
	numericRangeRE  = regexp.MustCompile(`^-?[0-9]+(?:\.[0-9]+)?(?:\s+to\s+-?[0-9]+(?:\.[0-9]+)?)?$`)
	versionRE       = regexp.MustCompile(`^[0-9][A-Za-z0-9._-]{0,19}$`)
	loincRE         = regexp.MustCompile(`^[0-9]{1,7}-[0-9]$`)
	icd10CMRE       = regexp.MustCompile(`^[A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?$`)
	icd10PCSCharsRE = regexp.MustCompile(`^[0-9A-HJ-NP-Z]{7}$`)
	atcRE           = regexp.MustCompile(`^[A-Z](?:[0-9]{2}(?:[A-Z](?:[A-Z](?:[0-9]{2})?)?)?)?$`)
	omdRE           = regexp.MustCompile(`^[0-9]{2}\.(?:[0-9]{2}|[A-Z][0-9])\.[0-9]{2}\.[0-9]{2}$`)
)

func (v *Validator) checkRecordFull() {
	const file = "clinical/record.json"
	hasFile := v.files[file] != nil
	declared := hasExtension(v.m, "uos_record")
	if hasFile != declared {
		v.add("17p", "error", "§11 Record", "El archivo y la extensión uos_record deben aparecer juntos", file, false)
	}
	if !hasFile {
		return
	}
	x, e := v.jsonFile(file)
	if e != nil {
		v.add("17p", "error", "§11 Record", "Record JSON inválido", file, false)
		return
	}
	m, ok := x.(map[string]any)
	if !ok {
		v.add("17p", "error", "§11 Record", "Record debe ser un objeto", file, false)
		return
	}
	allowed := map[string]bool{"schema": true, "purpose": true, "conventions": true, "vocabulary": true, "notices": true, "entries": true}
	for key := range m {
		if !allowed[key] {
			v.add("17p", "error", "§11 Record", "Clave desconocida en record", file+"."+key, false)
		}
	}
	if str(m["schema"]) != "uos-record/1.0" {
		v.add("17p", "error", "§11 Record", "schema de record inválido", file+".schema", false)
	}
	expectedConventions := map[string]string{
		"gingival_margin": "millimetres from the cement-enamel junction to the gum margin: positive when the gum has receded and the root shows, negative when the gum covers the junction",
		"overjet":         "positive when the upper teeth are ahead of the lower ones, negative when behind",
		"overbite":        "positive when the upper teeth cover the lower ones, negative for an open bite",
		"tooth":           "ISO 3950 (FDI)",
	}
	conventions := obj(m["conventions"])
	if len(conventions) != len(expectedConventions) {
		v.add("17p", "error", "§11 Record", "conventions no tiene exactamente las cuatro claves", file+".conventions", false)
	}
	for key, value := range expectedConventions {
		if str(conventions[key]) != value {
			v.add("17p", "error", "§11 Record", "Texto de convención no coincide", file+".conventions."+key, false)
		}
	}
	if m["purpose"] != nil && v.m["purpose_of_use"] != nil && str(m["purpose"]) != str(v.m["purpose_of_use"]) {
		v.add("17p", "error", "§11 Record", "purpose de record contradice manifest", file+".purpose", false)
	}
	purpose := str(m["purpose"])
	if purpose == "" {
		purpose = str(v.m["purpose_of_use"])
	}
	fields := loadRecordFields()
	entries, entriesOK := m["entries"].([]any)
	if _, exists := m["entries"]; exists && !entriesOK {
		v.add("17p", "error", "§11 Record", "entries debe ser un array", file+".entries", false)
	}
	if len(entries) > 0 && len(fields) == 0 {
		v.add("17p", "error", "§11 Record", "No se pudo leer el catálogo de campos publicado", "norma/norma.tex", false)
	}
	ids := map[string]bool{}
	answers := map[string]bool{}
	type priorEntry struct {
		field, target, status string
		item                  int
	}
	prior := []priorEntry{}
	urgency := ""
	for i, raw := range entries {
		entry, isObject := raw.(map[string]any)
		path := fmt.Sprintf("%s.entries[%d]", file, i)
		if !isObject {
			v.add("17p", "error", "§11 Record", "Entry debe ser un objeto", path, false)
			continue
		}
		field := str(entry["field"])
		spec, knownField := fields[field]
		if !knownField || field == "" {
			v.add("17p", "error", "§11 Record", "field no aparece en el catálogo", path+".field", false)
		}
		allowedEntry := map[string]bool{"id": true, "field": true, "target": true, "status": true, "value": true, "unit": true, "scale": true, "observed": true, "author": true, "source_ref": true, "reviewed": true, "personal": true}
		for key := range entry {
			if !allowedEntry[key] {
				v.add("17p", "error", "§11 Record", "Clave desconocida en entry", path+"."+key, false)
			}
		}
		id := str(entry["id"])
		if !recordUUIDRE.MatchString(id) {
			v.add("17p", "error", "§11 Record", "id debe ser UUID", path+".id", false)
		}
		if ids[id] {
			v.add("17p", "error", "§11 Record", "ID de entry repetido", path+".id", false)
		}
		ids[id] = true
		status := str(entry["status"])
		if status != "known" && status != "absent" && status != "unknown" && status != "not_asked" {
			v.add("17p", "error", "§11 Record", "status inválido", path+".status", false)
		}
		value, valuePresent := entry["value"]
		if (status == "known") != valuePresent {
			v.add("17p", "error", "§11 Record", "value debe existir solo con status known", path+".value", false)
		}
		if status == "absent" && knownField && !strings.Contains(spec.ValueRule, "absent") {
			v.add("17p", "error", "§11 Record", "status absent no está permitido por el catálogo", path+".status", false)
		}
		if rawTarget, exists := entry["target"]; exists && rawTarget == nil {
			v.add("17p", "error", "§11 Record", "target debe ser un objeto RecordTarget", path+".target", false)
		}
		target, targetKey, targetOK := v.validateRecordTarget(entry["target"], knownField, status != "known", spec, path+".target")
		if !targetOK {
			v.add("17p", "error", "§11 Record", "target no corresponde al campo del catálogo", path+".target", false)
		}
		item := 1
		if n, ok := num(target["item"]); ok {
			item = int(n)
		}
		if knownField {
			if strings.Trim(strings.TrimSpace(spec.ValueRule), "-—") == "" {
				v.add("17p", "error", "§11 Record", "field se mantiene en el manifest y no puede aparecer como entry", path+".field", false)
			}
			if entry["unit"] != nil {
				if unit, needs := recordUnit(spec.ValueRule); !needs || str(entry["unit"]) != unit {
					v.add("17p", "error", "§11 Record", "unit no coincide con el catálogo", path+".unit", false)
				}
			} else if unit, needs := recordUnit(spec.ValueRule); needs && status == "known" && unit != "" {
				v.add("17p", "error", "§11 Record", "unit requerido: "+unit, path+".unit", false)
			}
			customScale := false
			grade := strings.Contains(spec.ValueRule, "grade on")
			if entry["scale"] != nil {
				if !grade || strings.TrimSpace(str(entry["scale"])) == "" {
					v.add("17p", "error", "§11 Record", "scale no corresponde al campo", path+".scale", false)
				}
			} else if grade && status == "known" {
				v.add("17p", "error", "§11 Record", "grade requiere scale", path+".scale", false)
			}
			if status == "known" {
				customScale = v.validateRecordValue(field, spec, value, str(entry["scale"]), path+".value")
			}
			needsReviewed := status == "known" && (strings.Contains(spec.ValueRule, "text") || customScale)
			if reviewed, exists := entry["reviewed"]; exists {
				if _, ok := reviewed.(bool); !ok {
					v.add("17p", "error", "§11 Record", "reviewed debe ser booleano", path+".reviewed", false)
				} else if needsReviewed && reviewed == false && str(v.m["phi_state"]) != "identified" {
					v.add("17p", "warning", "§11 Record", "Texto libre o escala propia no revisada", path+".reviewed", false)
				}
			} else if needsReviewed && str(v.m["phi_state"]) != "identified" {
				v.add("17p", "error", "§11 Record", "Texto libre o escala propia requiere reviewed", path+".reviewed", false)
			}
			if status == "known" && (field == "implant_udi" || field == "implant_serial") && str(v.m["phi_state"]) != "identified" {
				v.add("17p", "error", "§11 Record", "Dato identificativo requiere phi_state identified", path+".field", false)
			}
			if field == "priority" && status == "known" {
				urgency = stringValue(value)
			}
			if spec.Repeats && status == "absent" && strings.Contains(spec.ValueRule, "text") {
				for _, old := range prior {
					if old.field == field && old.target == targetKey && old.status == "known" {
						v.add("17p", "error", "§11 Record", "absent contradice un value de campo repetible", path, false)
						break
					}
				}
			}
		}
		if boolean(entry["personal"]) {
			v.add("17p", "error", "§11 Record", "Entry personal no puede viajar", path+".personal", false)
		}
		if _, exists := entry["personal"]; exists {
			if _, ok := entry["personal"].(bool); !ok {
				v.add("17p", "error", "§11 Record", "personal debe ser booleano", path+".personal", false)
			}
		}
		if author, exists := entry["author"]; exists {
			a := str(author)
			if _, stringOK := author.(string); !stringOK || (a != "dentist" && a != "hygienist" && a != "technician" && a != "software" && a != "model") {
				v.add("17p", "error", "§11 Record", "author inválido", path+".author", false)
			}
			if a == "model" {
				v.add("17p", "error", "§11 Record", "author model prohibido en dental record", path+".author", false)
			}
		}
		if observed, exists := entry["observed"]; exists {
			if _, ok := observed.(string); !ok {
				v.add("17p", "error", "§11 Record", "observed debe ser date YYYY-MM-DD", path+".observed", false)
			} else if _, err := time.Parse("2006-01-02", str(observed)); err != nil {
				v.add("17p", "error", "§11 Record", "observed debe ser date YYYY-MM-DD", path+".observed", false)
			}
		}
		if source := entry["source_ref"]; source != nil {
			if uri, ok := source.(string); !ok || !v.hasAssetURI(uri) {
				v.add("17p", "warning", "§11 Record", "source_ref no resuelve a uri de asset declarado", path+".source_ref", false)
			}
		}
		answerKey := field + "|" + targetKey + "|" + strconv.Itoa(item)
		if answers[answerKey] {
			v.add("17p", "error", "§11 Record", "Dos entries responden al mismo campo/target/item", path, false)
		}
		answers[answerKey] = true
		prior = append(prior, priorEntry{field: field, target: targetKey, status: status, item: item})
	}
	v.validateRecordVocabulary(m["vocabulary"], fields, file+".vocabulary")
	v.validateRecordNotices(m["notices"], fields, purpose, urgency, file+".notices")
}

func (v *Validator) validateRecordTarget(value any, hasField, partial bool, spec recordFieldSpec, at string) (map[string]any, string, bool) {
	target := map[string]any{}
	if value != nil {
		m, ok := value.(map[string]any)
		if !ok {
			return target, "{}", false
		}
		target = m
	}
	allowed := map[string]bool{"arch": true, "sextant": true, "tooth": true, "supernumerary": true, "surface": true, "site": true, "root": true, "entrance": true, "order": true, "lesion": true, "image": true, "item": true}
	valid := true
	for key, item := range target {
		if !allowed[key] {
			valid = false
			v.add("17p", "error", "§11 Record", "Clave desconocida en target", at+"."+key, false)
			continue
		}
		switch key {
		case "arch":
			valid = valid && oneOf(str(item), "upper", "lower")
		case "sextant":
			valid = valid && oneOf(str(item), "upper_right", "upper_front", "upper_left", "lower_left", "lower_front", "lower_right")
		case "tooth":
			valid = valid && isFDIString(item)
		case "supernumerary":
			_, ok := item.(bool)
			valid = valid && ok
		case "surface":
			valid = valid && oneOf(str(item), "M", "D", "O", "I", "B", "L", "cervical", "root")
		case "site":
			valid = valid && oneOf(str(item), "MB", "B", "DB", "ML", "L", "DL")
		case "root":
			valid = valid && oneOf(str(item), "single", "mesial", "distal", "mesiobuccal", "distobuccal", "palatal")
		case "entrance":
			valid = valid && oneOf(str(item), "B", "L", "M", "D")
		case "order", "lesion":
			n, ok := num(item)
			valid = valid && ok && n == math.Trunc(n)
		case "item":
			n, ok := num(item)
			valid = valid && ok && n >= 1 && n == math.Trunc(n)
		case "image":
			s, ok := item.(string)
			valid = valid && ok && (numericString(s) || v.hasAssetURI(s))
		}
	}
	if target["supernumerary"] != nil && target["tooth"] == nil {
		valid = false
	}
	if target["item"] != nil && (!hasField || !spec.Repeats) {
		valid = false
	}
	if hasField && len(spec.TargetOptions) > 0 {
		keys := []string{}
		for key := range target {
			if key != "item" && key != "supernumerary" {
				keys = append(keys, key)
			}
		}
		sort.Strings(keys)
		match := false
		for _, option := range spec.TargetOptions {
			candidate := append([]string(nil), option...)
			sort.Strings(candidate)
			if stringSliceEqual(keys, candidate) || (partial && stringSliceSubset(keys, candidate)) {
				match = true
			}
		}
		valid = valid && match
	}
	normalized := map[string]any{}
	for key, item := range target {
		if key != "item" && !(key == "supernumerary" && item == false) {
			normalized[key] = item
		}
	}
	b, _ := json.Marshal(normalized)
	return target, string(b), valid
}

func (v *Validator) validateRecordValue(field string, spec recordFieldSpec, value any, scale, at string) bool {
	rule := spec.ValueRule
	stringValue := stringValue(value)
	if strings.Contains(rule, "grade on") {
		if _, ok := value.(string); !ok {
			if _, numeric := num(value); !numeric {
				v.add("17p", "error", "§11 Record", "Grade debe ser string o número", at, false)
				return false
			}
		}
		if scale == "" {
			return false
		}
		if fixed := fixedGradeValues(field, spec, scale); fixed != nil {
			if !contains(fixed, stringValue) {
				v.add("17p", "error", "§11 Record", "Grade fuera de la escala "+scale, at, false)
			}
			return false
		}
		if !validCustomScale(scale) {
			v.add("17p", "error", "§11 Record", "Scale propia inválida", at+".scale", false)
		}
		if !hasVisibleText(stringValue) {
			v.add("17p", "error", "§11 Record", "Grade vacío", at, false)
		}
		return true
	}
	if strings.Contains(rule, "typed code") {
		code, ok := value.(string)
		if !ok || !validTypedCode(code) {
			v.add("17p", "error", "§11 Record", "Typed code no coincide con un sistema del anexo", at, false)
		}
		return false
	}
	if strings.Contains(rule, "list of teeth") {
		items, ok := value.([]any)
		if !ok || len(items) == 0 {
			v.add("17p", "error", "§11 Record", "Lista de dientes vacía o con tipo incorrecto", at, false)
			return false
		}
		seen := map[string]bool{}
		for _, item := range items {
			tooth, ok := item.(string)
			if !ok || !isFDIString(tooth) || seen[tooth] {
				v.add("17p", "error", "§11 Record", "Lista contiene diente inválido o repetido", at, false)
				break
			}
			seen[tooth] = true
		}
		return false
	}
	if strings.Contains(rule, "file of the case") {
		file, ok := value.(string)
		if !ok || !v.hasAssetURI(file) {
			v.add("17p", "error", "§11 Record", "File value no es uri de asset declarado", at, false)
		}
		return false
	}
	if strings.Contains(rule, "full date") || strings.Contains(rule, "date, year or month") {
		s, ok := value.(string)
		if !ok || !validRecordDate(s, strings.Contains(rule, "full date")) {
			v.add("17p", "error", "§11 Record", "Date value inválido", at, false)
		}
		return false
	}
	if strings.Contains(rule, "whole number") || strings.Contains(rule, "number") {
		n, ok := num(value)
		whole := strings.Contains(rule, "whole number")
		if !ok || (whole && n != math.Trunc(n)) {
			v.add("17p", "error", "§11 Record", "Valor numérico con tipo incorrecto", at, false)
			return false
		}
		if match := rangeRE.FindStringSubmatch(rule); len(match) == 3 {
			low, _ := strconv.ParseFloat(match[1], 64)
			high, _ := strconv.ParseFloat(match[2], 64)
			if n < low || n > high {
				v.add("17p", "error", "§11 Record", "Valor fuera del rango del catálogo", at, false)
			}
		}
		return false
	}
	if strings.Contains(rule, "true") && !strings.Contains(rule, "text") {
		if b, ok := value.(bool); !ok || !b {
			v.add("17p", "error", "§11 Record", "Valor debe ser true", at, false)
		}
		return false
	}
	if strings.Contains(rule, "one of") || strings.Contains(rule, "any of") {
		choices := make([]string, 0, len(spec.Choices))
		for _, choice := range spec.Choices {
			if choice != "absent" {
				choices = append(choices, choice)
			}
		}
		valid := len(choices) > 0
		if values, ok := value.([]any); ok && strings.Contains(rule, "any of") {
			if len(values) == 0 {
				valid = false
			}
			seen := map[string]bool{}
			for _, raw := range values {
				s, stringOK := raw.(string)
				if !stringOK || seen[s] || !contains(choices, s) {
					valid = false
				}
				seen[s] = true
			}
		} else if s, ok := value.(string); !ok || !contains(choices, s) {
			valid = false
		}
		if !valid {
			v.add("17p", "error", "§11 Record", "Valor fuera de las opciones del catálogo", at, false)
		}
		return false
	}
	if strings.Contains(rule, "text") {
		s, ok := value.(string)
		if !ok || !hasVisibleText(s) || len([]rune(s)) > 2000 {
			v.add("17p", "error", "§11 Record", "Texto vacío, invisible o de más de 2000 caracteres", at, false)
		}
		return false
	}
	return false
}

func fixedGradeValues(field string, spec recordFieldSpec, scale string) []string {
	listed := false
	for _, known := range []string{"NRS 0-10", "ICDAS", "Miller", "Glickman", "BPE", "PSR", "AAP/EFP 2017", "VITA classical", "VITA 3D-Master", "IPS Natural Die Material"} {
		if scale == known && strings.Contains(spec.ValueRule, known) {
			listed = true
		}
	}
	if !listed {
		return nil
	}
	switch scale {
	case "NRS 0-10":
		return []string{"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "10"}
	case "ICDAS":
		return []string{"0", "1", "2", "3", "4", "5", "6"}
	case "Miller":
		return []string{"1", "2", "3"}
	case "Glickman":
		return []string{"I", "II", "III", "IV"}
	case "BPE", "PSR":
		return []string{"0", "1", "2", "3", "4", "0*", "1*", "2*", "3*", "4*", "X"}
	case "AAP/EFP 2017":
		if field == "periodontitis_grade" {
			return []string{"A", "B", "C"}
		}
		return []string{"I", "II", "III", "IV"}
	case "VITA classical":
		return []string{"A1", "A2", "A3", "A3.5", "A4", "B1", "B2", "B3", "B4", "C1", "C2", "C3", "C4", "D2", "D3", "D4"}
	case "VITA 3D-Master":
		return []string{"0M1", "0M2", "0M3", "1M1", "1M2", "2L1.5", "2L2.5", "2M1", "2M2", "2M3", "2R1.5", "2R2.5", "3L1.5", "3L2.5", "3M1", "3M2", "3M3", "3R1.5", "3R2.5", "4L1.5", "4L2.5", "4M1", "4M2", "4M3", "4R1.5", "4R2.5", "5M1", "5M2", "5M3"}
	case "IPS Natural Die Material":
		return []string{"ND1", "ND2", "ND3", "ND4", "ND5", "ND6", "ND7", "ND8", "ND9"}
	}
	return nil
}

func (v *Validator) validateRecordVocabulary(value any, fields map[string]recordFieldSpec, at string) {
	if value == nil {
		return
	}
	m, ok := value.(map[string]any)
	if !ok {
		v.add("17p", "error", "§11 Record", "vocabulary debe ser un objeto", at, false)
		return
	}
	for key := range m {
		if key != "mapping" && key != "systems" && key != "codes" && key != "attribution" {
			v.add("17p", "error", "§11 Record", "Clave desconocida en vocabulary", at+"."+key, false)
		}
	}
	if mapping, exists := m["mapping"]; !exists {
		v.add("17p", "error", "§11 Record", "vocabulary.mapping requerido", at+".mapping", false)
	} else if s, ok := mapping.(string); !ok || !hasVisibleText(s) {
		v.add("17p", "error", "§11 Record", "vocabulary.mapping requerido", at+".mapping", false)
	}
	systemsValue, systemsExists := m["systems"]
	systems, systemsOK := systemsValue.(map[string]any)
	if !systemsExists || !systemsOK {
		v.add("17p", "error", "§11 Record", "vocabulary.systems debe ser un mapa", at+".systems", false)
		systems = map[string]any{}
	}
	for key, uri := range systems {
		if key == "" || !hasVisibleText(str(uri)) {
			v.add("17p", "error", "§11 Record", "systems debe mapear nombres a URI de sistema", at+".systems", false)
		}
		if _, ok := uri.(string); !ok {
			v.add("17p", "error", "§11 Record", "systems debe mapear nombres a string", at+".systems."+key, false)
		}
	}
	codesValue, codesExists := m["codes"]
	codes, codesOK := codesValue.([]any)
	if !codesExists || !codesOK {
		v.add("17p", "error", "§11 Record", "vocabulary.codes debe ser un array", at+".codes", false)
	}
	for i, raw := range codes {
		code, ok := raw.(map[string]any)
		p := fmt.Sprintf("%s.codes[%d]", at, i)
		if !ok {
			v.add("17p", "error", "§11 Record", "VocabularyCode debe ser objeto", p, false)
			continue
		}
		for key := range code {
			if key != "when" && key != "scale" && key != "system" && key != "code" && key != "display" {
				v.add("17p", "error", "§11 Record", "Clave desconocida en VocabularyCode", p+"."+key, false)
			}
		}
		when, isMap := code["when"].(map[string]any)
		if !isMap || len(when) == 0 {
			v.add("17p", "error", "§11 Record", "VocabularyCode.when debe ser un map no vacío", p+".when", false)
		}
		for key, part := range when {
			_, isField := fields[key]
			targetPart := oneOf(key, "arch", "sextant", "tooth", "supernumerary", "surface", "site", "root", "entrance", "order", "lesion", "image", "item")
			if !isField && !targetPart {
				v.add("17p", "error", "§11 Record", "VocabularyCode.when nombra field desconocido", p+".when."+key, false)
			}
			if part != nil {
				if _, b := part.(bool); !b {
					if _, s := part.(string); !s {
						v.add("17p", "error", "§11 Record", "VocabularyCode.when value debe ser boolean, string o null", p+".when."+key, false)
					}
				}
			}
		}
		system := str(code["system"])
		if _, ok := systems[system]; !ok {
			v.add("17p", "error", "§11 Record", "VocabularyCode.system no está en systems", p+".system", false)
		}
		codeValue := str(code["code"])
		if system == "hl7" {
			if !hasVisibleText(codeValue) {
				v.add("17p", "error", "§11 Record", "VocabularyCode.code requerido", p+".code", false)
			}
		} else if !validCodeForSystem(system, codeValue) {
			v.add("17p", "error", "§11 Record", "VocabularyCode.code inválido para system", p+".code", false)
		}
		if !hasVisibleText(str(code["display"])) {
			v.add("17p", "error", "§11 Record", "VocabularyCode.display requerido", p+".display", false)
		}
	}
	attributionValue, attributionExists := m["attribution"]
	attribution, attributionOK := attributionValue.([]any)
	if !attributionExists || !attributionOK {
		v.add("17p", "error", "§11 Record", "vocabulary.attribution debe ser string[]", at+".attribution", false)
	}
	for i, raw := range attribution {
		if _, ok := raw.(string); !ok {
			v.add("17p", "error", "§11 Record", "attribution debe ser string[]", fmt.Sprintf("%s.attribution[%d]", at, i), false)
		}
	}
}

func (v *Validator) validateRecordNotices(value any, fields map[string]recordFieldSpec, purpose, priority, at string) {
	if value == nil {
		return
	}
	notices, ok := value.([]any)
	if !ok {
		v.add("17p", "error", "§11 Record", "notices debe ser un array", at, false)
		return
	}
	for i, raw := range notices {
		n, ok := raw.(map[string]any)
		p := fmt.Sprintf("%s[%d]", at, i)
		if !ok {
			v.add("17p", "error", "§11 Record", "Notice debe ser objeto", p, false)
			continue
		}
		for key := range n {
			if key != "action" && key != "fields" && key != "state" && key != "targets" && key != "values" && key != "note" && key != "source" {
				v.add("17p", "error", "§11 Record", "Clave desconocida en notice", p+"."+key, false)
			}
		}
		action := str(n["action"])
		if action != "block" && action != "warn" {
			v.add("17p", "error", "§11 Record", "Notice.action inválido", p+".action", false)
		}
		state := str(n["state"])
		if !oneOf(state, "blank", "unknown", "not_asked", "outdated", "unusual", "unchecked") {
			v.add("17p", "error", "§11 Record", "Notice.state inválido", p+".state", false)
		}
		fieldsList := stringArray(n["fields"])
		if _, exists := n["fields"]; !exists {
			v.add("17p", "error", "§11 Record", "Notice.fields requerido", p+".fields", false)
		}
		for _, field := range fieldsList {
			if _, ok := fields[field]; !ok && field != "observed" && field != "author" && field != "reviewed" {
				v.add("17p", "error", "§11 Record", "Notice.fields contiene field desconocido", p+".fields", false)
			}
		}
		note := str(n["note"])
		values := stringArray(n["values"])
		if len(fieldsList) == 0 && !hasVisibleText(note) {
			v.add("17p", "error", "§11 Record", "Notice sin fields requiere note", p, false)
		}
		if state == "unchecked" && (action != "warn" || len(values) == 0 || hasVisibleText(note)) {
			v.add("17p", "error", "§11 Record", "unchecked requiere warn, values y ningún note", p, false)
		}
		if rawSources, exists := n["source"]; !exists || len(stringArray(rawSources)) == 0 {
			v.add("17p", "error", "§11 Record", "Notice.source requiere URL(s)", p+".source", false)
		} else {
			for _, source := range stringArray(rawSources) {
				if u, e := url.ParseRequestURI(source); e != nil || u.Scheme == "" {
					v.add("17p", "error", "§11 Record", "Notice.source debe ser URL", p+".source", false)
				}
			}
		}
		if targetValues, exists := n["targets"]; exists {
			list, ok := targetValues.([]any)
			if !ok {
				v.add("17p", "error", "§11 Record", "Notice.targets debe ser RecordTarget[]", p+".targets", false)
			} else {
				for j, target := range list {
					if _, _, ok := v.validateRecordTarget(target, false, false, recordFieldSpec{}, fmt.Sprintf("%s.targets[%d]", p, j)); !ok {
						v.add("17p", "error", "§11 Record", "Notice target inválido", fmt.Sprintf("%s.targets[%d]", p, j), false)
					}
				}
			}
		}
		if action == "block" && purpose != "lab_manufacturing" && (state == "unknown" || state == "not_asked") {
			v.add("17p", "warning", "§11 Record", "Block convertido en warn por status unknown/not_asked", p+".action", false)
		}
		if action == "block" && oneOf(purpose, "treatment", "second_opinion") && oneOf(priority, "urgent", "asap", "stat") {
			v.add("17p", "warning", "§11 Record", "Block no aplica a priority urgent/asap/stat", p+".action", false)
		}
	}
}

func (v *Validator) hasAssetURI(uri string) bool {
	for _, asset := range v.assets {
		if str(asset["uri"]) == uri {
			return true
		}
	}
	return false
}

func recordUnit(rule string) (string, bool) {
	match := unitRE.FindStringSubmatch(rule)
	if len(match) < 2 {
		return "", false
	}
	unit := strings.TrimSpace(match[1])
	if numericRangeRE.MatchString(unit) {
		return "", false
	}
	return unit, true
}

func validRecordDate(value string, fullOnly bool) bool {
	if _, e := time.Parse("2006-01-02", value); e == nil {
		return true
	}
	if fullOnly {
		return false
	}
	if year, e := strconv.Atoi(value); e == nil && len(value) == 4 {
		return year >= 1900 && year <= 2100
	}
	if len(value) == 7 {
		if t, e := time.Parse("2006-01", value); e == nil {
			y := t.Year()
			return y >= 1900 && y <= 2100
		}
	}
	return false
}

func validCustomScale(scale string) bool {
	if scale == "" || len([]rune(scale)) > 10 || strings.ContainsAny(scale, " \t\r\n") {
		return false
	}
	if regexp.MustCompile(`[0-9]`).MatchString(scale) {
		return true
	}
	if regexp.MustCompile(`^[IVXLCDM]+$`).MatchString(scale) {
		return true
	}
	return regexp.MustCompile(`^[A-Z]{1,3}$`).MatchString(scale)
}

func validTypedCode(value string) bool {
	parts := strings.Split(value, "|")
	var system, code string
	switch len(parts) {
	case 2:
		system, code = parts[0], parts[1]
	case 3:
		system, code = parts[0], parts[2]
		if !versionRE.MatchString(parts[1]) {
			return false
		}
	default:
		return false
	}
	return validCodeForSystem(system, code)
}

func validCodeForSystem(system, code string) bool {
	switch system {
	case "snomed":
		return len(code) >= 6 && len(code) <= 18 && allDigits(code) && validVerhoeff(code)
	case "loinc":
		return loincRE.MatchString(code)
	case "icd10es":
		return icd10CMRE.MatchString(code) || validICD10PCS(code)
	case "atc":
		return atcRE.MatchString(code)
	case "omd":
		return omdRE.MatchString(code)
	default:
		return false
	}
}

func validICD10PCS(code string) bool {
	if !icd10PCSCharsRE.MatchString(code) {
		return false
	}
	for _, r := range code {
		if r >= '0' && r <= '9' {
			return true
		}
	}
	return strings.HasSuffix(code, "ZZ")
}

func validVerhoeff(value string) bool {
	d := [10][10]int{{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 2, 3, 4, 0, 6, 7, 8, 9, 5}, {2, 3, 4, 0, 1, 7, 8, 9, 5, 6}, {3, 4, 0, 1, 2, 8, 9, 5, 6, 7}, {4, 0, 1, 2, 3, 9, 5, 6, 7, 8}, {5, 9, 8, 7, 6, 0, 4, 3, 2, 1}, {6, 5, 9, 8, 7, 1, 0, 4, 3, 2}, {7, 6, 5, 9, 8, 2, 1, 0, 4, 3}, {8, 7, 6, 5, 9, 3, 2, 1, 0, 4}, {9, 8, 7, 6, 5, 4, 3, 2, 1, 0}}
	p := [8][10]int{{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}, {1, 5, 7, 6, 2, 8, 3, 0, 9, 4}, {5, 8, 0, 3, 7, 9, 6, 1, 4, 2}, {8, 9, 1, 6, 0, 4, 3, 5, 2, 7}, {9, 4, 5, 3, 1, 2, 6, 8, 7, 0}, {4, 2, 8, 6, 5, 7, 3, 9, 0, 1}, {2, 7, 9, 3, 8, 0, 6, 4, 1, 5}, {7, 0, 4, 6, 9, 1, 3, 2, 5, 8}}
	c := 0
	for i := 0; i < len(value); i++ {
		n := int(value[len(value)-1-i] - '0')
		c = d[c][p[i%8][n]]
	}
	return c == 0
}

func allDigits(value string) bool {
	if value == "" {
		return false
	}
	for _, r := range value {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

func isFDIString(value any) bool {
	s, ok := value.(string)
	if !ok || len(s) != 2 || !allDigits(s) {
		return false
	}
	n, _ := strconv.Atoi(s)
	return validFDI(n)
}

func numericString(value string) bool {
	if value == "" {
		return false
	}
	for _, r := range value {
		if r < '0' || r > '9' {
			return false
		}
	}
	return true
}

func stringValue(value any) string {
	if s, ok := value.(string); ok {
		return s
	}
	if n, ok := num(value); ok {
		return strconv.FormatFloat(n, 'f', -1, 64)
	}
	if b, ok := value.(bool); ok {
		return strconv.FormatBool(b)
	}
	return ""
}

func hasVisibleText(value string) bool {
	for _, r := range value {
		if unicode.IsGraphic(r) && !unicode.IsControl(r) {
			return true
		}
	}
	return false
}

func oneOf(value string, options ...string) bool {
	for _, option := range options {
		if value == option {
			return true
		}
	}
	return false
}

func contains(options []string, value string) bool {
	for _, option := range options {
		if option == value {
			return true
		}
	}
	return false
}

func stringSliceEqual(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func stringSliceSubset(values, allowed []string) bool {
	set := map[string]bool{}
	for _, value := range allowed {
		set[value] = true
	}
	for _, value := range values {
		if !set[value] {
			return false
		}
	}
	return true
}

func stringArray(value any) []string {
	items, ok := value.([]any)
	if !ok {
		return nil
	}
	out := make([]string, 0, len(items))
	for _, item := range items {
		if s, ok := item.(string); ok {
			out = append(out, s)
		}
	}
	return out
}
