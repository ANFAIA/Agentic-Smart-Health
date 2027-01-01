package main

import (
	"encoding/json"
	"fmt"
	"math"
	"regexp"
	"strconv"
	"strings"
	"time"
)

type schemaCheck struct{ defs map[string]any }

func (s schemaCheck) check(v, sc any, p string) []string {
	m, ok := sc.(map[string]any)
	if !ok {
		return nil
	}
	var out []string
	if ref, ok := m["$ref"].(string); ok {
		if strings.HasPrefix(ref, "#/$defs/") {
			return s.check(v, s.defs[strings.TrimPrefix(ref, "#/$defs/")], p)
		}
	}
	if al, ok := m["anyOf"].([]any); ok {
		for _, q := range al {
			if len(s.check(v, q, p)) == 0 {
				return nil
			}
		}
		return []string{p + ": no coincide con ningún tipo permitido"}
	}
	if c, ok := m["const"]; ok && !same(c, v) {
		out = append(out, p+": valor distinto de const")
	}
	if es, ok := m["enum"].([]any); ok {
		hit := false
		for _, e := range es {
			if same(e, v) {
				hit = true
			}
		}
		if !hit {
			out = append(out, p+": valor fuera del enum")
		}
	}
	if al, ok := m["oneOf"].([]any); ok {
		matches := 0
		for _, q := range al {
			if len(s.check(v, q, p)) == 0 {
				matches++
			}
		}
		if matches != 1 {
			return []string{p + ": no coincide exactamente con una alternativa"}
		}
	}
	if all, ok := m["allOf"].([]any); ok {
		for _, q := range all {
			out = append(out, s.check(v, q, p)...)
		}
	}
	if q, ok := m["not"]; ok && len(s.check(v, q, p)) == 0 {
		out = append(out, p+": coincide con una forma prohibida")
	}
	if typ, ok := m["type"]; ok && !jsonType(v, typ) {
		return []string{p + ": tipo JSON incorrecto"}
	}
	if obj, ok := v.(map[string]any); ok {
		if min, ok := num(m["minProperties"]); ok && float64(len(obj)) < min {
			out = append(out, p+": faltan propiedades")
		}
		if max, ok := num(m["maxProperties"]); ok && float64(len(obj)) > max {
			out = append(out, p+": demasiadas propiedades")
		}
		if req, ok := m["required"].([]any); ok {
			for _, k := range req {
				if _, yes := obj[k.(string)]; !yes {
					out = append(out, p+"."+k.(string)+": requerido")
				}
			}
		}
		props, _ := m["properties"].(map[string]any)
		add := m["additionalProperties"]
		for k, x := range obj {
			if ps, yes := props[k]; yes {
				out = append(out, s.check(x, ps, p+"."+k)...)
			} else if add == false {
				out = append(out, p+"."+k+": propiedad desconocida")
			} else if add != nil && add != true {
				out = append(out, s.check(x, add, p+"."+k)...)
			}
		}
	} else if a, ok := v.([]any); ok {
		if min, ok := num(m["minItems"]); ok && float64(len(a)) < min {
			out = append(out, p+": array demasiado corto")
		}
		if max, ok := num(m["maxItems"]); ok && float64(len(a)) > max {
			out = append(out, p+": array demasiado largo")
		}
		if boolean(m["uniqueItems"]) {
			foundDuplicate := false
			for i := 1; i < len(a) && !foundDuplicate; i++ {
				for j := 0; j < i; j++ {
					if same(a[i], a[j]) {
						out = append(out, p+": elementos repetidos")
						foundDuplicate = true
						break
					}
				}
			}
		}
		if it, ok := m["items"]; ok {
			for i, x := range a {
				out = append(out, s.check(x, it, fmt.Sprintf("%s[%d]", p, i))...)
			}
		}
	} else if str, ok := v.(string); ok {
		if pat, ok := m["pattern"].(string); ok {
			r, e := regexp.Compile(pat)
			if e == nil && !r.MatchString(str) {
				out = append(out, p+": formato inválido")
			}
		}
		if min, ok := num(m["minLength"]); ok && float64(len(str)) < min {
			out = append(out, p+": texto vacío o corto")
		}
		if max, ok := num(m["maxLength"]); ok && float64(len(str)) > max {
			out = append(out, p+": texto demasiado largo")
		}
		if m["format"] == "date-time" {
			if _, e := time.Parse(time.RFC3339, str); e != nil {
				out = append(out, p+": fecha date-time inválida")
			}
		}
	} else if n, ok := num(v); ok {
		if min, ok := num(m["minimum"]); ok && n < min {
			out = append(out, p+": menor que mínimo")
		}
		if max, ok := num(m["maximum"]); ok && n > max {
			out = append(out, p+": mayor que máximo")
		}
		if math.IsNaN(n) || math.IsInf(n, 0) {
			out = append(out, p+": número no finito")
		}
	}
	return out
}
func same(a, b any) bool {
	aa, _ := json.Marshal(a)
	bb, _ := json.Marshal(b)
	return string(aa) == string(bb)
}
func jsonType(v any, t any) bool {
	if ts, ok := t.([]any); ok {
		for _, candidate := range ts {
			if s, ok := candidate.(string); ok && jsonType(v, s) {
				return true
			}
		}
		return false
	}
	name, ok := t.(string)
	if !ok {
		return true
	}
	switch name {
	case "object":
		_, ok := v.(map[string]any)
		return ok
	case "array":
		_, ok := v.([]any)
		return ok
	case "string":
		_, ok := v.(string)
		return ok
	case "boolean":
		_, ok := v.(bool)
		return ok
	case "number":
		_, ok := v.(float64)
		return ok
	case "integer":
		n, ok := v.(float64)
		return ok && n == math.Trunc(n)
	case "null":
		return v == nil
	}
	return true
}
func num(v any) (float64, bool)          { n, ok := v.(float64); return n, ok }
func obj(v any) map[string]any           { m, _ := v.(map[string]any); return m }
func arr(v any) []any                    { a, _ := v.([]any); return a }
func str(v any) string                   { s, _ := v.(string); return s }
func boolean(v any) bool                 { b, _ := v.(bool); return b }
func get(m map[string]any, k string) any { return m[k] }
func parseJSON(b []byte) (any, error) {
	return parseJSONWithDuplicatePolicy(b, false)
}
func parseManifestJSON(b []byte) (any, error) {
	return parseJSONWithDuplicatePolicy(b, true)
}
func parseJSONWithDuplicatePolicy(b []byte, rejectDuplicateKeys bool) (any, error) {
	d := json.NewDecoder(strings.NewReader(string(b)))
	d.UseNumber()
	v, e := parseToken(d, rejectDuplicateKeys)
	if e != nil {
		return nil, e
	}
	if _, e = d.Token(); e == nil {
		return nil, fmt.Errorf("contenido JSON adicional")
	} else if e.Error() != "EOF" {
		return nil, e
	}
	return v, nil
}
func parseToken(d *json.Decoder, rejectDuplicateKeys bool) (any, error) {
	t, e := d.Token()
	if e != nil {
		return nil, e
	}
	switch x := t.(type) {
	case json.Delim:
		if x == '{' {
			m := map[string]any{}
			for d.More() {
				k0, e := d.Token()
				if e != nil {
					return nil, e
				}
				k := k0.(string)
				if _, exists := m[k]; exists && rejectDuplicateKeys {
					return nil, fmt.Errorf("clave repetida %q", k)
				}
				v, e := parseToken(d, rejectDuplicateKeys)
				if e != nil {
					return nil, e
				}
				m[k] = v
			}
			_, e = d.Token()
			return m, e
		}
		if x == '[' {
			a := []any{}
			for d.More() {
				v, e := parseToken(d, rejectDuplicateKeys)
				if e != nil {
					return nil, e
				}
				a = append(a, v)
			}
			_, e = d.Token()
			return a, e
		}
	}
	if n, ok := t.(json.Number); ok {
		f, e := strconv.ParseFloat(string(n), 64)
		if e != nil || math.IsNaN(f) || math.IsInf(f, 0) {
			return nil, fmt.Errorf("número JSON fuera de rango")
		}
		return f, nil
	}
	return t, nil
}
func number(v any) float64 { n, _ := num(v); return n }
