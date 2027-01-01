package main

// JSON genérico, con los números como vienen escritos.

import (
	"bytes"
	"encoding/json"
	"errors"
	"io"
	"math"
	"sort"
	"strings"
)

type objeto = map[string]any

func leeJSON(b []byte) (any, error) {
	d := json.NewDecoder(bytes.NewReader(b))
	d.UseNumber()
	var v any
	if err := d.Decode(&v); err != nil {
		return nil, errors.New("no es JSON")
	}
	if _, err := d.Token(); err != io.EOF {
		return nil, errors.New("hay algo detrás del JSON")
	}
	return v, nil
}

func obj(v any) objeto  { o, _ := v.(objeto); return o }
func lista(v any) []any { l, _ := v.([]any); return l }
func texto(v any) string {
	s, _ := v.(string)
	return s
}
func esNulo(v any) bool { return v == nil }

// num da el número y si lo es. Uno que no cabe en un float64 vuelve como infinito.
func num(v any) (float64, bool) {
	n, ok := v.(json.Number)
	if !ok {
		return 0, false
	}
	f, err := n.Float64()
	if err != nil && !math.IsInf(f, 0) {
		return 0, false
	}
	return f, true
}

func finito(v any) (float64, bool) {
	f, ok := num(v)
	return f, ok && !math.IsInf(f, 0) && !math.IsNaN(f)
}

func entero(v any) (int64, bool) {
	f, ok := finito(v)
	if !ok || f != math.Trunc(f) || math.Abs(f) > 1<<53 {
		return 0, false
	}
	return int64(f), true
}

func cadenas(v any) []string {
	var r []string
	for _, x := range lista(v) {
		if s, ok := x.(string); ok {
			r = append(r, s)
		}
	}
	return r
}

func claves[T any](m map[string]T) []string {
	r := make([]string, 0, len(m))
	for k := range m {
		r = append(r, k)
	}
	sort.Strings(r)
	return r
}

func contiene(l []string, s string) bool {
	for _, x := range l {
		if x == s {
			return true
		}
	}
	return false
}

// extras da las claves de o que no están en permitidas.
func extras(o objeto, permitidas ...string) []string {
	var r []string
	for _, k := range claves(o) {
		if !contiene(permitidas, k) {
			r = append(r, k)
		}
	}
	return r
}

func igualJSON(a, b any) bool {
	switch x := a.(type) {
	case objeto:
		y, ok := b.(objeto)
		if !ok || len(x) != len(y) {
			return false
		}
		for k, v := range x {
			w, ok := y[k]
			if !ok || !igualJSON(v, w) {
				return false
			}
		}
		return true
	case []any:
		y, ok := b.([]any)
		if !ok || len(x) != len(y) {
			return false
		}
		for i := range x {
			if !igualJSON(x[i], y[i]) {
				return false
			}
		}
		return true
	case json.Number:
		p, ok1 := num(a)
		q, ok2 := num(b)
		return ok1 && ok2 && p == q
	}
	return a == b
}

func une(l []string) string { return strings.Join(l, ", ") }
