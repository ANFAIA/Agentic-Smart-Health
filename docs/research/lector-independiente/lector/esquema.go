package main

// La parte de JSON Schema 2020-12 que usan los esquemas que publica la norma. Si un esquema trajera
// una palabra que aquí no está, `palabras` lo dice: no se pasa por alto.

import (
	"embed"
	"fmt"
	"regexp"
	"strings"
)

//go:embed esquemas/*.json
var esquemas embed.FS

type fallo struct {
	ruta, clase, texto string // clase: extra | requerido | tipo | valor
	clave              string // la clave de más, si la clase es extra
}

var conocidas = []string{"$defs", "$schema", "$id", "$ref", "title", "description", "default", "format", "type", "enum",
	"const", "pattern", "minimum", "maximum", "minLength", "minItems", "maxItems", "items", "properties", "required",
	"additionalProperties", "anyOf"}

func cargaEsquema(nombre string) objeto {
	b, err := esquemas.ReadFile("esquemas/" + nombre)
	if err != nil {
		panic(err)
	}
	v, err := leeJSON(b)
	if err != nil {
		panic(err)
	}
	return obj(v)
}

func valida(raiz, s objeto, v any, ruta string, sale *[]fallo) {
	pon := func(clase, f string, a ...any) {
		*sale = append(*sale, fallo{ruta: ruta, clase: clase, texto: fmt.Sprintf(f, a...)})
	}
	if x := extras(s, conocidas...); len(x) > 0 {
		panic("el esquema usa palabras que este validador no conoce: " + une(x))
	}
	if r := texto(s["$ref"]); r != "" {
		d := obj(obj(raiz["$defs"])[strings.TrimPrefix(r, "#/$defs/")])
		if d == nil {
			panic("referencia sin resolver: " + r)
		}
		valida(raiz, d, v, ruta, sale)
	}
	if ops := lista(s["anyOf"]); ops != nil {
		var mejor []fallo
		for i, o := range ops {
			var f []fallo
			valida(raiz, obj(o), v, ruta, &f)
			if len(f) == 0 {
				mejor = nil
				break
			}
			// De las opciones que fallan se cuenta la que no es «null», que es la que dice algo.
			if i == 0 || texto(obj(o)["type"]) != "null" {
				mejor = f
			}
		}
		*sale = append(*sale, mejor...)
	}
	if t := texto(s["type"]); t != "" && !esTipo(v, t) {
		pon("tipo", "se esperaba %s", t)
		return
	}
	if e, hay := s["enum"]; hay {
		bien := false
		for _, x := range lista(e) {
			bien = bien || igualJSON(x, v)
		}
		if !bien {
			pon("valor", "no es uno de los valores admitidos")
		}
	}
	if c, hay := s["const"]; hay && !igualJSON(c, v) {
		pon("valor", "no es el valor fijo que toca")
	}
	if t, ok := v.(string); ok {
		if p := texto(s["pattern"]); p != "" && !regexp.MustCompile(p).MatchString(t) {
			pon("valor", "no encaja con %s", p)
		}
		if m, ok := entero(s["minLength"]); ok && int64(len([]rune(t))) < m {
			pon("valor", "demasiado corto")
		}
	}
	if n, ok := num(v); ok {
		if m, ok := num(s["minimum"]); ok && n < m {
			pon("valor", "por debajo de %v", m)
		}
		if m, ok := num(s["maximum"]); ok && n > m {
			pon("valor", "por encima de %v", m)
		}
	}
	if l, ok := v.([]any); ok {
		if m, ok := entero(s["minItems"]); ok && int64(len(l)) < m {
			pon("valor", "tiene %d elementos y hacen falta %d", len(l), m)
		}
		if m, ok := entero(s["maxItems"]); ok && int64(len(l)) > m {
			pon("valor", "tiene %d elementos y caben %d", len(l), m)
		}
		if it := obj(s["items"]); it != nil {
			for i, x := range l {
				valida(raiz, it, x, etiqueta(ruta, i, x), sale)
			}
		}
	}
	if o, ok := v.(objeto); ok {
		props := obj(s["properties"])
		for _, r := range cadenas(s["required"]) {
			if _, hay := o[r]; !hay {
				pon("requerido", "falta %s", r)
			}
		}
		for _, k := range claves(o) {
			sub := ruta + "." + k
			if ruta == "" {
				sub = k
			}
			if p, hay := props[k]; hay {
				valida(raiz, obj(p), o[k], sub, sale)
				continue
			}
			switch ap := s["additionalProperties"].(type) {
			case bool:
				if !ap {
					*sale = append(*sale, fallo{ruta: sub, clase: "extra", texto: "clave desconocida", clave: k})
				}
			case objeto:
				valida(raiz, ap, o[k], sub, sale)
			}
		}
	}
}

// etiqueta nombra un elemento de una lista por su id si lo tiene, como hace la norma en `path` (§13.3).
func etiqueta(ruta string, i int, x any) string {
	if id := texto(obj(x)["id"]); id != "" {
		return fmt.Sprintf("%s[%s]", ruta, id)
	}
	return fmt.Sprintf("%s[%d]", ruta, i)
}

func esTipo(v any, t string) bool {
	switch t {
	case "object":
		_, ok := v.(objeto)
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
	case "null":
		return v == nil
	case "number":
		_, ok := num(v)
		return ok
	case "integer":
		_, ok := entero(v)
		return ok
	}
	return false
}
