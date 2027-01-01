// lector lee y valida contenedores .uos. Está escrito solo con la norma de la versión 0.4.
//
//	lector validar CASO.uos
//	lector leer CASO.uos
//	lector todos CARPETA      los dos resultados de cada .uos de la carpeta
package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

func atof(s string) float64 { f, _ := strconv.ParseFloat(s, 64); return f }

func main() {
	if len(os.Args) != 3 {
		fmt.Fprintln(os.Stderr, "uso: lector validar|leer CASO.uos   |   lector todos CARPETA")
		os.Exit(2)
	}
	var sale any
	switch os.Args[1] {
	case "validar":
		sale = abre(os.Args[2]).informe()
	case "leer":
		sale = abre(os.Args[2]).leer()
	case "todos":
		fs, _ := filepath.Glob(filepath.Join(os.Args[2], "*.uos"))
		r := map[string]any{}
		for _, f := range fs {
			c := abre(f)
			r[strings.TrimSuffix(filepath.Base(f), ".uos")] = map[string]any{"validar": c.informe(), "leer": c.leer()}
		}
		sale = r
	default:
		fmt.Fprintln(os.Stderr, "no conozco esa orden:", os.Args[1])
		os.Exit(2)
	}
	e := json.NewEncoder(os.Stdout)
	e.SetEscapeHTML(false)
	e.SetIndent("", " ")
	if err := e.Encode(sale); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}

// abre valida un fichero. Lo que llega es, por definición, algo que nadie ha comprobado: si algo lo
// hace fallar, es un hallazgo y no un fallo del programa (§13.3).
func abre(ruta string) (c *caso) {
	b, err := os.ReadFile(ruta)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
	return valida1(b)
}
