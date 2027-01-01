package main

import (
	"archive/zip"
	"encoding/json"
	"fmt"
	"io"
	"os"
)

func osOpen(p string) (io.ReadCloser, error) { return os.Open(p) }
func main() {
	if len(os.Args) != 3 || !(os.Args[1] == "validar" || os.Args[1] == "leer") {
		fmt.Fprintln(os.Stderr, "uso: lector validar|leer CASO.uos")
		os.Exit(2)
	}
	if os.Args[1] == "validar" {
		_ = json.NewEncoder(os.Stdout).Encode(runValidate(os.Args[2]))
		return
	}
	r, e := runRead(os.Args[2])
	if e != nil {
		fmt.Fprintln(os.Stderr, e)
		os.Exit(1)
	}
	_ = json.NewEncoder(os.Stdout).Encode(r)
}

type Reading struct {
	Center []float64 `json:"centro_mm"`
	Field  any       `json:"gris_field"`
	Fit    any       `json:"gris_field_fit"`
	Color  any       `json:"color_diente_44"`
}

func openZIP(p string) (*zip.ReadCloser, error) { return zip.OpenReader(p) }
