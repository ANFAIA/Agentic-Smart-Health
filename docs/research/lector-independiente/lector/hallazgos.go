package main

import (
	"fmt"
	"strings"
)

type hallazgo struct {
	Severity string  `json:"severity"`
	Section  string  `json:"section"`
	Message  string  `json:"message"`
	Path     *string `json:"path"`
	rutina   bool
}

type informe struct {
	Verdict       string     `json:"verdict"`
	Findings      []hallazgo `json:"findings"`
	Distributable bool       `json:"distributable"`
}

// Cada hallazgo lleva el código que pide §13.3 (UOS-E-005, UOS-W-017b) al principio del mensaje, y en
// `section` la fila de la tabla y el apartado que pone la regla.
func codigo(sev, check string) string {
	n := strings.TrimRight(check, "abcdefghijklmnopqrstuvwxyz")
	return fmt.Sprintf("UOS-%s-%s%s%s", sev, strings.Repeat("0", max(0, 3-len(n))), n, check[len(n):])
}

func (c *caso) pon(sev, check, secc, ruta string, rutina bool, f string, a ...any) {
	h := hallazgo{Severity: map[string]string{"E": "error", "W": "warning"}[sev], rutina: rutina}
	h.Section = secc
	h.Message = fmt.Sprintf(f, a...)
	if check != "" {
		h.Section = "§13.3 check " + check + "; " + secc
		h.Message = codigo(sev, check) + ": " + h.Message
	}
	if ruta != "" {
		h.Path = &ruta
	}
	c.hallazgos = append(c.hallazgos, h)
}

// E es un error. W, un aviso que la norma manda dar y que no sale en un contenedor corriente: cambia
// el veredicto. R, un aviso de rutina, que no lo cambia.
//
// La norma no separa W de R. El criterio, fijado antes de abrir ningún caso: es de rutina lo que ya
// le saldría a `valid.uos`, el contenedor válido de referencia cuyo manifiesto imprime el apéndice C
// (originales fuera, sin propósito de uso, sin convenio anatómico, sin vistas, procedencia sin
// resolver), y lo que la propia norma dice que sale siempre. Lo demás es W.
func (c *caso) E(check, secc, ruta, f string, a ...any) {
	c.pon("E", check, secc, ruta, false, f, a...)
}
func (c *caso) W(check, secc, ruta, f string, a ...any) {
	c.pon("W", check, secc, ruta, false, f, a...)
}
func (c *caso) R(check, secc, ruta, f string, a ...any) { c.pon("W", check, secc, ruta, true, f, a...) }

// O es una observación: un MUST de la norma sin fila en la tabla de §13.3. «Conforme» se define por
// esa tabla, así que se dice y no cambia el veredicto.
func (c *caso) O(secc, ruta, f string, a ...any) {
	c.pon("W", "", secc, ruta, true, "sin comprobación en §13.3: "+f, a...)
}

func (c *caso) errores() int {
	n := 0
	for _, h := range c.hallazgos {
		if h.Severity == "error" {
			n++
		}
	}
	return n
}

func (c *caso) informe() informe {
	i := informe{Verdict: "valid", Findings: []hallazgo{}, Distributable: c.distribuible}
	for _, sev := range []string{"error", "warning"} { // los errores, primero
		for _, h := range c.hallazgos {
			if h.Severity != sev {
				continue
			}
			i.Findings = append(i.Findings, h)
			if sev == "error" {
				i.Verdict = "error"
			} else if !h.rutina && i.Verdict == "valid" {
				i.Verdict = "warning"
			}
		}
	}
	return i
}
