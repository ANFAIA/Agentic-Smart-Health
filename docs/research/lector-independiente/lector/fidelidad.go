package main

// La extensión uos_fidelity_provenance 1.0 (§3.1). La norma da su esquema y tres cosas que rechazar:
// pérdidas heredadas quitadas o cambiadas, linaje con ciclos o que se contradice, y salidas que
// dependen de una inferencia declaradas fuera de la capa 3. Los detalles están en un documento que no
// viaja con ella, así que lo de aquí es lo que se puede sacar de esas tres frases.

const secFid = "§3.1"

func (c *caso) fidelidad() {
	e := obj(obj(c.man["extensions"])["uos_fidelity_provenance"])
	if e == nil {
		return
	}
	const fija = "metadata/fidelity-provenance.json"
	ruta := texto(e["uri"])
	if ruta != fija {
		c.E("21", secFid, "extensions[uos_fidelity_provenance].uri", "no lleva a %s", fija)
		return
	}
	o, err := c.objeto(ruta)
	if err != nil {
		c.E("21", secFid, ruta, "%v", err)
		return
	}
	esq := cargaEsquema("uos-fidelity-provenance-1.0.schema.json")
	var f []fallo
	valida(esq, esq, o, "", &f)
	for _, x := range f {
		c.E("21", secFid, ruta+"#"+x.ruta, "%s", x.texto)
	}
	if len(f) > 0 {
		return
	}
	regs := obj(o["assets"])
	sinFuentes := []string{}
	for _, id := range claves(regs) {
		r, x := ruta+"#assets."+id, obj(regs[id])
		a := c.porID[id]
		if a == nil {
			c.E("21", secFid, r, "habla de un asset que no está declarado")
			continue
		}
		fs := cadenas(x["sources"])
		for _, s := range fs {
			if c.porID[s] == nil {
				c.E("21", secFid, r+".sources", "nombra un asset que no está declarado: %s", s)
			}
		}
		if len(fs) > 0 && len(a.fuentes) > 0 && !(dentro(fs, a.fuentes) && dentro(a.fuentes, fs)) {
			c.E("21", secFid, r+".sources", "no son los mismos orígenes que derived_from en el manifiesto")
		}
		st := texto(x["source_status"])
		if st == "resolved" && len(fs) == 0 || st == "not_applicable" && len(fs) > 0 {
			c.E("21", secFid, r+".source_status", "dice %s, y sus orígenes dicen otra cosa", st)
		}
		if st == "unresolved" || st == "" {
			sinFuentes = append(sinFuentes, id)
		}
		if texto(x["origin"]) == "inferred" && a.capa != 3 {
			c.E("21", secFid, r+".origin", "lo hizo un modelo y su asset no es de la capa 3")
		}
		if a.capa != 3 {
			if q := c.dependeDeInferencia(id, regs, map[string]bool{}); q != "" {
				c.E("21", secFid, r+".sources", "sale de %s, que es inferencia, y no es de la capa 3", q)
			}
		}
		c.perdidas(id, x, regs, r)
		c.evidencias(x, r)
	}
	if ciclo := c.ciclo(regs); ciclo != "" {
		c.E("21", secFid, ruta+"#assets."+ciclo, "sus orígenes llevan de vuelta a él mismo")
	}
	if len(sinFuentes) > 0 {
		c.R("21", secFid, ruta, "no se sabe de qué salen: %s", une(sinFuentes))
	}
	var sin []string
	for _, a := range c.assets {
		if _, hay := regs[a.id]; !hay {
			sin = append(sin, a.id)
		}
	}
	if len(sin) > 0 {
		c.R("20", secFid, ruta, "sin registro de fidelidad, así que no se sabe qué perdieron: %s", une(sin))
	}
}

func (c *caso) origenes(id string, regs objeto) []string {
	r := cadenas(obj(regs[id])["sources"])
	if a := c.porID[id]; a != nil {
		r = append(r, a.fuentes...)
	}
	return r
}

func (c *caso) dependeDeInferencia(id string, regs objeto, visto map[string]bool) string {
	visto[id] = true
	for _, s := range c.origenes(id, regs) {
		if a := c.porID[s]; a != nil && a.capa == 3 || texto(obj(regs[s])["origin"]) == "inferred" {
			return s
		}
		if !visto[s] {
			if q := c.dependeDeInferencia(s, regs, visto); q != "" {
				return q
			}
		}
	}
	return ""
}

func (c *caso) ciclo(regs objeto) string {
	estado := map[string]int{}
	var mal string
	var anda func(string)
	anda = func(id string) {
		estado[id] = 1
		for _, s := range c.origenes(id, regs) {
			if estado[s] == 1 && mal == "" {
				mal = s
			} else if estado[s] == 0 {
				anda(s)
			}
		}
		estado[id] = 2
	}
	for _, a := range c.assets {
		if estado[a.id] == 0 {
			anda(a.id)
		}
	}
	return mal
}

// perdidas: lo que perdió un origen, suyo o heredado, tiene que estar igual entre lo heredado.
func (c *caso) perdidas(id string, x, regs objeto, r string) {
	mias := map[string]any{}
	for _, p := range lista(x["inherited_losses"]) {
		mias[texto(obj(p)["id"])] = p
	}
	for _, s := range cadenas(x["sources"]) {
		o := obj(regs[s])
		if s == id {
			continue
		}
		for _, k := range []string{"introduced_losses", "inherited_losses"} {
			for _, p := range lista(o[k]) {
				pid := texto(obj(p)["id"])
				if q, hay := mias[pid]; !hay {
					c.E("20", secFid, r+".inherited_losses", "falta una pérdida que trae de %s: %s", s, pid)
				} else if !igualJSON(q, p) {
					c.E("20", secFid, r+".inherited_losses", "la pérdida que trae de %s no es la misma: %s", s, pid)
				}
			}
		}
	}
}

func (c *caso) evidencias(x objeto, r string) {
	var anda func(v any, r string)
	anda = func(v any, r string) {
		switch y := v.(type) {
		case []any:
			for i, w := range y {
				anda(w, etiqueta(r, i, w))
			}
		case objeto:
			ev := lista(y["evidence"])
			if texto(y["state"]) == "verified" && len(ev) == 0 {
				c.E("20", secFid, r, "dice estar verificado y no trae ninguna evidencia")
			}
			if s := texto(y["reference_asset"]); s != "" && c.porID[s] == nil {
				c.E("20", secFid, r, "se apoya en un asset que no está declarado: %s", s)
			}
			if k := texto(y["conclusion"]); k != "" && k != "unknown" && len(ev) == 0 {
				c.W("20", secFid, r, "concluye para qué sirve en la clínica y no trae ninguna evidencia")
			}
			for _, k := range claves(y) {
				if k != "parameters" {
					anda(y[k], r+"."+k)
				}
			}
		}
	}
	anda(x, r)
	if g := obj(x["geometric_uncertainty"]); texto(g["state"]) == "declared" && len(lista(g["evidence"])) == 0 {
		c.E("20", secFid, r+".geometric_uncertainty", "sin evidencia, la incertidumbre geométrica es desconocida")
	}
}
