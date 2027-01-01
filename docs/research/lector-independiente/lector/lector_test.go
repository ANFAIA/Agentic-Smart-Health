package main

// Un contenedor hecho a partir del manifiesto del apéndice C, y roto de una en una. No usa los casos.

import (
	"archive/zip"
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math"
	"os"
	"strings"
	"testing"
)

type bola struct {
	man     map[string]any
	fich    map[string][]byte
	orden   []string
	metodo  uint16
	sobra   map[string][]byte
	alreves bool
}

func glbDe(j string, bin []byte) []byte {
	for len(j)%4 != 0 {
		j += " "
	}
	for len(bin)%4 != 0 {
		bin = append(bin, 0)
	}
	var b bytes.Buffer
	w := func(v uint32) { binary.Write(&b, binary.LittleEndian, v) }
	b.WriteString("glTF")
	w(2)
	w(uint32(12 + 8 + len(j) + 8 + len(bin)))
	w(uint32(len(j)))
	w(0x4E4F534A)
	b.WriteString(j)
	w(uint32(len(bin)))
	w(0x004E4942)
	b.Write(bin)
	return b.Bytes()
}

func f32(v ...float32) []byte {
	var b bytes.Buffer
	binary.Write(&b, binary.LittleEndian, v)
	return b.Bytes()
}

const malla = `{"asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0%s}],"meshes":[{"primitives":[{"attributes":{"POSITION":0}%s}]}],
"accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3"}],"bufferViews":[{"buffer":0,"byteLength":36}],"buffers":[{"byteLength":36}]}`

func malla1(hijos, prim string) []byte {
	return glbDe(strings.Replace(strings.Replace(malla, "%s", hijos, 1), "%s", prim, 1), f32(0, 0, 0, 1, 0, 0, 0, 1, 0))
}

func nueva(t *testing.T) *bola {
	tex, err := os.ReadFile("../norma/norma.tex")
	if err != nil {
		t.Skip("no está la norma")
	}
	s := string(tex)
	s = s[strings.Index(s, "% generado: manifiesto-completo"):]
	s = s[strings.Index(s, "{\n \"uos_version\""):]
	s = s[:strings.Index(s, "\\end{lstlisting}")]
	b := &bola{fich: map[string][]byte{}, sobra: map[string][]byte{}}
	if err := json.Unmarshal([]byte(s), &b.man); err != nil {
		t.Fatal(err)
	}
	b.fich["scene/scene.glb"] = malla1("", "")
	b.fich["clinical/observations.json"] = []byte(`{"schema":"uos-clinical/2.0","regulatory":{"layer":1,"default":true},"teeth":[{"fdi":"11","n_roots":{"value":1,"regulatory":{"layer":1},"derivation":"deterministic"}}]}`)
	b.fich["metadata/fidelity-provenance.json"] = []byte(`{"schema":"uos-fidelity-provenance/1.0","assets":{"asset.scene":{"origin":"computed","sources":["asset.ios"],"source_status":"resolved"}}}`)
	return b
}

func (b *bola) asset(id string) map[string]any {
	for _, a := range b.man["assets"].([]any) {
		if a.(map[string]any)["id"] == id {
			return a.(map[string]any)
		}
	}
	return nil
}

func (b *bola) mete(id, kind, uri string, capa int, de []any, d []byte) map[string]any {
	a := map[string]any{"id": id, "kind": kind, "visit": "v1", "uri": uri, "media_type": "x/y", "frame": "frame.ios_master",
		"regulatory": map[string]any{"layer": capa, "clearances": []any{}}, "derived_from": de}
	b.fich[uri] = d
	b.man["assets"] = append(b.man["assets"].([]any), a)
	return a
}

func (b *bola) bytes() []byte {
	for _, x := range b.man["assets"].([]any) {
		a := x.(map[string]any)
		if d, hay := b.fich[a["uri"].(string)]; hay {
			a["sha256"], a["bytes"] = huella(d), len(d)
			if b.orden != nil && b.orden[0] == a["id"] {
				a["sha256"] = huella([]byte("otro"))
			}
		}
	}
	m, _ := json.Marshal(b.man)
	if p, _ := b.man["provenance"].(map[string]any); p["chain"] != nil && b.sobra[cadena] == nil {
		b.sobra[cadena], _ = json.Marshal(map[string]any{"case_id": b.man["case_id"], "links": []any{map[string]any{
			"version": 1, "manifest_sha256": huella(m), "prev_manifest_sha256": p["prev_manifest_sha256"], "created": "2027-01-01T00:00:00Z"}}})
	}
	var z bytes.Buffer
	w := zip.NewWriter(&z)
	pon := func(n string, d []byte) {
		e, _ := w.CreateHeader(&zip.FileHeader{Name: n, Method: b.metodo})
		e.Write(d)
	}
	if !b.alreves {
		pon("manifest.json", m)
	}
	for _, k := range claves(b.fich) {
		pon(k, b.fich[k])
	}
	for _, k := range claves(b.sobra) {
		pon(k, b.sobra[k])
	}
	if b.alreves {
		pon("manifest.json", m)
	}
	w.Close()
	return z.Bytes()
}

const reg = `{"id":"reg.a","source_frame":"frame.ct","target_frame":"frame.ios_master","transform_4x4_row_major":[0.99860,0.01655,0.05030,-3.5488,-0.04080,-0.36511,0.93007,-62.7501,0.03375,-0.93082,-0.36393,-22.7951,0,0,0,1],
"method":"crown_edge","fit_for":["visualization"],"operator":"a person","verified_by":"someone","regulatory":{"layer":2,"clearances":[]}}`

func (b *bola) conCT(cambia func(r map[string]any)) {
	var r map[string]any
	json.Unmarshal([]byte(reg), &r)
	if cambia != nil {
		cambia(r)
	}
	b.man["registrations"] = []any{r}
	b.man["frames"] = []any{map[string]any{"id": "frame.ct", "anatomical": "LPS", "dicom_frame_of_reference_uid": "1.2.3"}}
	b.asset("asset.ios")["frame"] = "frame.ct"
}

func TestApendiceC(t *testing.T) {
	prueba := func(nombre, veredicto, codigo string, rompe func(b *bola)) {
		b := nueva(t)
		if rompe != nil {
			rompe(b)
		}
		i := valida1(b.bytes()).informe()
		hay := codigo == ""
		for _, h := range i.Findings {
			hay = hay || strings.HasPrefix(h.Message, codigo+":")
		}
		if i.Verdict != veredicto || !hay {
			j, _ := json.MarshalIndent(i, "", " ")
			t.Errorf("%s: se esperaba %s con %s\n%s", nombre, veredicto, codigo, j)
		}
	}
	prueba("el del apéndice C", "valid", "UOS-W-006", nil)
	prueba("comprimido", "error", "UOS-E-002", func(b *bola) { b.metodo = zip.Deflate })
	prueba("manifiesto al final", "error", "UOS-E-001", func(b *bola) { b.alreves = true })
	prueba("huella", "error", "UOS-E-005", func(b *bola) { b.orden = []string{"asset.scene"} })
	prueba("clave de más", "error", "UOS-E-004", func(b *bola) { b.man["nueva"] = 1 })
	prueba("versión 0.5", "warning", "UOS-W-004", func(b *bola) { b.man["uos_version"] = "0.5"; b.man["nueva"] = 1 })
	prueba("versión 1.0", "error", "UOS-E-004", func(b *bola) { b.man["uos_version"] = "1.0" })
	prueba("externo con ruta", "error", "UOS-E-004", func(b *bola) { b.asset("asset.ios")["uri"] = "x.stl" })
	prueba("fichero de más", "error", "UOS-E-017g", func(b *bola) { b.sobra["notas.txt"] = []byte("x") })
	prueba("firmas", "warning", "UOS-W-012", func(b *bola) { b.sobra["provenance/signatures/a.sig"] = []byte("x") })
	prueba("cadena sin declarar", "error", "UOS-E-011", func(b *bola) { b.man["provenance"] = map[string]any{}; b.sobra[cadena] = []byte("{}") })
	prueba("sin cadena", "warning", "UOS-W-010", func(b *bola) {
		b.man["provenance"] = map[string]any{"prev_manifest_sha256": strings.Repeat("a", 64)}
	})
	prueba("capa 3 fuera", "error", "UOS-E-017", func(b *bola) { b.asset("asset.scene")["regulatory"] = map[string]any{"layer": 3} })
	prueba("fdi en la malla", "error", "UOS-E-017b", func(b *bola) { b.fich["scene/scene.glb"] = malla1("", `,"extras":{"uos_fdi":"11"}`) })
	prueba("capa 2 sin origen", "error", "UOS-E-017c", func(b *bola) { b.asset("asset.scene")["derived_from"] = []any{} })
	prueba("inferido en la capa 1", "error", "UOS-E-017d", func(b *bola) {
		b.fich["clinical/observations.json"] = []byte(`{"teeth":[{"fdi":"11","ph":{"value":7,"regulatory":{"layer":1},"derivation":"inferred"}}]}`)
	})
	prueba("error nulo", "error", "UOS-E-017r", func(b *bola) {
		b.fich["clinical/observations.json"] = []byte(`{"teeth":[],"measurements":[{"name":"x","value":1,"unit":"mm","error":null}]}`)
	})
	prueba("propósito sin consentimiento", "error", "UOS-E-017e", func(b *bola) { b.man["purpose_of_use"] = "research" })
	prueba("registro revisado", "valid", "", func(b *bola) { b.conCT(nil) })
	prueba("registro provisional", "warning", "UOS-W-016", func(b *bola) {
		b.conCT(func(r map[string]any) { r["operator"] = "auto:x"; r["verified_by"] = nil })
	})
	prueba("registro con escala", "error", "UOS-E-015", func(b *bola) {
		b.conCT(func(r map[string]any) { r["transform_4x4_row_major"].([]any)[0] = 1.2 })
	})
	prueba("marco suelto", "error", "UOS-E-015", func(b *bola) { b.conCT(nil); b.man["registrations"] = []any{} })
	prueba("extensión ajena", "warning", "UOS-W-019", func(b *bola) {
		b.man["extensions"].(map[string]any)["acme_x"] = map[string]any{"name": "acme_x", "version": "1"}
		b.man["extensions_used"] = append(b.man["extensions_used"].([]any), "acme_x")
	})
	prueba("localizador", "warning", "UOS-W-017o", func(b *bola) {
		b.asset("asset.ios")["locators"] = []any{map[string]any{"kind": "url", "value": "u", "identifying": false}}
	})
	prueba("localizador que identifica", "error", "UOS-E-017o", func(b *bola) {
		b.asset("asset.ios")["locators"] = []any{map[string]any{"kind": "url", "value": "u", "identifying": true}}
	})
	prueba("campo sin limpiar la cara", "error", "UOS-E-017e", func(b *bola) { b.campo() })
	prueba("pulgadas", "error", "UOS-E-020", func(b *bola) { b.man["canonical_frame"].(map[string]any)["units"] = "in" })
	prueba("ficha", "error", "UOS-E-017p", func(b *bola) { b.mete("asset.record", "document", rutaFicha, 1, []any{}, []byte(`{}`)) })
}

func splat(opac, rot float32, atr string) []byte {
	j := `{"asset":{"version":"2.0"},"scenes":[{"nodes":[0]}],"nodes":[{"mesh":0}],"meshes":[{"primitives":[{"mode":0,"attributes":{"POSITION":0,
"KHR_gaussian_splatting:ROTATION":1,"KHR_gaussian_splatting:SCALE":0,"KHR_gaussian_splatting:OPACITY":2,"KHR_gaussian_splatting:SH_DEGREE_0_COEF_0":0` + atr + `},
"extensions":{"KHR_gaussian_splatting":{"kernel":"ellipse","colorSpace":"srgb_rec709_display"}}}]}],
"accessors":[{"bufferView":0,"componentType":5126,"count":1,"type":"VEC3"},{"bufferView":1,"componentType":5126,"count":1,"type":"VEC4"},{"bufferView":2,"componentType":5126,"count":1,"type":"SCALAR"}],
"bufferViews":[{"buffer":0,"byteLength":12},{"buffer":0,"byteOffset":12,"byteLength":16},{"buffer":0,"byteOffset":28,"byteLength":4}],"buffers":[{"byteLength":32}]}`
	return glbDe(j, f32(.1, .2, .3, 0, 0, 0, rot, opac))
}

const clar = `{"jurisdiction":"EU","regime":"MDR","status":"investigational"}`

func (b *bola) derivado(id, kind, uri string, d []byte, meta string) {
	for _, x := range []map[string]any{b.mete(id, kind, uri, 3, []any{"asset.scene"}, d), b.mete(id+"_meta", "document", uri+".meta.json", 3, []any{}, []byte(meta))} {
		var k any
		json.Unmarshal([]byte(clar), &k)
		x["regulatory"].(map[string]any)["clearances"] = []any{k}
	}
	b.asset(id)["sidecar_uri"] = uri + ".meta.json"
}

func TestCapas(t *testing.T) {
	mira := func(nombre, veredicto, codigo string, rompe func(b *bola)) {
		b := nueva(t)
		rompe(b)
		i := valida1(b.bytes()).informe()
		hay := codigo == ""
		for _, h := range i.Findings {
			hay = hay || strings.HasPrefix(h.Message, codigo+":")
		}
		if i.Verdict != veredicto || !hay {
			j, _ := json.MarshalIndent(i, "", " ")
			t.Errorf("%s: se esperaba %s con %s\n%s", nombre, veredicto, codigo, j)
		}
	}
	apa := func(d []byte, mas string) func(b *bola) {
		return func(b *bola) {
			b.derivado("asset.app", "mesh_gs_scene", "derived/appearance.glb", d, `{"measured":false,"profile":"uos-gs-appearance/1.0","model":{"name":"m"},"source_assets":["asset.scene"],"encoding":{"format":"glTF"},"columns":[]`+mas+`}`)
		}
	}
	mira("apariencia", "valid", "", apa(splat(1, 1, ""), `,"color_gain":1.3`))
	mira("opacidad", "error", "UOS-E-017i", apa(splat(1.5, 1, ""), ""))
	mira("cuaternión", "error", "UOS-E-017i", apa(splat(1, 2, ""), ""))
	mira("grado 1 a medias", "error", "UOS-E-017i", apa(splat(1, 1, `,"KHR_gaussian_splatting:SH_DEGREE_1_COEF_0":0`), ""))
	mira("color_gain", "error", "UOS-E-017t", apa(splat(1, 1, ""), `,"color_gain":0`))
	mira("densidad sin columna", "error", "UOS-E-017t", apa(splat(1, 1, ""), `,"density":{"reading":"sum"}`))
	mira("columna medida", "warning", "UOS-W-017u", func(b *bola) {
		b.derivado("asset.app", "mesh_gs_scene", "derived/appearance.glb", splat(1, 1, ""), `{"measured":false,"profile":"uos-gs-appearance/1.0","model":{"name":"m"},"source_assets":["asset.scene"],"encoding":{"format":"glTF"},"columns":[{"name":"x","measured":true}]}`)
	})
	seg := func(d []byte, enc, mas string) func(b *bola) {
		return func(b *bola) {
			b.derivado("asset.seg", "derived_seg", "derived/seg_teeth.bin", d, `{"model":{"name":"m"},"source_assets":["asset.scene"],"encoding":{`+enc+`}`+mas+`}`)
		}
	}
	bien := []byte{11, 0, 0, 0, 17, 0}
	mira("etiquetas", "valid", "", seg(bien, `"dtype":"int16-le","count":3`, ""))
	mira("diente 19", "error", "UOS-E-017j", seg([]byte{11, 0, 0, 0, 19, 0}, `"dtype":"int16-le","count":3`, ""))
	mira("de menos", "error", "UOS-E-017j", seg(bien[:4], `"dtype":"int16-le","count":2`, ""))
	mira("otro tipo", "error", "UOS-E-017j", seg(bien, `"dtype":"uint8","count":6`, ""))
	corr := `,"model_output":"changed","corrections":{"%d":{"by":"dentist","date":"2026-11-04","source":"curvas","vertices_changed":%n}}`
	pone := func(d, n string) string { return strings.NewReplacer("%d", d, "%n", n).Replace(corr) }
	mira("borde corregido", "valid", "", seg(bien, `"dtype":"int16-le","count":3`, pone("17", "2")))
	mira("diente que no viaja", "error", "UOS-E-017s", seg(bien, `"dtype":"int16-le","count":3`, pone("16", "2")))
	mira("demasiados vértices", "error", "UOS-E-017s", seg(bien, `"dtype":"int16-le","count":3`, pone("17", "4")))
	mira("sin sidecar", "error", "UOS-E-017f", func(b *bola) { b.mete("asset.seg", "derived_seg", "derived/seg_teeth.bin", 3, []any{}, bien) })
	vistas := func(v string) func(b *bola) {
		return func(b *bola) { b.sobra["views.json"] = []byte(`{"views":[` + v + `]}`) }
	}
	v := `{"id":"a","label":"a","visit":"v1","camera":{"position":[0,0,100],"target":[0,0,0],"up":[0,1,0],"fov":35},"mpr":null,"clip_planes":null}`
	mira("vistas", "valid", "", vistas(v))
	mira("vista repetida", "error", "UOS-E-013", vistas(v+","+v))
	mira("visita que no existe", "error", "UOS-E-013", vistas(strings.Replace(v, "v1", "v9", 1)))
	mira("corte sin volumen", "error", "UOS-E-017k", vistas(strings.Replace(v, `"clip_planes":null`, `"clip_planes":[]`, 1)))
	mira("up paralelo", "warning", "UOS-W-017k", vistas(strings.Replace(v, "[0,1,0]", "[0,0,1]", 1)))
	nodo := func(trasp bool) func(b *bola) {
		return func(b *bola) {
			b.campo()
			b.conCT(nil)
			b.man["deidentification"].(map[string]any)["options"] = []any{"CleanRecognizableVisualFeatures"}
			b.asset("asset.field")["frame"] = "frame.ct"
			m := mat{.99860, .01655, .05030, -3.5488, -.04080, -.36511, .93007, -62.7501, .03375, -.93082, -.36393, -22.7951, 0, 0, 0, 1}
			if trasp {
				m = m.traspuesta()
			}
			j, _ := json.Marshal(m)
			b.fich["scene/scene.glb"] = malla1(`,"children":[1]},{"extras":{"uos_gs_uri":"scene/field.ply","uos_descriptor_uri":"scene/field.gs.json"},"matrix":`+string(j), "")
		}
	}
	mira("nodo", "valid", "", nodo(true))
	mira("nodo por filas", "error", "UOS-E-017m", nodo(false))
	ficha := func(mas string) func(b *bola) {
		return func(b *bola) {
			cv, _ := json.Marshal(convenios)
			b.man["extensions"].(map[string]any)["uos_record"] = map[string]any{"name": "uos_record", "version": "1.0", "uri": rutaFicha}
			b.man["extensions_used"] = append(b.man["extensions_used"].([]any), "uos_record")
			b.mete("asset.record", "document", rutaFicha, 1, []any{}, []byte(`{"schema":"uos-record/1.0","conventions":`+string(cv)+`,"entries":[
{"id":"42acb648-0000-4000-8000-000000000001","field":"shade","target":{"tooth":"16","order":1},"status":"known","value":"A2","scale":"VITA classical","observed":"2026-12-28","author":"dentist"},
{"id":"42acb648-0000-4000-8000-000000000002","field":"allergy","status":"absent","observed":"2026-12-28","author":"dentist"}`+mas+`]}`))
		}
	}
	e := func(x string) string { return `,{"id":"42acb648-0000-4000-8000-000000000003",` + x + `}` }
	mira("la ficha del ejemplo", "valid", "", ficha(""))
	mira("alergia y ninguna", "error", "UOS-E-017p", ficha(e(`"field":"allergy","target":{"item":2},"status":"known","value":"latex","reviewed":true`)))
	mira("lo mismo dos veces", "error", "UOS-E-017p", ficha(e(`"field":"shade","target":{"tooth":"16","order":1},"status":"unknown"`)))
	mira("sin unidad", "error", "UOS-E-017p", ficha(e(`"field":"overjet","status":"known","value":2`)))
	mira("con unidad", "valid", "", ficha(e(`"field":"overjet","status":"known","value":2,"unit":"mm"`)))
	mira("número de serie", "error", "UOS-E-017p", ficha(e(`"field":"implant_serial","target":{"tooth":"16"},"status":"known","value":"x1","reviewed":true`)))
	mira("texto sin revisar", "warning", "UOS-W-017p", ficha(e(`"field":"visit_reason","status":"known","value":"dolor","reviewed":false`)))
	mira("sin nadie que mire la encía de arriba", "valid", "", ficha(e(`"field":"probing_depth","target":{"arch":"upper"},"status":"not_asked"`)))
	mira("escala que no está", "valid", "", ficha(e(`"field":"mobility","target":{"tooth":"16"},"status":"known","value":"2","scale":"Nyman","reviewed":true`)))
}

func (b *bola) campo() {
	h := "ply\nformat binary_little_endian 1.0\nelement vertex 1\nproperty float x\nproperty float y\nproperty float z\nproperty float density\nend_header\n"
	b.mete("asset.field", "mesh_gs_scene", "scene/field.ply", 2, []any{"asset.ios"}, append([]byte(h), f32(1, 2, 3, .5)...))["sidecar_uri"] = "scene/field.gs.json"
	b.mete("asset.field_desc", "document", "scene/field.gs.json", 2, []any{"asset.ios"}, []byte(`{"measured":true,"profile":"uos-twin/1.0","density":{"reading":"sample","grey_range":[300,2000]},"columns":[{"name":"density"}]}`))
}

func TestPiezas(t *testing.T) {
	for _, s := range []string{"22298006", "91936005"} { // dos identificadores de SNOMED CT que existen
		if !verhoeff(s) || verhoeff(s[:len(s)-1]+string('0'+(s[len(s)-1]-'0'+1)%10)) {
			t.Error("Verhoeff", s)
		}
	}
	for s, w := range map[string]bool{"icd10es|K02.51": true, "icd10es|0CDWXZ0": true, "icd10es|GARCIAS": false, "icd10es|2026|K02.51": true, "hl7|M": false, "atc|N02BE01": true} {
		if codigoBueno(s) != w {
			t.Error(s)
		}
	}
	m := mat{0, -1, 0, 5, 1, 0, 0, 6, 0, 0, 1, 7, 0, 0, 0, 1}
	if d := m.por(m.inversa()).distancia(identidad); d > 1e-12 {
		t.Error("inversa", d)
	}
	r := rotacion(math.Sqrt2/2, 0, 0, math.Sqrt2/2) // 90 grados alrededor de z
	if math.Abs(r[1]+1) > 1e-12 || math.Abs(r[3]-1) > 1e-12 {
		t.Error("cuaternión", r)
	}
	if len(campos) != 173 || len(convenios) != 4 {
		t.Error("tablas", len(campos), len(convenios))
	}
	// La suma de las gaussianas de una rejilla con σ de medio vóxel da 1,97 veces su densidad (§5.6).
	s := 0.0
	for x := -6; x <= 6; x++ {
		for y := -6; y <= 6; y++ {
			for z := -6; z <= 6; z++ {
				s += math.Exp(-float64(x*x+y*y+z*z) / (2 * .25))
			}
		}
	}
	t.Logf("suma en una rejilla: %.4f en un centro", s)
}

// Lo que ninguno de los 22 casos toca.
func TestLoQueNoSaleEnLosCasos(t *testing.T) {
	mira := func(nombre, veredicto, codigo string, rompe func(b *bola)) *caso {
		b := nueva(t)
		rompe(b)
		c := valida1(b.bytes())
		i := c.informe()
		hay := codigo == ""
		for _, h := range i.Findings {
			hay = hay || strings.HasPrefix(h.Message, codigo+":")
		}
		if i.Verdict != veredicto || !hay {
			j, _ := json.MarshalIndent(i, "", " ")
			t.Errorf("%s: se esperaba %s con %s\n%s", nombre, veredicto, codigo, j)
		}
		return c
	}
	dos := func(mueve float64) func(b *bola) {
		return func(b *bola) {
			b.conCT(nil)
			r := b.man["registrations"].([]any)[0].(map[string]any)
			o := map[string]any{}
			for k, v := range r {
				o[k] = v
			}
			m := append([]any(nil), r["transform_4x4_row_major"].([]any)...)
			m[3] = m[3].(float64) + mueve
			o["id"], o["transform_4x4_row_major"] = "reg.b", m
			b.man["registrations"] = []any{r, o}
		}
	}
	mira("dos caminos iguales", "valid", "", dos(0))
	mira("dos caminos que discrepan", "warning", "UOS-W-015b", dos(.5))
	vol := func(anat string) func(b *bola) {
		return func(b *bola) {
			b.conCT(nil)
			b.man["frames"].([]any)[0].(map[string]any)["anatomical"] = anat
			a := b.mete("asset.ct", "volume", "volume/ct/", 1, []any{}, nil)
			delete(b.fich, "volume/ct/")
			b.fich["volume/ct/1.dcm"] = []byte("corte")
			b.fich["volume/ct.volume.json"] = []byte(`{"frame":"frame.ct","dicom_frame_of_reference_uid":"1.2.3"}`)
			p := []any{map[string]any{"name": "1.dcm", "sha256": huella([]byte("corte")), "bytes": 5}}
			var g []any
			j, _ := json.Marshal(p)
			json.Unmarshal(j, &g)
			a["parts"], a["sha256"], a["bytes"] = p, digestPartes(g), 5
			a["frame"], a["sidecar_uri"] = "frame.ct", "volume/ct.volume.json"
			b.man["deidentification"].(map[string]any)["applied_to"] = []any{"asset.ct"}
		}
	}
	mira("volumen", "valid", "", vol("LPS"))
	mira("volumen sin LPS", "error", "UOS-E-017q", vol("device"))
	viejo := func(ver string) func(b *bola) {
		return func(b *bola) {
			b.man["uos_version"] = ver
			e := b.man["extensions"].(map[string]any)
			x := e["uos_clinical"].(map[string]any)
			x["name"], x["schema_id"] = "histora_clinical", "histora-clinical/2.0"
			delete(e, "uos_clinical")
			e["histora_clinical"] = x
			b.man["extensions_used"] = []any{"histora_clinical", "uos_fidelity_provenance", "uos_reversible"}
		}
	}
	mira("nombres de la 0.3", "warning", "UOS-W-004", viejo("0.3"))
	mira("esos nombres en la 0.4 son de otro", "warning", "UOS-W-019", viejo("0.4"))
	c := mira("extensión exigida que no se conoce", "warning", "UOS-W-019", func(b *bola) {
		b.man["extensions"].(map[string]any)["acme_x"] = map[string]any{"name": "acme_x", "version": "1"}
		b.man["extensions_used"] = append(b.man["extensions_used"].([]any), "acme_x")
		b.man["extensions_required"] = []any{"acme_x"}
	})
	if c.rehusa == "" {
		t.Error("debería negarse a leer")
	}
	mira("pérdida heredada que falta", "error", "UOS-E-020", func(b *bola) {
		b.fich["metadata/fidelity-provenance.json"] = []byte(`{"assets":{"asset.scene":{"origin":"computed","sources":["asset.ios"],"source_status":"resolved"},
"asset.ios":{"origin":"acquired","source_status":"not_applicable","introduced_losses":[{"id":"p","origin_asset":"asset.ios","kind":"compression","method":"m"}]}}}`)
	})
}
