package main

import (
	"archive/zip"
	"encoding/binary"
	"math"
	"strconv"
	"strings"
)

func runRead(file string) (Reading, error) {
	z, e := openZIP(file)
	if e != nil {
		return Reading{}, e
	}
	defer z.Close()
	files := map[string]*zip.File{}
	for _, f := range z.File {
		files[f.Name] = f
	}
	read := func(n string) []byte {
		f := files[n]
		if f == nil {
			return nil
		}
		r, e := f.Open()
		if e != nil {
			return nil
		}
		defer r.Close()
		b, _ := readFull(r)
		return b
	}
	parsedManifest, e := parseJSON(read("manifest.json"))
	if e != nil {
		return Reading{}, e
	}
	m := obj(parsedManifest)
	out := Reading{}
	field, fit, frameID := "", "", ""
	for _, x := range arr(m["assets"]) {
		a := obj(x)
		u := str(a["uri"])
		if u == "scene/field.ply" {
			field = u
			frameID = str(a["frame"])
		}
		if strings.HasSuffix(u, "field_fit.ply") {
			fit = u
		}
	}
	if field != "" {
		p, e := parsePLY(read(field))
		if e == nil && len(p.Rows) > 680 {
			row := p.Rows[680]
			ptLocal := [3]float64{row["x"], row["y"], row["z"]}
			cf := str(obj(m["canonical_frame"])["id"])
			desc := findDescriptor(m, files, field, read)
			if mode := densityMode(desc); mode != "" {
				rho := row["density"]
				if mode == "sum" {
					rho = sumAt(p, ptLocal)
				}
				out.Field = toGrey(rho, desc, p)
			}
			ptCanonical, centerOK := ptLocal, false
			if t, ok := transformFromManifest(m, frameID, cf); ok {
				ptCanonical = transformPoint(t, ptLocal)
				out.Center = []float64{ptCanonical[0], ptCanonical[1], ptCanonical[2]}
				centerOK = true
			}
			if fit != "" && centerOK {
				pf, pe := parsePLY(read(fit))
				if pe == nil {
					fitFrame := frameForPath(m, fit)
					if t, ok := transformFromManifest(m, fitFrame, cf); ok {
						qLocal := transformPoint(invert(t), ptCanonical)
						d := findDescriptor(m, files, fit, read)
						if mode := densityMode(d); mode != "" {
							rhoFit := sumAt(pf, qLocal)
							if mode == "sample" {
								if idx := nearest(pf, qLocal); idx >= 0 {
									rhoFit = pf.Rows[idx]["density"]
								} else {
									rhoFit = math.NaN()
								}
							}
							if !math.IsNaN(rhoFit) {
								out.Fit = toGrey(rhoFit, d, pf)
							}
						}
					}
				}
			}
		}
	}
	if c, ok := readAppearance44(m, files, read); ok {
		out.Color = c
	}
	return out, nil
}
func frameForPath(m map[string]any, p string) string {
	for _, x := range arr(m["assets"]) {
		a := obj(x)
		if str(a["uri"]) == p {
			return str(a["frame"])
		}
	}
	return ""
}
func findDescriptor(m map[string]any, files map[string]*zip.File, p string, read func(string) []byte) map[string]any {
	for _, x := range arr(m["assets"]) {
		a := obj(x)
		if str(a["uri"]) == p {
			if su := str(a["sidecar_uri"]); su != "" {
				v, _ := parseJSON(read(su))
				return obj(v)
			}
		}
	}
	if files["scene/scene.glb"] != nil {
		if g, err := parseGLB(read("scene/scene.glb")); err == nil {
			for _, node := range arr(g.Doc["nodes"]) {
				extra := obj(obj(node)["extras"])
				if str(extra["uos_gs_uri"]) == p {
					if uri := str(extra["uos_descriptor_uri"]); uri != "" {
						v, _ := parseJSON(read(uri))
						return obj(v)
					}
				}
			}
		}
	}
	return map[string]any{}
}
func densityMode(d map[string]any) string {
	if mode := str(obj(d["density"])["reading"]); mode == "sample" || mode == "sum" {
		return mode
	}
	if d["density"] != nil {
		return ""
	}
	switch str(d["profile"]) {
	case "uos-twin/1.0":
		return "sample"
	case "uos-twin-fitted/1.0":
		return "sum"
	default:
		return ""
	}
}
func toGrey(rho float64, d map[string]any, p Ply) any {
	var gr []any
	gr = arr(obj(d["density"])["grey_range"])
	if len(gr) != 2 && d["density"] == nil && (str(d["profile"]) == "uos-twin/1.0" || str(d["profile"]) == "uos-twin-fitted/1.0") {
		for _, c := range p.Comments {
			f := strings.Fields(c)
			if len(f) >= 3 && f[0] == "hu_range" {
				lo, e1 := strconvF(f[1])
				hi, e2 := strconvF(f[2])
				if e1 == nil && e2 == nil {
					return lo + rho*(hi-lo)
				}
			}
		}
		return nil
	} else if len(gr) != 2 {
		return nil
	}
	lo, hi := number(gr[0]), number(gr[1])
	return lo + rho*(hi-lo)
}
func strconvF(s string) (float64, error) { return strconv.ParseFloat(s, 64) }
func sumAt(p Ply, q [3]float64) float64 {
	sum := 0.
	for _, r := range p.Rows {
		sig := [3]float64{r["scale_0"], r["scale_1"], r["scale_2"]}
		if sig[0] <= 0 || sig[1] <= 0 || sig[2] <= 0 {
			continue
		}
		rot := [4]float64{r["rot_0"], r["rot_1"], r["rot_2"], r["rot_3"]}
		d := [3]float64{q[0] - r["x"], q[1] - r["y"], q[2] - r["z"]}
		loc := rotateConj(rot, d)
		m2 := loc[0]*loc[0]/(sig[0]*sig[0]) + loc[1]*loc[1]/(sig[1]*sig[1]) + loc[2]*loc[2]/(sig[2]*sig[2])
		sum += r["density"] * math.Exp(-m2/2)
	}
	return sum
}
func rotateConj(q [4]float64, v [3]float64) [3]float64 {
	w, x, y, z := q[0], -q[1], -q[2], -q[3]
	tx := 2 * (y*v[2] - z*v[1])
	ty := 2 * (z*v[0] - x*v[2])
	tz := 2 * (x*v[1] - y*v[0])
	return [3]float64{v[0] + w*tx + (y*tz - z*ty), v[1] + w*ty + (z*tx - x*tz), v[2] + w*tz + (x*ty - y*tx)}
}
func nearest(p Ply, q [3]float64) int {
	best := -1
	d0 := math.MaxFloat64
	for i, r := range p.Rows {
		d := (q[0]-r["x"])*(q[0]-r["x"]) + (q[1]-r["y"])*(q[1]-r["y"]) + (q[2]-r["z"])*(q[2]-r["z"])
		if d < d0 {
			d0 = d
			best = i
		}
	}
	return best
}
func readAppearance44(m map[string]any, files map[string]*zip.File, read func(string) []byte) ([]float64, bool) {
	assets := arr(m["assets"])
	for _, av := range assets {
		a := obj(av)
		uri := str(a["uri"])
		if !strings.HasSuffix(uri, "appearance.glb") {
			continue
		}
		b := read(uri)
		g, e := parseGLB(b)
		if e != nil {
			continue
		}
		appearanceID := str(a["id"])
		seg := ""
		for _, sv := range assets {
			sa := obj(sv)
			su := str(sa["uri"])
			if strings.HasPrefix(su, "derived/seg_gaussians.") && strings.HasSuffix(su, ".bin") {
				side := str(sa["sidecar_uri"])
				if side == "" {
					continue
				}
				sv0, _ := parseJSON(read(side))
				matches := false
				for _, source := range arr(obj(sv0)["source_assets"]) {
					if str(source) == appearanceID || str(source) == uri {
						matches = true
					}
				}
				if matches {
					seg = su
					break
				}
			}
		}
		if seg == "" {
			continue
		}
		codes := read(seg)
		var sums [3]float64
		weightSum := 0.
		gaussianOffset := 0
		for _, pr0 := range allPrims(g.Doc) {
			pr := obj(pr0)
			att := obj(pr["attributes"])
			primitiveCount := 0
			if positionIx, hasPosition := attrIndex(att["POSITION"]); hasPosition {
				if positions, pe := g.accessor(positionIx); pe == nil {
					primitiveCount = len(positions)
				}
			}
			baseIndex := gaussianOffset
			gaussianOffset += primitiveCount
			ix, ok := attrIndex(att["KHR_gaussian_splatting:SH_DEGREE_0_COEF_0"])
			opacityIx, hasOpacity := attrIndex(att["KHR_gaussian_splatting:OPACITY"])
			if !ok || !hasOpacity {
				continue
			}
			cols, e := g.accessor(ix)
			if e != nil {
				continue
			}
			opacity, e := g.accessor(opacityIx)
			if e != nil {
				continue
			}
			for i, row := range cols {
				segIndex := baseIndex + i
				if segIndex*2+2 > len(codes) || segIndex >= len(opacity) || int16(binary.LittleEndian.Uint16(codes[segIndex*2:])) != 44 || len(row) < 3 || len(opacity[segIndex]) == 0 {
					continue
				}
				weight := opacity[segIndex][0]
				if weight <= 0 {
					continue
				}
				for c := 0; c < 3; c++ {
					sums[c] += (row[c]*0.2820947917738781 + 0.5) * weight
				}
				weightSum += weight
			}
		}
		if weightSum == 0 {
			continue
		}
		gain := 1.
		desc := findDescriptor(m, files, uri, read)
		if desc["color_gain"] != nil {
			gain = number(desc["color_gain"])
		}
		colorSpace := "srgb_rec709_display"
		for _, pr0 := range allPrims(g.Doc) {
			ext := obj(obj(pr0)["extensions"])["KHR_gaussian_splatting"]
			if ext != nil && str(obj(ext)["colorSpace"]) != "" {
				colorSpace = str(obj(ext)["colorSpace"])
				break
			}
		}
		result := make([]float64, 3)
		for c := 0; c < 3; c++ {
			x := math.Max(0, math.Min(1, sums[c]/weightSum*gain))
			if colorSpace == "lin_rec709_display" {
				x = linearToSRGB(x)
			}
			result[c] = x
		}
		return result, true
	}
	return nil, false
}
func linearToSRGB(x float64) float64 {
	if x <= 0.0031308 {
		return 12.92 * x
	}
	return 1.055*math.Pow(x, 1/2.4) - 0.055
}
func transformFromManifest(m map[string]any, from, to string) (Mat, bool) {
	v := &Validator{m: m, frames: map[string]map[string]any{}, regs: []map[string]any{}, assets: map[string]map[string]any{}}
	for _, r := range arr(m["registrations"]) {
		v.regs = append(v.regs, obj(r))
	}
	for _, r := range arr(m["frames"]) {
		v.frames[str(obj(r)["id"])] = obj(r)
	}
	v.frames[str(obj(m["canonical_frame"])["id"])] = obj(m["canonical_frame"])
	return v.transform(from, to)
}
func invert(a Mat) Mat { return invRigid(a) }
func transformPoint(t Mat, p [3]float64) [3]float64 {
	return [3]float64{t[0]*p[0] + t[1]*p[1] + t[2]*p[2] + t[3], t[4]*p[0] + t[5]*p[1] + t[6]*p[2] + t[7], t[8]*p[0] + t[9]*p[1] + t[10]*p[2] + t[11]}
}
