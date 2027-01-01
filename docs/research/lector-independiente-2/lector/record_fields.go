package main

import (
	"os"
	"strings"
)

type recordFieldSpec struct {
	TargetOptions [][]string
	Repeats       bool
	ValueRule     string
	Choices       []string
}

func loadRecordFields() map[string]recordFieldSpec {
	data, err := os.ReadFile("norma/norma.tex")
	if err != nil {
		return map[string]recordFieldSpec{}
	}
	lines := strings.Split(string(data), "\n")
	inside := false
	fields := map[string]recordFieldSpec{}
	for _, line := range lines {
		if strings.Contains(line, `\subsection{Fields}`) {
			inside = true
			continue
		}
		if inside && strings.Contains(line, `% /generado: ficha-campos`) {
			break
		}
		if !inside || !strings.HasPrefix(strings.TrimSpace(line), `\code{`) {
			continue
		}
		cells := strings.Split(line, "&")
		if len(cells) < 3 {
			continue
		}
		field := strings.TrimSpace(strings.TrimSuffix(strings.TrimPrefix(strings.TrimSpace(cells[0]), `\code{`), `}`))
		field = strings.ReplaceAll(field, `\allowbreak{}`, "")
		field = strings.ReplaceAll(field, `\_`, "_")
		if field == "" {
			continue
		}
		target := plainLatex(cells[1])
		valueRule := plainLatex(cells[2])
		choices := []string{}
		for _, rawChoice := range latexCodeValues(cells[2]) {
			choice := strings.ReplaceAll(rawChoice, `\allowbreak{}`, "")
			choice = strings.ReplaceAll(choice, `\_`, "_")
			choice = strings.ReplaceAll(choice, `\%`, "%")
			choice = strings.TrimSpace(choice)
			if choice != "" {
				choices = append(choices, choice)
			}
		}
		repeats := strings.Contains(target, "; repeats")
		target = strings.TrimSpace(strings.TrimSuffix(target, "; repeats"))
		options := [][]string{}
		for _, option := range strings.Split(target, " or ") {
			option = strings.TrimSpace(option)
			if option == "case" || option == "" {
				options = append(options, []string{})
				continue
			}
			parts := strings.Split(option, "+")
			keys := make([]string, 0, len(parts))
			for _, part := range parts {
				part = strings.TrimSpace(part)
				if part != "" {
					keys = append(keys, part)
				}
			}
			options = append(options, keys)
		}
		fields[field] = recordFieldSpec{TargetOptions: options, Repeats: repeats, ValueRule: valueRule, Choices: choices}
	}
	return fields
}

func latexCodeValues(s string) []string {
	const marker = `\code{`
	values := []string{}
	for offset := 0; ; {
		rel := strings.Index(s[offset:], marker)
		if rel < 0 {
			break
		}
		start := offset + rel + len(marker)
		depth, end := 1, start
		for ; end < len(s); end++ {
			switch s[end] {
			case '{':
				depth++
			case '}':
				depth--
				if depth == 0 {
					values = append(values, s[start:end])
					end++
					offset = end
					goto next
				}
			}
		}
		break
	next:
	}
	return values
}

func plainLatex(s string) string {
	s = strings.ReplaceAll(s, `\allowbreak{}`, "")
	s = strings.ReplaceAll(s, `\code{`, "")
	s = strings.ReplaceAll(s, `\_`, "_")
	s = strings.ReplaceAll(s, `\%`, "%")
	s = strings.ReplaceAll(s, `\textbf{`, "")
	s = strings.ReplaceAll(s, `\emph{`, "")
	s = strings.ReplaceAll(s, `\url{`, "")
	s = strings.ReplaceAll(s, "}", "")
	s = strings.ReplaceAll(s, `\`, "")
	s = strings.TrimSpace(strings.TrimSuffix(s, "\\"))
	s = strings.Join(strings.Fields(s), " ")
	return s
}
