"""Saca las tablas del apéndice D de la norma. Se ejecuta desde esta carpeta: python3 extrae.py"""
import re
src=open('../../norma/norma.tex',encoding='utf-8').read()
out='.'
def bloque(n):
    a=src.index('% generado: '+n); b=src.index('% /generado: '+n); return src[a:b]
def limpia(s):
    s=s.replace('\\allowbreak{}','').replace('\\%','%')
    s=re.sub(r'\\code\{((?:[^{}]|\\\{|\\\})*)\}',lambda m:'`'+m.group(1).replace('\\_','_')+'`',s)
    return s.replace('\\_','_').strip()
def filas(n):
    b=bloque(n); b=b[b.index('\\endhead')+8:b.index('\\bottomrule')]
    for l in b.split('\\\\\n'):
        l='\n'.join(x for x in l.strip().split('\n') if 'multicolumn' not in x).strip()
        if not l: continue
        yield [limpia(c) for c in l.split(' & ')]
with open(out+'/campos.tsv','w',encoding='utf-8') as f:
    for r in filas('ficha-campos'):
        assert len(r)==4,r
        r[0]=r[0].strip('`'); f.write('\t'.join(r)+'\n')
with open(out+'/escalas.tsv','w',encoding='utf-8') as f:
    for r in filas('ficha-escalas'):
        assert len(r)==2,r
        f.write(r[0].replace('`','')+'\t'+' '.join(re.findall(r'`([^`]+)`',r[1]))+'\n')
with open(out+'/convenios.tsv','w',encoding='utf-8') as f:
    for r in filas('ficha-convenios'):
        f.write(r[0].strip('`')+'\t'+r[1]+'\n')
