import re, sys
D = sys.argv[1]
x = open(D + "/xrefs.tex", encoding="utf8").read()
m = open(D + "/main.tex", encoding="utf8").read()
s = open(D + "/supp.tex", encoding="utf8").read()
defM = set(re.findall(r"xr@def\{M\}\{([^}]+)\}", x)); defS = set(re.findall(r"xr@def\{S\}\{([^}]+)\}", x))
labM = set(re.findall(r"\\label\{([^}]+)\}", m)); labS = set(re.findall(r"\\label\{([^}]+)\}", s))
print("suppref used in main but undefined:", set(re.findall(r"\\suppref\{([^}]+)\}", m)) - defS)
print("suppref used in supp itself undefined:", set(re.findall(r"\\suppref\{([^}]+)\}", s)) - defS)
print("defS not labelled in supp:", defS - labS)
print("mainref used in supp but undefined:", set(re.findall(r"\\mainref\{([^}]+)\}", s)) - defM)
print("defM not labelled in main:", defM - labM)
def crefs(t):
    r = set()
    for a in re.findall(r"\\[cC]ref\{([^}]+)\}", t): r |= set(a.split(","))
    return r
print("main cref missing:", crefs(m) - labM)
print("supp cref missing:", crefs(s) - labS)
b = open(D + "/refs.bib", encoding="utf8").read(); keys = set(re.findall(r"@\w+\{([^,]+),", b))
cm = set()
for a in re.findall(r"\\cite\w*\{([^}]+)\}", m): cm |= set(k.strip() for k in a.split(","))
print("bib missing:", cm - keys)
for n, t in (("main", m), ("supp", s)):
    for env in set(re.findall(r"\\begin\{([^}]+)\}", t)):
        a = len(re.findall(r"\\begin\{" + re.escape(env) + r"\}", t)); c = len(re.findall(r"\\end\{" + re.escape(env) + r"\}", t))
        if a != c: print(n, "UNBALANCED", env, a, c)
    print(n, "brace balance", t.count("{") - t.count("}"), "(escaped braces counted; expect 0 unless \\{ used)")
    print(n, "dup labels:", [l for l in re.findall(r"\\label\{([^}]+)\}", t) if re.findall(r"\\label\{([^}]+)\}", t).count(l) > 1])
# figure files exist
import os
for n, t in (("main", m), ("supp", s)):
    for f in re.findall(r"\\(?:includegraphics|paperfig)(?:\[[^\]]*\])?\{([^}]+)\}", t):
        if not os.path.exists(D + "/figures/" + f): print(n, "MISSING FIG", f)
# source-order table numbers
for n, t in (("main", m), ("supp", s)):
    tabs = re.findall(r"\\begin\{table\*?\}.*?\\label\{([^}]+)\}", t, flags=re.S)
    figs = re.findall(r"\\begin\{figure\*?\}.*?\\label\{([^}]+)\}", t, flags=re.S)
    print(n, "tables:", {k: i + 1 for i, k in enumerate(tabs)})
    print(n, "figures:", {k: i + 1 for i, k in enumerate(figs)})
