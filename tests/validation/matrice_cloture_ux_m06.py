"""Lignes de MATRICE_CLOTURE_UX.md dérivées de REGISTRE_DEFAUTS_UX.md.

    python -X utf8 tests/validation/matrice_cloture_ux_m06.py docs/module_06/REGISTRE_DEFAUTS_UX.md <lignes.md>

Les lignes produites remplacent la section 2 de la matrice."""
import re
import sys

src, out = sys.argv[1], sys.argv[2]
rows, section, first_section = {}, "L00", {}
for ln in open(src, encoding="utf8"):
    h = re.match(r"#+ (.*)", ln)
    if h:
        t = h.group(1)
        m = re.search(r"\b(L\d\d(?:-[A-Z]+)?|L09-BIS|L10-BIS)\b", t)
        if m:
            section = m.group(1)
        continue
    m = re.match(r"\| (UX-\d+) \|(.*)\|\s*$", ln)
    if not m:
        continue
    cells = [c.strip() for c in re.split(r"(?<!\\)\|", m.group(2))]
    rows.setdefault(m.group(1), []).append((section, cells))
    first_section.setdefault(m.group(1), section)


def status_cell(cells):
    for c in cells:
        if re.match(r"\*{0,2}(résolu|ouvert|partiel|reporté|accepté|corrigé|obsolète)", c, re.I):
            return c
    return cells[-1]


def classify(s):
    head = re.sub(r"[*`]", "", s).lower()[:60]
    for key, lab in (("accepté sous réserve", "accepté sous réserve"), ("partiellement", "partiellement résolu"),
                     ("reporté", "reporté"), ("non vérifié", "non vérifié"), ("ouvert", "toujours ouvert"),
                     ("résolu", "résolu"), ("corrigé", "résolu"), ("obsolète", "résolu")):
        if head.startswith(key) or head.startswith("**" + key):
            return lab
    for key, lab in (("accepté sous réserve", "accepté sous réserve"), ("partiellement", "partiellement résolu"),
                     ("reporté", "reporté"), ("ouvert", "toujours ouvert"), ("résolu", "résolu")):
        if key in head:
            return lab
    return "non vérifié"


def prio(all_cells):
    for cells in all_cells:
        for c in cells:
            m = re.search(r"\*{0,2}\b(P[0-3])\b", c)
            if m:
                return m.group(1)
    return "—"


OWNER = {"UX-26": "propriétaire (PASSWORD-RESET, M02)", "UX-59": "propriétaire (lot M03 du cache dérivé)",
         "UX-101": "propriétaire (protocole V-PERF-01c)", "UX-117": "moteur du navigateur (aucune action Horizon)"}
lines = ["| ID | Description (courte) | Gravité | Origine | Commit | Test | Preuve | Statut | Réserve | Propriétaire |",
         "|---|---|---|---|---|---|---|---|---|---|"]
counts = {}
for uid in sorted(rows, key=lambda x: int(x[3:])):
    entries = rows[uid]
    allc = [c for _, c in entries]
    desc_src = next((c[1] for c in allc if len(c) > 2 and len(c[1]) > 30), allc[0][0])
    desc = re.sub(r"^\*{0,2}P[0-3]\*{0,2} — ", "", desc_src)
    desc = re.sub(r"\s+", " ", desc.replace("|", "/"))[:110].rstrip() + ("…" if len(desc) > 110 else "")
    st_text = status_cell(allc[-1])
    st = classify(st_text)
    counts[st] = counts.get(st, 0) + 1
    text = " ".join(" ".join(c) for c in allc)
    L11 = {"UX-116": "215d078", "UX-117": "8a49661", "UX-129": "d17bd4d", "UX-130": "126b8b3", "UX-131": "c0276bd",
           "UX-132": "8cec70e", "UX-133": "0b6e0a2"}
    commit = L11.get(uid) or ", ".join(dict.fromkeys(re.findall(r"`([0-9a-f]{7})`", text)))[:40] or "voir lot"
    tests = list(dict.fromkeys(re.findall(r"(test_[\w]+\.py|[\w]+\.test\.mjs|recette_[\w]+\.(?:mjs|py)|[\w]+_m06_[\w]+\.mjs)", text)))
    test = ", ".join(f"`{t}`" for t in tests[:2]) or ("recette du lot" if st == "résolu" else "—")
    proof = f"registre § {entries[-1][0]}"
    reserve = "—" if st == "résolu" else re.sub(r"[*|]", "", st_text)[:90].strip() + "…"
    owner = OWNER.get(uid, "—" if st == "résolu" else "propriétaire")
    grav = prio(allc) if prio(allc) != "—" else "non classée"
    lines.append(f"| {uid} | {desc} | {grav} | {first_section[uid]} | {commit} | {test} | {proof} | **{st}** | {reserve} | {owner} |")
open(out, "w", encoding="utf8", newline="\n").write("\n".join(lines) + "\n")
print(counts, len(rows))
for ln in lines[2:]:
    if "**résolu**" not in ln:
        print(ln[:200])
