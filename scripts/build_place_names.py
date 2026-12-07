"""State and district names in the dashboard's six regional languages, for the place search. Run on demand only.
Writes site/data/static/place_names.json; no model, simulation or result file is touched.

Names come from Wikidata labels (CC0): items that are an instance of "district of India" (Q1149652), and the
states and union territories of the lookup. Each dashboard district (site/data/model/lookup/*.json, UPAg spelling)
is matched to a Wikidata item by its English label or English alias, preferring an item located in the same state.
The UPAg spelling stays the identifier; the regional names and aliases are only used to find and label it. Trailing
words for "district" (जिला, ਜ਼ਿਲ੍ਹਾ, জেলা, జిల్లా, மாவட்டம், ଜିଲ୍ଲା ...) are removed from the labels. Districts with no
label in a language keep their English name there, and search still finds them by English or by transliteration.

    python scripts/build_place_names.py            # query Wikidata
    python scripts/build_place_names.py raw.json   # reuse a saved query result
"""
import collections, datetime as dt, json, os, re, sys, unicodedata, urllib.parse, urllib.request
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "site", "data", "static", "place_names.json")
LOOKUP = os.path.join(ROOT, "site", "data", "model", "lookup")
LANGS = ["hi", "pa", "bn", "te", "ta", "or"]
ENDPOINT = "https://query.wikidata.org/sparql"
UA = "harvest-resilience-place-names/1.0 (research dashboard)"
SUFFIX = re.compile(r"\s*(ज़िला|जिला|ज़िले|जनपद|ਜ਼ਿਲ੍ਹਾ|ਜ਼ਿਲਾ|ਜਿਲਾ|ਜਿਲ੍ਹਾ|ਜਿਲ਼੍ਹਾ|ਜ਼ਿਲ੍ਹੇ|জেলা|জিলা|జిల్లా|மாவட்டம்|ஜில்லா|ଜିଲ୍ଲା|ଜିଲା|ଜିଲ୍ଲ୍|ଜିଲ୍ଲ)\s*$")
EN_SUFFIX = re.compile(r"\s+(district|distt\.?)$", re.I)
# UPAg spellings with no English label or alias in Wikidata, and the Wikidata label they correspond to
MANUAL = {"The Nilgiris": "Nilgiris"}
# items not reached by the class queries, added by id
EXTRA_STATE_IDS = ["Q43433", "Q77997266"]   # Chandigarh; Dadra and Nagar Haveli and Daman and Diu
EXTRA_IDS = ["Q2126598"]   # Yanam district (Puducherry); Nagaon (Assam, Q42686) has no English label, so it stays English-only

def sparql(q):
    req = urllib.request.Request(ENDPOINT + "?" + urllib.parse.urlencode({"query": q}),
                                 headers={"Accept": "application/sparql-results+json", "User-Agent": UA})
    with urllib.request.urlopen(req, timeout=120) as r: return json.load(r)["results"]["bindings"]

def labels_query(where):
    opt = " ".join(f'OPTIONAL{{?x rdfs:label ?{l} FILTER(lang(?{l})="{l}")}}' for l in LANGS)
    return (f'SELECT ?x ?en {" ".join("?" + l for l in LANGS)} ?st ?stEn (GROUP_CONCAT(DISTINCT ?al; separator="|") AS ?als) '
            f'WHERE {{ {where} ?x rdfs:label ?en FILTER(lang(?en)="en") {opt} '
            f'OPTIONAL{{?x wdt:P131 ?st . ?st rdfs:label ?stEn FILTER(lang(?stEn)="en")}} '
            f'OPTIONAL{{?x skos:altLabel ?al FILTER(lang(?al) IN ("en",{",".join(chr(34) + l + chr(34) for l in LANGS)}))}} }} '
            f'GROUP BY ?x ?en {" ".join("?" + l for l in LANGS)} ?st ?stEn')

def key(s):
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", re.sub(r"^the\s+", "", EN_SUFFIX.sub("", s.strip())))

PREFIX = re.compile(r"^(ਜ਼ਿਲ੍ਹਾ|ਜਿਲ਼੍ਹਾ|ਜ਼ਿਲਾ|ਜਿਲ੍ਹਾ)\s+")

def clean(s):
    """Label without a trailing ", <state>" and without a leading or trailing word for "district"."""
    if not s: return None
    s = s.split(",")[0]
    s = re.sub(r"[\s\\/.:;A-Za-z]+$", "", s)           # stray trailing marks or Latin letters, as in "ଜିଲ୍ଲl"
    s = re.sub(r"\s*ଜିଲ୍ଲ\S*$", "", s)
    return SUFFIX.sub("", PREFIX.sub("", s.strip())).strip() or None

def item(r):
    g = lambda f: r.get(f, {}).get("value")
    als = [a for a in (g("als") or "").split("|") if a]
    return dict(id=g("x").rsplit("/", 1)[-1], en=g("en"), st=g("stEn") or "", names={l: clean(g(l)) for l in LANGS if clean(g(l))},
                en_alias=[EN_SUFFIX.sub("", a).strip() for a in als if re.search("[A-Za-z]", a)],
                alias=sorted({clean(a) for a in als if not re.search("[A-Za-z]", a)} - {None, ""}))

def main(raw=None):
    if raw:
        data = json.load(open(raw, encoding="utf-8")); rows_d, rows_s = data["districts"], data["states"]
    else:
        rows_d = sparql(labels_query("?x wdt:P31 wd:Q1149652 ."))
        rows_d += sparql(labels_query("VALUES ?x { " + " ".join("wd:" + i for i in EXTRA_IDS) + " }"))
        rows_s = sparql(labels_query("VALUES ?c { wd:Q12443800 wd:Q131541 wd:Q467745 } ?x wdt:P31 ?c ."))
        rows_s += sparql(labels_query("VALUES ?x { " + " ".join("wd:" + i for i in EXTRA_STATE_IDS) + " }"))
    idx = json.load(open(os.path.join(LOOKUP, "index.json"), encoding="utf-8"))
    ours = {s["state"]: sorted({d["district"] for d in json.load(open(os.path.join(LOOKUP, s["doc"] + ".json"), encoding="utf-8"))["districts"]})
            for s in idx["states"]}
    # merge rows of the same item (one row per located-in value)
    items = {}
    for r in rows_d:
        it = item(r); old = items.get(it["id"])
        if old: old["st"] = old["st"] + "|" + it["st"]
        else: items[it["id"]] = it
    by = collections.defaultdict(list)
    for it in items.values():
        for n in [it["en"], *it["en_alias"]]: by[key(n)].append(it)
    sitems = {}
    for r in rows_s:
        it = item(r); sitems.setdefault(key(it["en"]), it)
    out_s, out_d, unmatched = {}, {}, []
    for st in ours:
        si = sitems.get(key(st)) or next((v for v in sitems.values() if key(st) in {key(a) for a in v["en_alias"]}), None)
        out_s[st] = dict(wikidata=si["id"] if si else None, names=si["names"] if si else {},
                         alias=sorted(set((si["alias"] if si else []) + [a for a in (si["en_alias"] if si else []) if key(a) != key(st)])))
        for d in ours[st]:
            cands = by.get(key(MANUAL.get(d, d)), [])
            same = [c for c in cands if key(st) in {key(x) for x in c["st"].split("|")}]
            c = (same or cands or [None])[0]
            if c is None: unmatched.append(f"{st}|{d}"); out_d[f"{st}|{d}"] = dict(wikidata=None, names={}, alias=[]); continue
            out_d[f"{st}|{d}"] = dict(wikidata=c["id"], names=c["names"],
                                      alias=sorted(set(c["alias"] + [a for a in [c["en"], *c["en_alias"]] if key(a) != key(d)])))
    cover = {l: sum(1 for v in out_d.values() if l in v["names"]) for l in LANGS}
    res = dict(generated_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               source="Wikidata labels and aliases (CC0), query.wikidata.org; items of class district of India (Q1149652), "
                      "state of India (Q12443800, Q131541) and union territory of India (Q467745)",
               note=__doc__.split("\n\n")[0], languages=LANGS, district_label_coverage=cover, unmatched=unmatched,
               states=out_s, districts=out_d)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f: json.dump(res, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(out_s)} states, {len(out_d)} districts, unmatched {unmatched}; district labels per language {cover}")

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
