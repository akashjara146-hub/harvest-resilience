"""The place-search names (site/data/static/place_names.json, built by scripts/build_place_names.py).

Every state and district of the risk lookup must be searchable: each lookup district is either in the names file or listed
as unmatched (English-only), the keys keep the lookup's English spelling, and the regional names are in the right script."""
import json, os, re
ROOT = os.path.join(os.path.dirname(__file__), "..")
LK = os.path.join(ROOT, "site", "data", "model", "lookup")
PN = json.load(open(os.path.join(ROOT, "site", "data", "static", "place_names.json"), encoding="utf-8"))
SCRIPT = {"hi": "ऀ-ॿ", "pa": "਀-੿", "bn": "ঀ-৿", "te": "ఀ-౿", "ta": "஀-௿", "or": "଀-୿"}

def _lookup():
    idx = json.load(open(os.path.join(LK, "index.json"), encoding="utf-8"))
    out = {}
    for s in idx["states"]:
        doc = json.load(open(os.path.join(LK, s["doc"] + ".json"), encoding="utf-8"))
        out[s["state"]] = [d["district"] for d in doc["districts"]]
    return out

def test_every_lookup_place_is_covered():
    lk = _lookup()
    assert set(PN["states"]) == set(lk)
    keys = {f"{s}|{d}" for s, ds in lk.items() for d in ds}
    assert set(PN["districts"]) == keys
    for k in PN["unmatched"]: assert PN["districts"][k]["names"] == {}, k   # English-only, still searchable
    assert len(PN["unmatched"]) <= 5

def test_names_are_in_their_own_script():
    for kind in ("states", "districts"):
        for k, e in PN[kind].items():
            assert set(e["names"]) <= set(SCRIPT), k
            for lang, name in e["names"].items():
                assert name.strip() == name and name, (k, lang)
                assert re.fullmatch(rf"[{SCRIPT[lang]}\s\d\-–.'()&‌‍]+", name), (k, lang, name)

def test_label_coverage_matches_file():
    for lang in SCRIPT:
        n = sum(lang in e["names"] for e in PN["districts"].values())
        assert n == PN["district_label_coverage"][lang]
        assert n >= 300, lang
