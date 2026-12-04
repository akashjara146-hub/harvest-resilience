"""Build the dashboard's district and state outlines (run once on a PC; the outputs are committed).

Sources (download the shapefiles into one folder and pass it as --src):
  Districts: DataMeet, Census 2011 districts (Districts/Census_2011/2011_Dist.*), CC BY 2.5 India
  States:    DataMeet, States/Admin2.*, CC BY 4.0
  https://github.com/datameet/maps

What it does: simplifies the outlines (about 1-2 km), rounds coordinates to 3 decimals, and names each
district polygon with the UPAg state and district it matches, so the map can colour it by the model's risk.
Matching is by name within the same state (2011 Andhra Pradesh also covers today's Telangana, 2011 Jammu &
Kashmir also covers Ladakh). Districts created after 2011 have no outline of their own; they are listed in the
output's "unmatched_upag" so the page can say how many are missing.

Needs: pip install pyshp shapely
Usage: python scripts/build_boundaries.py --src <folder with 2011_Dist.* and Admin2.*>
"""
import argparse, difflib, glob, json, os, re, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

STATE_ALIAS = {   # 2011 shapefile state -> UPAg state(s) it may contain today
    "andhra pradesh": ["Andhra Pradesh", "Telangana"],
    "jammu & kashmir": ["Jammu And Kashmir", "Ladakh"],
    "dadara & nagar havelli": ["The Dadra And Nagar Haveli And Daman And Diu"],
    "daman & diu": ["The Dadra And Nagar Haveli And Daman And Diu"],
}

RENAMED = {   # 2011 outline name -> today's UPAg name (renames and spelling changes only, same area)
    "Ahmadnagar": "Ahilyanagar", "Allahabad": "Prayagraj", "Anantapur": "Ananthapuramu", "Anugul": "Anugola",
    "Aurangabad|Maharashtra": "Chhatrapati Sambhajinagar", "Bangalore Rural": "Bengaluru Rural",
    "Bangalore": "Bengaluru Urban", "Bargarh": "Baragada", "Bauda": "Boudh", "Belgaum": "Belagavi",
    "Bellary": "Ballari", "Bid": "Beed", "Bijapur|Karnataka": "Vijayapura", "Y.s.r.": "Y.S.R. Kadapa",
    "Cuttack": "Kataka", "Debagarh": "Debagada", "Dhaulpur": "Dholpur", "Dohad": "Dahod",
    "East Nimar": "Khandwa (East Nimar)", "West Nimar": "Khargone (West Nimar)", "Faizabad": "Ayodhya",
    "Garhwal": "Pauri Garhwal", "Gulbarga": "Kalaburagi", "Gurgaon": "Gurugram", "Haora": "Howrah",
    "Mahamaya Nagar": "Hathras", "Hoshangabad": "Narmadapuram", "Hugli": "Hooghly",
    "Jyotiba Phule Nagar": "Amroha", "Kamrup Metropolitan": "Kamrup Metro", "Kansiram Nagar": "Kasganj",
    "Karimganj": "Sribhumi", "Koch Bihar": "Cooch Behar", "Koriya": "Korea", "Mewat": "Nuh",
    "Muktsar": "Sri Muktsar Sahib", "Mysore": "Mysuru", "Nayagarh": "Nayagada", "Osmanabad": "Dharashiv",
    "Pashchimi Singhbhum": "West Singhbhum", "Purbi Singhbhum": "East Singhbum", "Punch": "Poonch",
    "Raigarh|Maharashtra": "Raigad", "Sahibzada Ajit Singh Nagar": "S.A.S Nagar", "Saiha": "Siaha",
    "Sant Ravi Das Nagar(bhadohi)": "Bhadohi", "Saran (chhapra)": "Saran", "Shupiyan": "Shopian",
    "Sundargarh": "Sundaragada", "The Dangs": "Dangs",
}

def norm(s):
    s = str(s).lower().replace("&", "and")
    return re.sub(r"[^a-z]", "", s)

def simplify(shp, tol):
    from shapely.geometry import mapping, shape
    g = shape(shp.__geo_interface__).buffer(0).simplify(tol, preserve_topology=True)
    if g.is_empty: return None
    m = mapping(g)
    def rnd(c):
        return [rnd(x) for x in c] if isinstance(c[0], (list, tuple)) else [round(c[0], 3), round(c[1], 3)]
    m["coordinates"] = rnd(m["coordinates"])
    return {"type": m["type"], "coordinates": m["coordinates"]}

def upag_districts():
    from agri_scm import ml
    cfg = json.load(open(os.path.join(ROOT, "config.json")))["india"]
    files = [f for pat in cfg["files"] for f in glob.glob(os.path.join(ROOT, pat))]
    df = ml.load_panel(files, cfg["columns"])
    return sorted({(r.state, r.district) for r in df[["state", "district"]].drop_duplicates().itertuples()})

def main():
    import shapefile
    ap = argparse.ArgumentParser(); ap.add_argument("--src", required=True)
    ap.add_argument("--tol", type=float, default=0.012, help="simplification tolerance, degrees")
    a = ap.parse_args()
    U = upag_districts(); states_u = sorted({s for s, _ in U})
    by_state = {}
    for s, d in U: by_state.setdefault(s, []).append(d)

    def ustates(s11):
        k = s11.lower().strip()
        if k in STATE_ALIAS: return STATE_ALIAS[k]
        m = difflib.get_close_matches(norm(s11), {norm(s): s for s in states_u}.keys(), n=1, cutoff=0.7)
        return [{norm(s): s for s in states_u}[m[0]]] if m else []

    r = shapefile.Reader(os.path.join(a.src, "2011_Dist"))
    polys = [(rec["DISTRICT"], rec["ST_NM"], sh) for rec, sh in zip(r.records(), r.shapes())]
    # candidate pairs (score, polygon index, UPAg key); greedy one-to-one, best scores first
    cands = []
    for k, (d11, s11, _) in enumerate(polys):
        ren = RENAMED.get(f"{d11}|{s11}", RENAMED.get(d11))
        for s in ustates(s11):
            for d in by_state.get(s, []):
                sc = 1.0 if norm(d) == norm(d11) or (ren and norm(d) == norm(ren)) else difflib.SequenceMatcher(None, norm(d), norm(d11)).ratio()
                if sc >= 0.82: cands.append((sc, k, (s, d)))
    cands.sort(key=lambda x: -x[0]); used_p, used_u, match = set(), set(), {}
    for sc, k, u in cands:
        if k in used_p or u in used_u: continue
        used_p.add(k); used_u.add(u); match[k] = u
    feats = []
    for k, (d11, s11, sh) in enumerate(polys):
        g = simplify(sh, a.tol)
        if g is None: continue
        props = {"s": match[k][0], "d": match[k][1]} if k in match else {"n": d11, "s11": s11}
        feats.append({"type": "Feature", "properties": props, "geometry": g})
    unmatched = sorted(f"{d}, {s}" for s, d in U if (s, d) not in used_u)
    out = {"type": "FeatureCollection", "features": feats,
           "source": "DataMeet India, Census 2011 districts (CC BY 2.5 India), simplified", "n_upag": len(U),
           "n_matched": len(match), "unmatched_upag": unmatched}
    sr = shapefile.Reader(os.path.join(a.src, "Admin2"))
    sts = [{"type": "Feature", "properties": {"s": rec["ST_NM"]}, "geometry": simplify(sh, a.tol * 1.5)} for rec, sh in zip(sr.records(), sr.shapes())]
    st = {"type": "FeatureCollection", "features": [f for f in sts if f["geometry"]], "source": "DataMeet India, States Admin2 (CC BY 4.0), simplified"}
    dst = os.path.join(ROOT, "site", "data", "static")
    json.dump(out, open(os.path.join(dst, "districts.geojson"), "w"), separators=(",", ":"))
    json.dump(st, open(os.path.join(dst, "states.geojson"), "w"), separators=(",", ":"))
    print(f"districts: {len(feats)} outlines, {len(match)} of {len(U)} UPAg districts matched; "
          f"{os.path.getsize(os.path.join(dst, 'districts.geojson')) // 1024} KB; states {os.path.getsize(os.path.join(dst, 'states.geojson')) // 1024} KB")
    print("unmatched UPAg (first 40):", unmatched[:40])
    print("polygons without a UPAg district:", [p["properties"]["n"] + ", " + p["properties"]["s11"] for p in feats if "n" in p["properties"]][:60])

if __name__ == "__main__":
    main()
