"""WDRA registered warehouses, counted per district, for the farmer panel. Run on demand only:

    python scripts/fetch_wdra_warehouses.py

Source: the public list at https://wdra.gov.in/registered-wh-public (one state per request, a few seconds apart).
The list names each warehouse's owner and contact number; those are never stored. The output keeps, per district,
only the number of warehouses and their capacity in tonnes, split into active and all listed.
Writes site/data/static/wdra_warehouses.json.
"""
import datetime as dt, html, http.cookiejar, json, os, re, time, urllib.parse, urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "site", "data", "static", "wdra_warehouses.json")
PAGE = "https://wdra.gov.in/registered-wh-public"
P = "_in_gov_wdra_warehouse_publiclist_portlet_WarehousePubliclistPortlet_INSTANCE_faio"
UA = {"User-Agent": "Mozilla/5.0 (harvest-resilience research script)"}

def states():
    """The rice and wheat network states."""
    s = []
    for f in ("network_inputs.json", "network_inputs_wheat.json"):
        p = os.path.join(ROOT, "site", "data", "static", f)
        if os.path.exists(p): s += [o["state"] for o in json.load(open(p, encoding="utf-8"))["origins"]]
    return sorted(set(s))

def text(cell):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", cell))).strip()

def fetch(opener, code):
    page = opener.open(urllib.request.Request(PAGE, headers=UA), timeout=60).read().decode("utf-8", "ignore")
    form = re.search(r'(?is)<form[^>]*' + P + r'_fm.*?</form>', page).group(0)
    action = html.unescape(re.search(r'action="([^"]*)"', form).group(1))
    body = urllib.parse.urlencode({P + "_formDate": str(int(time.time() * 1000)), P + "_selectStateName": code}).encode()
    t = opener.open(urllib.request.Request(action, body, headers={**UA, "Referer": PAGE}), timeout=90).read().decode("utf-8", "ignore")
    table = re.search(r"(?is)<table.*?</table>", t)
    if not table: raise RuntimeError("no table in the reply")
    rows = [[text(c) for c in re.findall(r"(?is)<t[hd][^>]*>.*?</t[hd]>", r)] for r in re.findall(r"(?is)<tr.*?</tr>", table.group(0))]
    head = rows[0]; need = ["District", "State", "Capacity(in MT)", "Status"]
    if not all(h in head for h in need): raise RuntimeError("columns changed: " + ", ".join(head))
    i = {h: head.index(h) for h in need}
    return [dict(district=r[i["District"]].strip().title(), capacity_t=float(r[i["Capacity(in MT)"]].replace(",", "") or 0), active=r[i["Status"]].lower() == "active")
            for r in rows[1:] if len(r) == len(head)], page

def main():
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()))
    page = opener.open(urllib.request.Request(PAGE, headers=UA), timeout=60).read().decode("utf-8", "ignore")
    codes = {html.unescape(n).strip(): v for v, n in re.findall(r'<option[^>]*value="([^"]*)"[^>]*>\s*([^<]+?)\s*<', page) if v not in ("", "-1")}
    out = {}
    for s in states():
        code = codes.get(s)
        if not code: print(s, "not in the WDRA state list"); continue
        rows, _ = fetch(opener, code); time.sleep(3)
        by = {}
        for r in rows: by.setdefault(r["district"], []).append(r)
        dist = [dict(district=d, n_active=sum(x["active"] for x in v), capacity_t_active=round(sum(x["capacity_t"] for x in v if x["active"])),
                     n_listed=len(v), capacity_t_listed=round(sum(x["capacity_t"] for x in v))) for d, v in sorted(by.items())]
        out[s] = dict(n_active=sum(d["n_active"] for d in dist), capacity_t_active=sum(d["capacity_t_active"] for d in dist), n_listed=len(rows), districts=dist)
        print(f"{s:16s} listed {len(rows):5d}  active {out[s]['n_active']:5d}  capacity {out[s]['capacity_t_active']:>10,} t  districts {len(dist)}")
    json.dump(dict(source=PAGE, fetched_at=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), note=__doc__.split("\n\n")[1].strip(),
                   states=out), open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote", os.path.relpath(OUT, ROOT))

if __name__ == "__main__":
    main()
