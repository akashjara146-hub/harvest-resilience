"""Central Water Commission weekly reservoir storage bulletin: live storage in 166 monitored reservoirs, by state,
against capacity, the same week last year and the 10-year normal.

    pip install pdfplumber
    python fetch/cwc.py            # run from a PC in India (refresh_local.ps1 does this daily)

CWC publishes the bulletin as a PDF every Thursday at
    https://rsms.cwc.gov.in/admin/storage/bulletins/bulletin-DD-MM-YYYY-NN.pdf
where NN is a running number (about one a week, not strictly). There is no public list or plain API (the RSMS
portal's own API is encrypted and signed, so it is not used). The newest file is found by trying the few names a
bulletin in the last two weeks can have, starting from the last number this script saw; a wrong name is a 404.
Table-01 (state-wise storage) is read with pdfplumber. Writes site/data/live/cwc.json."""
import datetime as dt, io, json, os, re, sys, urllib.error, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
from common import write_source, read, UA

BASE = "https://rsms.cwc.gov.in/admin/storage/bulletins/"
KNOWN = (dt.date(2026, 11, 26), 131)        # a real bulletin, used when no earlier cwc.json exists
FIX = {"Gujrat": "Gujarat", "Chattisgarh": "Chhattisgarh"}   # spellings in the bulletin -> the names used elsewhere
MAX_AGE_DAYS = 16                           # older than this and no newer name answers: report it, do not pretend it is current
COLS = ("n_reservoirs", "capacity_bcm", "live_bcm", "last_year_bcm", "normal_bcm", "pct_capacity", "pct_capacity_last_year", "pct_capacity_normal", "dep_normal_pct")

def name(d, nn): return f"bulletin-{d:%d-%m-%Y}-{nn}.pdf"

def candidates(today, last_date, last_nn, days=15, spread=(-1, 5)):
    """(date, NN) pairs a bulletin from the last `days` days could have, newest date first. Bulletins come out on
    Thursdays, sometimes a day early or late; NN grows by one a week or a little more (91 on 16-04-2026,
    131 on 26-11-2026), so the guess leans upward."""
    out = []
    for back in range(days):
        d = today - dt.timedelta(days=back)
        if d <= last_date or d.weekday() not in (2, 3, 4): continue   # Wed, Thu, Fri
        est = last_nn + round((d - last_date).days / 7)
        out += [(d, nn) for nn in sorted(range(est + spread[0], est + spread[1]), key=lambda n: abs(n - est)) if nn > last_nn]
    return out

def get(url, timeout=60):
    """PDF bytes, or None for a name that does not exist (the server answers 404 with JSON)."""
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=timeout) as r:
            b = r.read()
    except urllib.error.HTTPError as e:
        if e.code == 404: return None
        raise
    return b if b[:4] == b"%PDF" else None

def num(s):
    s = (s or "").replace(",", "").strip()
    return float(s) if re.fullmatch(r"-?\d+(\.\d+)?", s) else None

def table01(t):
    """Rows of Table-01 (lists of cell strings, as pdfplumber gives them) -> {bulletin_date, states: [...], total: {...}}."""
    date = next((dt.datetime.strptime(m.group(0), "%d.%m.%Y").date() for r in t[:3] for c in r if c for m in [re.search(r"\d{2}\.\d{2}\.\d{4}", c)] if m), None)
    states, total, region = [], None, None
    for r in t:
        cells = [(c or "").replace("\n", " ").strip() for c in r]
        if len(cells) < 11: continue
        if cells[0] and not any(cells[1:]): region = cells[0].replace(" Region", ""); continue
        vals = [num(c) for c in cells[2:11]]
        if any(v is None for v in vals): continue
        row = dict(zip(COLS, vals)); row["n_reservoirs"] = int(row["n_reservoirs"])
        if cells[1].upper().startswith("COUNTRY"): total = row
        elif cells[0].isdigit(): states.append(dict(state=FIX.get(cells[1], cells[1]), region=region, **row))
    if not states or total is None: raise RuntimeError("Table-01 found but no state rows or no all-India row could be read")
    if date is None: raise RuntimeError("Table-01 has no dd.mm.yyyy date")
    return dict(bulletin_date=date.isoformat(), states=states, total=total)

def parse(pdf_bytes):
    import pdfplumber
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            if "Table-01" not in (page.extract_text() or ""): continue
            for t in page.extract_tables():
                if t and "Table-01" in (t[0][0] or ""): return table01(t)
    raise RuntimeError("no Table-01 (state-wise storage) in the bulletin")

def latest(today=None):
    prev = (read("live", "cwc") or {}).get("data") or {}
    last = (dt.date.fromisoformat(prev["bulletin_date"]), prev["nn"]) if prev.get("nn") else KNOWN
    today = today or dt.date.today()
    tries = candidates(today, *last) + ([] if prev else [KNOWN])   # first run: KNOWN itself is a valid answer
    for d, nn in tries:
        b = get(BASE + name(d, nn))
        if b:
            out = parse(b); out.update(nn=nn, file=BASE + name(d, nn))
            return out
    if prev and (today - dt.date.fromisoformat(prev["bulletin_date"])).days <= MAX_AGE_DAYS:
        return prev         # no newer bulletin yet: the last one is still the current one
    raise RuntimeError(f"no bulletin found in the {len(tries)} names tried since {last[0]} (NN {last[1]}); "
                       "the numbering may have jumped: set KNOWN in fetch/cwc.py to a recent bulletin's date and number")

def main():
    r = write_source("cwc", BASE, lambda: dict(latest(), note="CWC weekly bulletin, Table-01: live storage in the monitored reservoirs of each state. "
                     "Normal = average of the last 10 years for the same week. A state's figure covers only its monitored reservoirs."))
    d = r.get("data") or {}
    print(f"cwc {r['status']} {d.get('bulletin_date', '')} NN={d.get('nn', '')} states={len(d.get('states', []))} {r['error'] or ''}")

if __name__ == "__main__":
    main()
