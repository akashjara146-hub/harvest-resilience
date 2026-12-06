"""State-wise rice procurement by kharif marketing season (KMS), from the DFPD monthly Foodgrains Bulletin.

Each bulletin has a table "Procurement of Rice, Wheat and Coarse grain in current and three Marketing Seasons"
(lakh tonnes of rice). The newest season in an issue is still running, so a season is taken only from an issue dated
after that season ended (KMS y-(y+1) runs October y to September y+1), and from the latest such issue.

The PDFs are not stored in the repository (5-25 MB each). Download them from the URLs below into one folder and run

    python scripts/extract_dfpd_procurement.py <folder>

which checks each file's SHA-256 and writes data/raw/dfpd_rice_procurement_state_kms.csv. Needs pdfplumber.
"""
import csv, hashlib, os, re, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
OUT = os.path.join(ROOT, "data", "raw", "dfpd_rice_procurement_state_kms.csv")

# file, data as on (the "as on" date printed under the table), page, seasons taken from this issue (all complete at the issue date), source URL, SHA-256
BULLETINS = [
    ("dec2019.pdf", "2019-11-30", 7, ["2016-17", "2017-18"],
     "https://web.archive.org/web/20231004051237/https://dfpd.gov.in/writereaddata/Portal/Magazine/bulletin161219.pdf",
     "59834a61cc9195e568e2ea17b6bcf730ac82e5c989e39de66adafcb0ba9bf290"),
    ("apr2021.pdf", "2021-04-30", 7, ["2018-19", "2019-20"],
     "https://web.archive.org/web/20211023053611/https://dfpd.gov.in/writereaddata/Portal/Magazine/FoodgrainBulletinApril2021.pdf",
     "ddfe27337587c8291bfa1a5c09a1ba216afeb1a9f39a80a0d11f95fea7e77628"),
    ("apr2023.pdf", "2023-04-30", 7, ["2020-21"],
     "https://web.archive.org/web/20230705100036/https://dfpd.gov.in/writereaddata/Portal/Magazine/FoodgrainBulletinforApril2023.pdf",
     "4fe901ebeacf4042ba51d20abec5c3e17a903805af9f2fbe691876b6ada07062"),
    ("nov2024.pdf", "2024-11-30", 7, ["2021-22"],
     "https://dfpd.gov.in/WriteReadData/FoodBulletinUploadDocuments/8e0ba45f-affc-4309-8a2d-f6c8d01156b7_Foodgrain%20Bulletin%20fot%20November,%202024.pdf",
     "e0d0b7861082313fefc116dd32010a50cb720e3e2b11c355af8d79bf3fb0b8de"),
    ("may2026.pdf", "2026-05-31", 12, ["2022-23", "2023-24", "2024-25"],
     "https://dfpd.gov.in/WriteReadData/FoodBulletinUploadDocuments/8e362a0a-a5b9-45e1-9956-131f4a9c8755_Foodgrains%20Bulletin%20For%20May,%202026.pdf",
     "78d1826eb3443bfaf908f91b56f028ed3c6cef92abbf19761748c698086a4409"),
]
# bulletin spelling (English part of the row label) -> network / UPAg state name
NAMES = {"andhra pradesh": "Andhra Pradesh", "telangana": "Telangana", "telangna": "Telangana", "assam": "Assam", "bihar": "Bihar",
         "chhattisgarh": "Chhattisgarh", "chhatisgarh": "Chhattisgarh", "chattisgarh": "Chhattisgarh", "haryana": "Haryana",
         "jharkhand": "Jharkhand", "kerala": "Kerala", "madhya pradesh": "Madhya Pradesh", "maharashtra": "Maharashtra",
         "odisha": "Odisha", "punjab": "Punjab", "tamilnadu": "Tamil Nadu", "tamil nadu": "Tamil Nadu", "uttarakhand": "Uttarakhand",
         "uttrakhand": "Uttarakhand", "west bengal": "West Bengal", "uttar pradesh": "Uttar Pradesh", "uttarpradesh": "Uttar Pradesh",
         "karnataka": "Karnataka", "gujarat": "Gujarat", "total": "TOTAL"}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def num(s):
    s = re.sub(r"\s", "", s or "")
    return float(s) if re.fullmatch(r"\d+(\.\d+)?", s) else None

def label(cell):
    """English part of a row label; a line break may split a word ('Telangn\\na') or separate two ('Madhya\\nPradesh')."""
    part = (cell or "").split("/")[-1] if "/" in (cell or "") else (cell or "")
    for joined in (part.replace("\n", " "), part.replace("\n", "")):
        eng = re.sub(r"\s+", " ", re.sub(r"[^A-Za-z ]", " ", joined)).strip().lower()
        if eng in NAMES: return NAMES[eng]
    return None

def read(folder, f, page, seasons):
    import pdfplumber
    with pdfplumber.open(os.path.join(folder, f)) as pdf:
        t = pdf.pages[page - 1].extract_tables()[0]
    head = next(r for r in t[:3] if any(c and re.fullmatch(r"20\d\d-\d\d", c.strip()) for c in r if c))
    sub = t[t.index(head) + 1]
    col = {}
    for i, c in enumerate(head):
        if c and c.strip() in seasons:
            j = next(k for k in range(i, len(sub)) if sub[k] and "Rice" in sub[k])     # first Rice column of that season
            col[c.strip()] = j
    out = {}
    for r in t:
        s = label(r[0])
        if s:
            for kms in seasons: out[(s, kms)] = num(r[col[kms]])
    return out

def main(folder):
    rows = []
    for f, date, page, seasons, url, h in BULLETINS:
        p = os.path.join(folder, f)
        if sha(p) != h: raise SystemExit(f"{f}: SHA-256 differs from the recorded file")
        vals = read(folder, f, page, seasons)
        for kms in seasons:
            states = {s: v for (s, k), v in vals.items() if k == kms and s != "TOTAL"}
            total = vals.get(("TOTAL", kms))
            rows += [dict(state=s, kms=kms, crop_year=int(kms[:4]), rice_lmt=v, data_as_on=date, source=url) for s, v in sorted(states.items())]
            rows.append(dict(state="All India (bulletin total)", kms=kms, crop_year=int(kms[:4]), rice_lmt=total, data_as_on=date, source=url))
            print(kms, f, "states", len(states), "total", total)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("wrote", os.path.relpath(OUT, ROOT), len(rows), "rows")

if __name__ == "__main__":
    main(sys.argv[1])
