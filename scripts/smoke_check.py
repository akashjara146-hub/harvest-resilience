"""After a Pages deploy, check that the live site serves what this run built. Run as the workflow's last step.

Fetches the live index.html and data/model/abs_results.json (with a query string, so no cache serves an old copy) and
compares them with site/index.html and site/data/model/abs_results.json from this run: the page must be byte-identical
(SHA-256) and the results must carry the same generated_at. Pages can take a minute or two to switch over, so it retries
every 30 s for up to 5 minutes before it fails.

    python scripts/smoke_check.py [base_url]     # default: SITE_URL, else the project's Pages address
"""
import hashlib, json, os, sys, time, urllib.request

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SITE = os.path.join(ROOT, "site")
DEFAULT_URL = "https://akashjara146-hub.github.io/harvest-resilience/"
WAIT_S, TRIES = 30, 11
UA = {"User-Agent": "harvest-resilience smoke check", "Cache-Control": "no-cache"}

def get(url):
    with urllib.request.urlopen(urllib.request.Request(f"{url}?v={int(time.time())}", headers=UA), timeout=60) as r:
        return r.status, r.read()

def expected():
    page = open(os.path.join(SITE, "index.html"), "rb").read()
    res = json.load(open(os.path.join(SITE, "data", "model", "abs_results.json"), encoding="utf-8"))
    return hashlib.sha256(page).hexdigest(), res.get("generated_at")

def compare(base, want_hash, want_gen):
    """Problems found on the live site; empty when it serves this run's build."""
    problems = []
    try:
        st, page = get(base + "index.html")
        if st != 200: problems.append(f"index.html: HTTP {st}")
        elif hashlib.sha256(page).hexdigest() != want_hash: problems.append("index.html differs from this run's build")
    except Exception as e: problems.append(f"index.html: {e}")
    try:
        st, body = get(base + "data/model/abs_results.json")
        gen = json.loads(body).get("generated_at") if st == 200 else None
        if st != 200: problems.append(f"abs_results.json: HTTP {st}")
        elif gen != want_gen: problems.append(f"abs_results.json generated_at {gen}, this run built {want_gen}")
    except Exception as e: problems.append(f"abs_results.json: {e}")
    return problems

def main(base):
    base = base.rstrip("/") + "/"; want_hash, want_gen = expected()
    for i in range(TRIES):
        problems = compare(base, want_hash, want_gen)
        if not problems:
            print(f"live site serves this run's build ({base}, results generated_at {want_gen})"); return 0
        print(f"try {i + 1}/{TRIES}: " + "; ".join(problems))
        if i < TRIES - 1: time.sleep(WAIT_S)
    print(f"::error title=Live site check::{base} does not serve this run's build after {WAIT_S * (TRIES - 1) // 60} min: " + "; ".join(problems))
    return 1

if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SITE_URL") or DEFAULT_URL))
