"""Shared helpers: HTTP with retries, and the one place a source file is written.

Rule: a source that fails is recorded as failed. Old good data is kept and marked stale.
Nothing is ever invented or filled in by hand."""
import json, os, time, urllib.parse, urllib.request, datetime as dt

OUT = os.environ.get("AGRI_LIVE_OUT", os.path.join(os.path.dirname(__file__), "..", "site", "data"))
UA = "agri-live-dashboard/1.0 (academic project)"

def now():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def http_json(url, params=None, headers=None, retries=3, timeout=40, backoff=1.5):
    """GET JSON with retries; waits backoff x 1, 2, 3 ... seconds between attempts."""
    if params:
        url = url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params, safe=",")
    last = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json", **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:          # network, HTTP status, bad JSON
            last = e
            if k < retries - 1: time.sleep(backoff * (k + 1))
    raise RuntimeError(f"{url.split('?')[0]}: {last}")

def path(kind, name):
    return os.path.join(OUT, kind, name + ".json")

def read(kind, name):
    try:
        return json.load(open(path(kind, name)))
    except Exception:
        return None

def write_source(name, url, fetch_fn, kind="live"):
    """Run fetch_fn(); store {source, url, fetched_at, status, error, last_ok, data}."""
    prev = read(kind, name) or {}
    rec = {"source": name, "url": url, "fetched_at": now()}
    try:
        data = fetch_fn()
        rec.update(status="ok", error=None, last_ok=rec["fetched_at"], data=data)
    except NotConfigured as e:
        rec.update(status="not_configured", error=str(e), last_ok=prev.get("last_ok"), data=prev.get("data"))
    except Exception as e:
        rec.update(status="error", error=str(e), last_ok=prev.get("last_ok"), data=prev.get("data"))
        if prev.get("data") is not None:
            rec["status"] = "stale"
    os.makedirs(os.path.dirname(path(kind, name)), exist_ok=True)
    json.dump(rec, open(path(kind, name), "w"), indent=1)
    return rec

class NotConfigured(Exception):
    pass
