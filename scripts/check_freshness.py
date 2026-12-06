"""Warn when a live source has not been refreshed for longer than expected. Never fails the run.

The mandi, reports, IMD and CWC sources cannot be reached from GitHub's runners (they refuse or time out), so the daily
PC refresh supplies them and the workflow keeps the last good copy. A cloud run therefore always sees some sources as
"stale"; that is normal. What matters is how old the last good copy is. This script compares each source's last_ok
with a limit for that source and writes a GitHub warning (and a line in the run summary) for every source past it.

    python scripts/check_freshness.py            # reads site/data/live/*.json
"""
import datetime as dt, glob, json, os, sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
LIVE = os.path.join(ROOT, "site", "data", "live")
# Days a last good copy may be old before a warning: each run refreshes weather and flood; routes on Mondays;
# the PC refresh supplies mandi, reports, imd and cwc daily; World Bank figures change rarely.
LIMIT_DAYS = dict(weather=1, flood=1, routes=8, routes_wheat=8, mandi=3, reports=3, imd=3, cwc=3, worldbank=30)
DEFAULT_DAYS = 3

def parse(ts):
    try: return dt.datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    except (TypeError, ValueError): return None

def check(sources, now):
    """sources: {name: record with status and last_ok}. Returns (name, message) for every source past its limit."""
    out = []
    for name, rec in sorted(sources.items()):
        limit = LIMIT_DAYS.get(name, DEFAULT_DAYS); ok = parse((rec or {}).get("last_ok"))
        if ok is None:
            out.append((name, f"{name}: no successful fetch on record (status {(rec or {}).get('status')})")); continue
        age = (now - ok).total_seconds() / 86400
        if age > limit:
            out.append((name, f"{name}: last good copy is {age:.1f} days old (limit {limit}); status {rec.get('status')}"
                              + (f"; last error: {str(rec.get('error'))[:160]}" if rec.get("error") else "")))
    return out

def load(folder=LIVE):
    src = {}
    for f in glob.glob(os.path.join(folder, "*.json")):
        name = os.path.splitext(os.path.basename(f))[0]
        if name == "status": continue
        try: d = json.load(open(f, encoding="utf-8"))
        except (OSError, ValueError) as e: d = dict(status="unreadable", error=str(e))
        if isinstance(d, dict): src[name] = d
    return src

def main():
    src = load(); warn = check(src, dt.datetime.now(dt.timezone.utc))
    for name, msg in warn: print(f"::warning title=Stale source {name}::{msg}")
    lines = ["### Source freshness", "", f"{len(src) - len(warn)} of {len(src)} sources within their limits."]
    lines += [f"- {m}" for _, m in warn]
    print("\n".join(lines[2:]))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f: f.write("\n".join(lines) + "\n")
    return 0  # a warning only: stale sources keep their last good copy and the page says so

if __name__ == "__main__":
    sys.exit(main())
