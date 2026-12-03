import os, sys, json, hashlib
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import run_all

def test_provenance_records_hash_rows_and_versions(tmp_path):
    f = tmp_path / "panel.csv"; f.write_bytes(b"a,b\n1,2\n3,4\n")
    g = tmp_path / "crlf.csv"; g.write_bytes(b"a,b\r\n1,2\r\n3,4\r\n")   # the same file as a Windows checkout would have it
    p = run_all.provenance([str(f), str(tmp_path / "missing.csv")], dict(model=42))
    assert len(p["inputs"]) == 1                                   # a missing file is left out, not invented
    i = p["inputs"][0]; assert i["sha256_lf"] == hashlib.sha256(f.read_bytes()).hexdigest() and i["rows"] == 2 and i["bytes"] == 12
    assert run_all.provenance([str(g)], {})["inputs"][0]["sha256_lf"] == i["sha256_lf"]   # same hash on Windows and Linux checkouts
    assert p["seeds"] == {"model": 42} and p["libraries"]["numpy"] and p["machine"]
    json.dumps(p, allow_nan=False)
