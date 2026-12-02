"""Opens the built site at phone width and fails on page errors or sideways scrolling.  python tests/mobile_check.py site"""
import sys, threading, http.server, functools, os
from playwright.sync_api import sync_playwright
root = sys.argv[1] if len(sys.argv) > 1 else "site"
h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=root)
srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), h); threading.Thread(target=srv.serve_forever, daemon=True).start()
with sync_playwright() as p:
    b = p.chromium.launch(); pg = b.new_page(viewport={"width": 390, "height": 800}, is_mobile=True, has_touch=True)
    errs = []; pg.on("pageerror", lambda e: errs.append(str(e)))
    pg.goto(f"http://127.0.0.1:{srv.server_port}/index.html"); pg.wait_for_timeout(2500)
    w = pg.evaluate("document.documentElement.scrollWidth"); b.close()
print("scrollWidth", w, "errors", errs)
sys.exit(1 if errs or w > 392 else 0)
