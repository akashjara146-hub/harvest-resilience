"""Builds site/index.html: dashboard shell + sim_live.js inlined. Data is NOT inlined: the page reads data/*.json at load."""
sim = open('sim_live.js').read()
html = open('page_template.html').read().replace('/*SIM*/', sim)
open('site/index.html', 'w').write(html)
print(len(html))
