"""Builds site/index.html: dashboard shell + sim_live.js inlined. Data is NOT inlined: the page reads data/*.json at load."""
sim = open('sim_live.js', encoding='utf-8').read()
html = open('page_template.html', encoding='utf-8').read().replace('/*SIM*/', sim)
open('site/index.html', 'w', encoding='utf-8').write(html)
print(len(html))
