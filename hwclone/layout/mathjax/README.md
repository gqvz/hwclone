# hwclone MathJax helper

`render.mjs` converts LaTeX to a flat list of glyphs and rules (MathJax 3 SVG output, no font cache).
It reads a JSON batch on stdin and writes a JSON batch on stdout; `hwclone.layout.math` drives it.

Install (once, needs Node >= 18 and npm):

```
cd hwclone/layout/mathjax && npm install
```

`node_modules/` is gitignored; `package.json` and `package-lock.json` are committed.
Without it `hwclone.layout.math` falls back to a crude linear layout of the LaTeX source (with a warning).
