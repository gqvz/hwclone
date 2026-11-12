// MathJax (SVG, fontCache none) -> flat glyph/rule list for hwclone.
//
// Protocol: stdin = JSON array of {id, latex, display}; stdout = JSON array of
//   {id, ok, error?, width, ascent, depth, items:[...]}   (all lengths in em, baseline y=0, y DOWN like page space: negative = above baseline)
// items: {t:"g", c:<hex code point of data-c>, x0,y0,x1,y1, ox, oy, sx, sy, mml, chain, nid}
//        {t:"r", x0,y0,x1,y1, chain}
// MathJax units are 1000 per em; the TeX font x-height is 0.442 em.
import { mathjax } from 'mathjax-full/js/mathjax.js';
import { TeX } from 'mathjax-full/js/input/tex.js';
import { SVG } from 'mathjax-full/js/output/svg.js';
import { liteAdaptor } from 'mathjax-full/js/adaptors/liteAdaptor.js';
import { RegisterHTMLHandler } from 'mathjax-full/js/handlers/html.js';
import { AllPackages } from 'mathjax-full/js/input/tex/AllPackages.js';

const adaptor = liteAdaptor();
RegisterHTMLHandler(adaptor);
const doc = mathjax.document('', {
  InputJax: new TeX({ packages: AllPackages }),
  OutputJax: new SVG({ fontCache: 'none' }),
});

const U = 1000;
const I = [1, 0, 0, 1, 0, 0];
// affine [a b c d e f] : x' = a x + c y + e ; y' = b x + d y + f
const mul = (m, n) => [
  m[0] * n[0] + m[2] * n[1], m[1] * n[0] + m[3] * n[1],
  m[0] * n[2] + m[2] * n[3], m[1] * n[2] + m[3] * n[3],
  m[0] * n[4] + m[2] * n[5] + m[4], m[1] * n[4] + m[3] * n[5] + m[5],
];

function parseTransform(s) {
  let m = I;
  if (!s) return m;
  const re = /(\w+)\(([^)]*)\)/g;
  let r;
  while ((r = re.exec(s))) {
    const a = r[2].split(/[\s,]+/).filter(Boolean).map(Number);
    let t = I;
    if (r[1] === 'translate') t = [1, 0, 0, 1, a[0], a[1] ?? 0];
    else if (r[1] === 'scale') t = [a[0], 0, 0, a[1] ?? a[0], 0, 0];
    else if (r[1] === 'matrix') t = a;
    m = mul(m, t);
  }
  return m;
}

function pathBBox(d) {
  const toks = d.match(/[A-Za-z]|-?\d*\.?\d+(?:e-?\d+)?/g) || [];
  let i = 0, cmd = '', x = 0, y = 0;
  let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
  const pt = (px, py) => {
    x0 = Math.min(x0, px); x1 = Math.max(x1, px);
    y0 = Math.min(y0, py); y1 = Math.max(y1, py);
  };
  const n = () => parseFloat(toks[i++]);
  while (i < toks.length) {
    if (/[A-Za-z]/.test(toks[i])) cmd = toks[i++];
    if (cmd === 'Z' || cmd === 'z') continue;
    if (cmd === 'M' || cmd === 'L' || cmd === 'T') { x = n(); y = n(); pt(x, y); }
    else if (cmd === 'H') { x = n(); pt(x, y); }
    else if (cmd === 'V') { y = n(); pt(x, y); }
    else if (cmd === 'Q' || cmd === 'S') { const a = n(), b = n(); x = n(); y = n(); pt(a, b); pt(x, y); }
    else if (cmd === 'C') { const a = n(), b = n(), c = n(), e = n(); x = n(); y = n(); pt(a, b); pt(c, e); pt(x, y); }
    else if (cmd === 'A') { n(); n(); n(); n(); n(); x = n(); y = n(); pt(x, y); }
    else i++;
  }
  return isFinite(x0) ? [x0, y0, x1, y1] : null;
}

function bboxT(m, b) {
  const xs = [], ys = [];
  for (const [px, py] of [[b[0], b[1]], [b[2], b[1]], [b[0], b[3]], [b[2], b[3]]]) {
    xs.push(m[0] * px + m[2] * py + m[4]);
    ys.push(m[1] * px + m[3] * py + m[5]);
  }
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

function convert(latex, display) {
  const node = doc.convert(latex, { display });
  const svg = adaptor.childNodes(node).find((c) => adaptor.kind(c) === 'svg');
  const vb = adaptor.getAttribute(svg, 'viewBox').split(/\s+/).map(Number);
  const items = [];
  let nextNid = 1;
  let error = null;
  const walk = (el, m, chain, nid) => {
    for (const ch of adaptor.childNodes(el)) {
      const kind = adaptor.kind(ch);
      if (kind === '#text') continue;
      let mm = mul(m, parseTransform(adaptor.getAttribute(ch, 'transform')));
      let cchain = chain, cnid = nid;
      const mml = adaptor.getAttribute(ch, 'data-mml-node');
      if (mml) {
        cchain = chain.concat([mml]);
        cnid = nextNid++;
        if (mml === 'merror') error = 'MathJax parse error';
      }
      if (kind === 'path') {
        const c = adaptor.getAttribute(ch, 'data-c');
        const d = adaptor.getAttribute(ch, 'd');
        const bb = d ? pathBBox(d) : null;
        if (c && bb) {
          const t = bboxT(mm, bb);
          items.push({
            t: 'g', c,
            x0: t[0] / U, y0: t[1] / U, x1: t[2] / U, y1: t[3] / U,
            ox: mm[4] / U, oy: mm[5] / U,
            sx: Math.abs(mm[0]), sy: Math.abs(mm[3]),
            mml: chain[chain.length - 1] || '', chain: chain.join('>'), nid,
          });
        }
      } else if (kind === 'rect') {
        const g = (k) => parseFloat(adaptor.getAttribute(ch, k) || '0');
        const b = [g('x'), g('y'), g('x') + g('width'), g('y') + g('height')];
        const t = bboxT(mm, b);
        items.push({ t: 'r', x0: t[0] / U, y0: t[1] / U, x1: t[2] / U, y1: t[3] / U, chain: chain.join('>') });
      } else if (kind === 'svg') {
        const g = (k) => parseFloat(adaptor.getAttribute(ch, k) || '0');
        const v = (adaptor.getAttribute(ch, 'viewBox') || '').split(/\s+/).map(Number);
        const sxs = v.length === 4 && v[2] ? g('width') / v[2] : 1;
        const sys = v.length === 4 && v[3] ? g('height') / v[3] : 1;
        const inner = [sxs, 0, 0, sys, g('x') - (v[0] || 0) * sxs, g('y') - (v[1] || 0) * sys];
        walk(ch, mul(m, mul(parseTransform(adaptor.getAttribute(ch, 'transform')), inner)), cchain, cnid);
        continue;
      }
      walk(ch, mm, cchain, cnid);
    }
  };
  walk(svg, I, [], 0);
  return {
    ok: !error, error,
    width: vb[2] / U, ascent: -vb[1] / U, depth: (vb[1] + vb[3]) / U, items,
  };
}

let buf = '';
process.stdin.setEncoding('utf8');
process.stdin.on('data', (d) => (buf += d));
process.stdin.on('end', () => {
  const reqs = JSON.parse(buf || '[]');
  const out = reqs.map((r) => {
    try {
      return { id: r.id, ...convert(r.latex, !!r.display) };
    } catch (e) {
      return { id: r.id, ok: false, error: String(e && e.message || e), items: [] };
    }
  });
  process.stdout.write(JSON.stringify(out));
});
