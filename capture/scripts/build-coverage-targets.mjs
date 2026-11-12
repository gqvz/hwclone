// Builds ../shared/coverage_targets.json from src/data/offline_prose.json (PLAN §2.1).
// Context extraction here MUST stay identical to src/coverage.ts#contextsOf.
import { readFileSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const here = dirname(fileURLToPath(import.meta.url));
const bank = JSON.parse(readFileSync(resolve(here, '../src/data/offline_prose.json'), 'utf8'));

function contextsOf(text) {
  const out = [];
  for (const m of text.toLowerCase().matchAll(/[a-z]+/g)) {
    const w = m[0];
    out.push('^' + w[0]);
    for (let i = 0; i + 1 < w.length; i++) out.push(w[i] + w[i + 1]);
    out.push(w[w.length - 1] + '$');
  }
  return out;
}

const counts = new Map();
for (const t of bank) for (const c of contextsOf(t)) counts.set(c, (counts.get(c) ?? 0) + 1);

const set = new Set();
for (const [c, n] of counts) {
  if (n >= 3) set.add(c);
  if ((c.startsWith('^') || c.endsWith('$')) && n >= 1) set.add(c); // all single-letter anchors seen at least once
}
const contexts = [...set].sort();
const out = {
  version: 1,
  repeat_target: 3,
  symbol_repeat_target: 3,
  component_repeat_target: 5,
  contexts,
};
const dest = resolve(here, '../../shared/coverage_targets.json');
writeFileSync(dest, JSON.stringify(out, null, 1) + '\n');
console.log(`wrote ${dest}: ${contexts.length} contexts from ${bank.length} passages`);
