import { coverageReport, type Counts } from '../coverage';
import { targets, vocab } from '../vocab';
import { btn, h } from './dom';

export function showProgress(root: HTMLElement, counts: Counts, nSamples: number, onBack: () => void): void {
  const r = coverageReport(counts, targets, vocab, 60);
  const bar = (pct: number) => h('div', { class: 'bar' }, h('div', { class: 'fill', attrs: { style: `width:${pct.toFixed(1)}%` } }));
  const missing = h('div', { class: 'chips' });
  for (const m of r.topMissing) missing.append(h('span', { class: 'chip', text: `${m.context}  ${m.have}/${targets.repeat_target}` }));
  const cell = (id: string, have: number, need: number) =>
    h('span', { class: 'cell ' + (have >= need ? 'ok' : have > 0 ? 'part' : 'none'), attrs: { title: `${id}: ${have}/${need}` } }, h('b', { text: id }), h('i', { text: String(have) }));
  const syms = h('div', { class: 'cells' });
  for (const s of r.symbols) syms.append(cell(s.id, s.have, s.need));
  const comps = h('div', { class: 'cells wide' });
  for (const c of r.components) comps.append(cell(c.id, c.have, c.need));
  root.replaceChildren(
    h('div', { class: 'screen progress' },
      h('div', { class: 'row between' }, h('h2', { text: 'Progress' }), btn('Back', onBack, 'primary')),
      h('p', { text: `${nSamples} samples stored.` }),
      h('h3', { text: `Letter contexts: ${r.pctAtTarget.toFixed(1)}% at target (${r.contextsAtTarget}/${r.contextsTotal}), ${r.pctCovered.toFixed(1)}% seen at least once` }),
      bar(r.pctAtTarget),
      h('h3', { text: 'Most-missing contexts (^ = word start, $ = word end)' }),
      missing,
      h('h3', { text: `Symbols: ${r.symbolsAtTarget}/${r.symbols.length} at target (${targets.symbol_repeat_target}x)` }),
      syms,
      h('h3', { text: `Components: ${r.componentsAtTarget}/${r.components.length} at target (${targets.component_repeat_target}x)` }),
      comps,
    ),
  );
}
