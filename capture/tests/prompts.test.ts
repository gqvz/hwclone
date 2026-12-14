import katex from 'katex';
import { describe, expect, it } from 'vitest';
import { computeCounts } from '../src/coverage';
import { mulberry32 } from '../src/rng';
import { chooseAutoKind, nextPrompt, type PromptContext } from '../src/prompts';
import { circuitSpec, componentPrompt, diagramPrompt, graphSpec, parseNetlist } from '../src/prompts/diagrams';
import { curatedMath, generateMath, latexToSuggestions, mathPrompt } from '../src/prompts/math';
import { chunksFromText, cleanText, getProsePrompt, offlineProse } from '../src/prompts/prose';
import { symbolsPrompt } from '../src/prompts/symbols';
import { diagramSvg } from '../src/diagramsvg';
import { suggestionsFor } from '../src/tagging';
import { targets, vocab } from '../src/vocab';

const mk = (seed = 1): PromptContext => ({ counts: computeCounts([]), targets, vocab, rng: mulberry32(seed) });

describe('data', () => {
  it('offline prose >= 250, ascii', () => {
    expect(offlineProse.length).toBeGreaterThanOrEqual(250);
    for (const t of offlineProse) expect(/^[\x20-\x7e]+$/.test(t)).toBe(true);
    const all = offlineProse.join(' ').toLowerCase();
    for (const ch of 'jqxzkv') expect(all.includes(ch)).toBe(true);
  });
  it('curated math >= 40 and renders', () => {
    expect(curatedMath.length).toBeGreaterThanOrEqual(40);
    for (const l of curatedMath) expect(() => katex.renderToString(l, { throwOnError: true })).not.toThrow();
  });
});

describe('math generator', () => {
  it('produces valid LaTeX', () => {
    const rng = mulberry32(7);
    const c = computeCounts([]);
    for (let i = 0; i < 600; i++) {
      const l = generateMath(rng, c, vocab, 3);
      expect(() => katex.renderToString(l, { throwOnError: true }), l).not.toThrow();
    }
  });
  it('prompt has latex and suggestions', () => {
    const p = mathPrompt(mk());
    expect(p.prompt.latex).toBeTruthy();
    expect(latexToSuggestions(p.prompt.latex!).length).toBeGreaterThan(0);
  });
  it('suggestion tokenizer', () => {
    const s = latexToSuggestions('\\int_0^1 \\frac{a}{b} \\alpha_i');
    expect(s.map((x) => x.identity)).toEqual(['∫', '0', '1', 'a', 'fraction-bar', 'b', 'α', 'i']);
    expect(s[1].context).toBe('subscript');
    expect(s[2].context).toBe('superscript');
    expect(latexToSuggestions('a-b').map((x) => x.identity)).toEqual(['a', '−', 'b']);
  });
});

describe('prose', () => {
  it('cleans text', () => {
    expect(cleanText('He said “hi” — and left (日本語) quickly.')).toBe('He said "hi" - and left quickly.');
    expect(cleanText('Café au lait.')).toBe('Cafe au lait.');
    expect(cleanText('Price €5.')).toBe('');
  });
  it('chunks <= 220 chars', () => {
    const ex = 'First sentence is here and long enough. Second sentence follows right after it. Third one ends the extract. Fourth stands alone now.';
    const cs = chunksFromText(ex);
    expect(cs.length).toBeGreaterThan(0);
    for (const c of cs) expect(c.length).toBeLessThanOrEqual(220);
  });
  it('uses fetch results, stores lines, falls back offline', async () => {
    const fake = async () => ({ ok: true, json: async () => ({ title: 'T', extract: 'Zebras quietly jumped over the lazy fox near the quiet river. They never looked back at all.' }) });
    const p = await getProsePrompt(mk(), { fetchImpl: fake, online: true });
    expect(p.prompt.source).toBe('wikipedia');
    expect(p.prompt.lines!.join(' ')).toBe(p.prompt.text);
    const bad = async () => { throw new Error('offline'); };
    const q = await getProsePrompt(mk(), { fetchImpl: bad, online: true });
    expect(q.prompt.source).toBe('offline');
    expect(q.prompt.lines!.length).toBeGreaterThan(1);
  });
});

describe('symbols / diagrams / auto', () => {
  it('symbols 4-8 distinct vocab ids', () => {
    for (let s = 0; s < 30; s++) {
      const p = symbolsPrompt(mk(s)).prompt.symbols!;
      expect(p.length).toBeGreaterThanOrEqual(4);
      expect(p.length).toBeLessThanOrEqual(8);
      expect(new Set(p).size).toBe(p.length);
      for (const id of p) expect(vocab.symbols.some((x) => x.id === id)).toBe(true);
    }
  });
  it('circuit specs parse and render for every template', () => {
    const ctx = mk();
    for (const t of ['ladder', 'bjt', 'pnp', 'mos', 'opamp'] as const) {
      const spec = circuitSpec(ctx.rng, ctx.counts, targets, t);
      expect(parseNetlist(spec.netlist!).length).toBeGreaterThan(2);
      for (const c of spec.components!) expect(vocab.components.some((v) => v.id === c.type)).toBe(true);
      expect(diagramSvg(spec)).toContain('<svg');
    }
    const g = graphSpec(ctx.rng);
    expect(diagramSvg(g)).toContain('<path');
  });
  it('supports separate graph, circuit, and component drills for photo capture', () => {
    expect(diagramPrompt(mk(), 'graph').prompt.diagram?.type).toBe('graph');
    expect(diagramPrompt(mk(), 'circuit').prompt.diagram?.netlist).toBeTruthy();
    const drill = componentPrompt(mk());
    const spec = drill.prompt.diagram!;
    expect(spec.components).toHaveLength(4);
    expect(diagramSvg(spec)).toContain('<svg');
    expect(suggestionsFor(drill)).toEqual(spec.components!.map(c => ({ unit_type: 'component', identity: c.type })));
  });
  it('auto picks kinds and nextPrompt works for all modes', async () => {
    const ctx = mk(3);
    const kinds = new Set<string>();
    for (let i = 0; i < 100; i++) kinds.add(chooseAutoKind(ctx));
    expect(kinds.size).toBeGreaterThan(2);
    for (const m of ['math', 'symbols', 'diagram', 'free'] as const) expect((await nextPrompt(m, ctx)).kind).toBe(m);
    expect((await nextPrompt('prose', ctx, undefined, { online: false })).kind).toBe('prose');
  });
});
