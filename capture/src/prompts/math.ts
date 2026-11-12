import curatedList from '../data/curated_math.json';
import { bestByScore, scoreSymbols, type Counts } from '../coverage';
import { pick, pickWeighted, randInt, type Rng } from '../rng';
import { latexToSymbolId } from '../vocab';
import type { GeneratedPrompt, PromptContext } from './types';
import type { Vocab } from '../types';

export const curatedMath: string[] = curatedList as string[];

/** One expected written unit of a prompt, in reading order (used to prefill tag suggestions). */
export interface Suggestion {
  unit_type: 'symbol' | 'char' | 'line';
  identity: string;
  context?: 'subscript' | 'superscript';
}

const NAMED_FUNCS = new Set(['lim', 'sin', 'cos', 'tan', 'log', 'ln', 'exp', 'det', 'max', 'min', 'sup', 'inf', 'arcsin', 'arccos', 'arctan']);
const ALIAS: Record<string, string> = { circ: '°', lbrace: '{', rbrace: '}', langle: '⟨', rangle: '⟩', '|': '‖', '{': '{', '}': '}', lbrack: '[', rbrack: ']' };

function groupEnd(toks: string[], i: number): number {
  // toks[i] must be '{'; returns index of matching '}'
  let d = 0;
  for (let j = i; j < toks.length; j++) {
    if (toks[j] === '{') d++;
    else if (toks[j] === '}' && --d === 0) return j;
  }
  return toks.length - 1;
}

/** Expand `\frac{a}{b}` -> a \__bar b, and `\vec{v}` -> v \__vec so reading order is explicit. */
function preprocess(toks: string[]): string[] {
  const out = [...toks];
  for (let i = 0; i < out.length; i++) {
    if ((out[i] === '\\frac' || out[i] === '\\binom') && out[i + 1] === '{') {
      const e1 = groupEnd(out, i + 1);
      if (out[i] === '\\frac') out.splice(e1 + 1, 0, '\\__bar');
    } else if ((out[i] === '\\vec' || out[i] === '\\overrightarrow') && out[i + 1] === '{') {
      const e1 = groupEnd(out, i + 1);
      out.splice(e1 + 1, 0, '\\__vec');
    }
  }
  return out;
}

/** LaTeX -> ordered list of written units (vocab symbols, Latin letters as chars, fraction bars as lines). */
export function latexToSuggestions(latex: string): Suggestion[] {
  const toks = preprocess(latex.match(/\\begin\{[a-z]+\}|\\end\{[a-z]+\}|\\[A-Za-z]+|\\.|[{}^_&]|\S/g) ?? []);
  const out: Suggestion[] = [];
  const stack: (Suggestion['context'] | undefined)[] = [undefined];
  let pending: Suggestion['context'] | undefined;
  const emit = (s: Omit<Suggestion, 'context'>) => {
    const ctx = pending ?? stack[stack.length - 1];
    out.push(ctx ? { ...s, context: ctx } : { ...s });
    pending = undefined;
  };
  const sym = (id: string) => emit({ unit_type: 'symbol', identity: id });
  for (let i = 0; i < toks.length; i++) {
    const t = toks[i];
    if (t === '^') pending = 'superscript';
    else if (t === '_') pending = 'subscript';
    else if (t === '{') {
      stack.push(pending ?? stack[stack.length - 1]);
      pending = undefined;
    } else if (t === '}') stack.pop();
    else if (t === '&') continue;
    else if (t === '\\__bar') emit({ unit_type: 'line', identity: 'fraction-bar' });
    else if (t === '\\__vec') sym('→');
    else if (t.startsWith('\\begin')) {
      if (t.includes('pmatrix')) sym('(');
    } else if (t.startsWith('\\end')) {
      if (t.includes('pmatrix')) sym(')');
    } else if (t.startsWith('\\')) {
      const name = t.slice(1);
      if (NAMED_FUNCS.has(name)) for (const ch of name) emit({ unit_type: 'char', identity: ch });
      else if (name === 'sqrt') sym('√');
      else if (ALIAS[name]) sym(ALIAS[name]);
      else {
        const id = latexToSymbolId.get(t);
        if (id) sym(id);
      }
    } else if (/^[A-Za-z]$/.test(t)) emit({ unit_type: 'char', identity: t });
    else {
      const id = latexToSymbolId.get(t) ?? (latexToSymbolId.has(t) ? t : undefined);
      if (id) sym(id);
      else if ('()[]|.,;:!?/%#@*<>='.includes(t)) sym(t);
      else pending = undefined;
    }
  }
  return out;
}

/** Vocab symbol ids appearing in a LaTeX string (for coverage scoring). */
export function latexSymbolIds(latex: string): string[] {
  return latexToSuggestions(latex)
    .filter((s) => s.unit_type === 'symbol')
    .map((s) => s.identity);
}

const LETTERS = 'abcdefghijklmnopqrstuvwxyz'.split('');
const BIG = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'.split('');

interface Gen {
  v(): string;
  big(): string;
  greek(): string;
  num(): string;
  rel(): string;
  op(): string;
  coef(): string;
}

function makeGen(rng: Rng, counts: Counts, vocab: Vocab, repeat: number): Gen {
  const w = (id: string) => 1 + 2 * Math.max(0, repeat - (counts.symbols.get(id) ?? 0));
  const bySym = (group: string) => vocab.symbols.filter((s) => s.group === group);
  const greek = bySym('greek').filter((s) => !['ϵ', 'ε'].includes(s.id) || rng() < 0.3);
  const rels = bySym('relation');
  const ops = bySym('operator').filter((s) => ['+', '−', '×', '÷', '⋅', '±', '∓'].includes(s.id));
  const digits = vocab.symbols.filter((s) => s.group === 'digit');
  return {
    v: () => pick(rng, LETTERS.filter((c) => !'eio'.includes(c) || rng() < 0.3)),
    big: () => pick(rng, BIG),
    greek: () => pickWeighted(rng, greek, (s) => w(s.id)).latex,
    num: () => pickWeighted(rng, digits, (s) => w(s.id)).latex,
    rel: () => pickWeighted(rng, rels, (s) => w(s.id)).latex,
    op: () => pickWeighted(rng, ops, (s) => w(s.id)).latex,
    coef: () => (rng() < 0.5 ? pickWeighted(rng, digits.slice(1), (s) => w(s.id)).latex : ''),
  };
}

type Template = (g: Gen, rng: Rng) => string;

const term = (g: Gen, rng: Rng): string => {
  switch (randInt(rng, 5)) {
    case 0: return `${g.coef()}${g.v()}^{${g.num()}}`;
    case 1: return g.greek();
    case 2: return `${g.v()}_{${rng() < 0.5 ? g.v() : g.num()}}`;
    case 3: return `${g.coef()}${g.v()}`;
    default: return `${g.v()}`;
  }
};
const expr = (g: Gen, rng: Rng): string => `${term(g, rng)} ${g.op()} ${term(g, rng)}`;

const TEMPLATES: Template[] = [
  // fractions
  (g, r) => `\\frac{${expr(g, r)}}{${term(g, r)}} ${g.rel()} ${term(g, r)}`,
  (g, r) => `${g.v()} = \\frac{${g.num()}}{${g.num()}${g.v()} ${g.op()} ${g.num()}}`,
  // integrals with limits
  (g, r) => {
    const lo = pick(r, ['0', 'a', '-\\infty', '-1', '0']);
    const hi = pick(r, ['1', 'b', '\\infty', '\\pi', '2\\pi', 'T']);
    const x = g.v();
    return `\\int_{${lo}}^{${hi}} ${term(g, r)} \\, d${x}`;
  },
  (g, r) => `\\int_0^{${g.greek()}} ${g.v()}^{${g.num()}} \\, d${g.v()} ${g.rel()} ${g.big()}`,
  (g, r) => `\\oint ${term(g, r)} \\, d${g.v()} = ${g.num()}`,
  // sums / products
  (g, r) => `\\sum_{${pick(r, ['i', 'k', 'n'])}=${pick(r, ['0', '1'])}}^{${pick(r, ['n', 'N', '\\infty'])}} ${term(g, r)}`,
  (g, r) => `\\prod_{k=1}^{n} (1 ${g.op()} ${g.v()}_k) ${g.rel()} ${g.big()}`,
  // limits
  (g, r) => `\\lim_{${g.v()} \\to ${pick(r, ['0', '\\infty', 'a', '1'])}} \\frac{${term(g, r)}}{${term(g, r)}} = ${g.num()}`,
  // matrices
  (g, r) => {
    const e = () => (r() < 0.5 ? g.v() : r() < 0.5 ? g.num() : g.greek());
    return `\\begin{pmatrix} ${e()} & ${e()} \\\\ ${e()} & ${e()} \\end{pmatrix} \\begin{pmatrix} ${g.v()} \\\\ ${g.v()} \\end{pmatrix}`;
  },
  (g, r) => `${g.big()} = \\begin{pmatrix} ${g.num()} & ${g.num()} \\\\ ${g.num()} & ${g.num()} \\end{pmatrix}`,
  // sub/superscripts
  (g, r) => `${g.v()}_{${g.v()}}^{${g.num()}} ${g.op()} ${g.v()}_{${g.num()}}^{${g.v()}} ${g.rel()} ${g.greek()}`,
  (g, r) => `${g.greek()}_{${g.v()}${g.v()}} = ${g.v()}^{${g.num()}${g.v()}} ${g.op()} ${g.v()}'`,
  // greek equations
  (g, r) => `${g.greek()} ${g.rel()} ${g.greek()} ${g.op()} ${g.greek()}`,
  (g, r) => `${g.greek()} ${g.op()} ${g.greek()} ${g.rel()} ${g.num()}${g.num()}^\\circ`,
  // vectors
  (g, r) => `\\vec{${g.v()}} = ${g.num()}\\vec{${g.v()}} ${g.op()} ${g.num()}\\vec{${g.v()}}`,
  (g, r) => `\\vec{${g.v()}} \\cdot \\vec{${g.v()}} ${g.rel()} ${g.greek()}`,
  // derivatives
  (g, r) => `\\frac{d}{d${g.v()}} (${expr(g, r)}) = ${term(g, r)}`,
  (g, r) => `\\frac{d^2 ${g.v()}}{d${g.v()}^2} ${g.op()} ${g.num()} \\frac{d${g.v()}}{d${g.v()}} = ${g.num()}`,
  // partial derivatives
  (g, r) => `\\frac{\\partial ${g.v()}}{\\partial ${g.v()}} = ${term(g, r)} ${g.op()} ${term(g, r)}`,
  (g, r) => `\\frac{\\partial^2 ${g.greek()}}{\\partial ${g.v()}^2} ${g.rel()} \\nabla^2 ${g.greek()}`,
  // sqrt
  (g, r) => `\\sqrt{${g.v()}^{2} ${g.op()} ${g.v()}^{2}} ${g.rel()} ${g.num()}`,
  (g, r) => `${g.v()} = \\frac{-${g.v()} \\pm \\sqrt{${g.v()}^2 - ${g.num()}${g.v()}${g.v()}}}{${g.num()}${g.v()}}`,
  // misc symbols
  (g, r) => `\\forall ${g.v()} \\in ${g.big()}, \; ${g.v()} ${g.rel()} ${g.greek()} \\Rightarrow ${g.v()} ${g.rel()} \\infty`,
  (g, r) => `\\hbar ${g.greek()} ${g.rel()} ${g.big()} ${g.op()} \\nabla ${g.greek()}`,
];

export function generateMath(rng: Rng, counts: Counts, vocab: Vocab, repeat = 3): string {
  const g = makeGen(rng, counts, vocab, repeat);
  return pick(rng, TEMPLATES)(g, rng).replace(/\s+/g, ' ').trim();
}

export function mathPrompt(ctx: PromptContext): GeneratedPrompt {
  const { rng, counts, targets, vocab } = ctx;
  const useCurated = rng() < 0.3;
  const cands: { latex: string; src: 'curated' | 'generator' }[] = useCurated
    ? Array.from({ length: 5 }, () => ({ latex: pick(rng, curatedMath), src: 'curated' as const }))
    : Array.from({ length: 6 }, () => ({
        latex: generateMath(rng, counts, vocab, targets.symbol_repeat_target),
        src: 'generator' as const,
      }));
  const best = bestByScore(cands, (c) => scoreSymbols(latexSymbolIds(c.latex), counts, targets)) ?? cands[0];
  return {
    kind: 'math',
    prompt: {
      text: `Write this formula: ${best.latex}`,
      latex: best.latex,
      source: best.src,
      source_ref: null,
    },
  };
}
