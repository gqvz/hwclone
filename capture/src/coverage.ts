// Coverage engine — PLAN §2.1. Context extraction must stay identical to
// scripts/build-coverage-targets.mjs and hwclone/data/coverage.py.
import type { Sample, Targets, Vocab } from './types';

/** Contexts of a text: per word (maximal [A-Za-z] run, lowercased) "^w0", each adjacent pair, "wLast$". */
export function contextsOf(text: string): string[] {
  const out: string[] = [];
  for (const m of text.toLowerCase().matchAll(/[a-z]+/g)) {
    const w = m[0];
    out.push('^' + w[0]);
    for (let i = 0; i + 1 < w.length; i++) out.push(w[i] + w[i + 1]);
    out.push(w[w.length - 1] + '$');
  }
  return out;
}

export interface Counts {
  contexts: Map<string, number>;
  symbols: Map<string, number>;
  components: Map<string, number>;
}

export function emptyCounts(): Counts {
  return { contexts: new Map(), symbols: new Map(), components: new Map() };
}

const inc = (m: Map<string, number>, k: string, n = 1) => m.set(k, (m.get(k) ?? 0) + n);

/**
 * Counts from stored samples. prose -> prompt text; free -> transcript; every kind -> its
 * symbol / component tags. Skipped samples count for nothing.
 */
export function computeCounts(samples: Iterable<Sample>): Counts {
  const c = emptyCounts();
  for (const s of samples) {
    if (s.status === 'skipped') continue;
    if (s.kind === 'prose' && s.prompt.source_ref !== 'photo-import') for (const x of contextsOf(s.prompt.text)) inc(c.contexts, x);
    else if (s.kind === 'free' && s.transcript) for (const x of contextsOf(s.transcript)) inc(c.contexts, x);
    for (const t of s.tags ?? []) {
      if (t.unit_type === 'symbol') inc(c.symbols, t.identity);
      else if (t.unit_type === 'component') inc(c.components, t.identity);
    }
  }
  return c;
}

/**
 * Candidate-prompt score for text: sum over context occurrences (restricted to target contexts) of
 * max(0, target - count - occurrences already seen in this candidate), divided by sqrt(len).
 */
export function scoreText(text: string, counts: Counts, targets: Targets): number {
  const set = new Set(targets.contexts);
  const seen = new Map<string, number>();
  let sum = 0;
  for (const c of contextsOf(text)) {
    if (!set.has(c)) continue;
    const have = (counts.contexts.get(c) ?? 0) + (seen.get(c) ?? 0);
    sum += Math.max(0, targets.repeat_target - have);
    inc(seen, c);
  }
  return sum / Math.sqrt(Math.max(1, text.length));
}

/** Score a list of symbol ids (math/symbol prompts) against symbol counts. */
export function scoreSymbols(ids: string[], counts: Counts, targets: Targets): number {
  const seen = new Map<string, number>();
  let sum = 0;
  for (const id of ids) {
    const have = (counts.symbols.get(id) ?? 0) + (seen.get(id) ?? 0);
    sum += Math.max(0, targets.symbol_repeat_target - have);
    inc(seen, id);
  }
  return sum / Math.sqrt(Math.max(1, ids.length));
}

export function bestByScore<T>(cands: T[], score: (c: T) => number): T | undefined {
  let best: T | undefined;
  let bs = -Infinity;
  for (const c of cands) {
    const s = score(c);
    if (s > bs) {
      bs = s;
      best = c;
    }
  }
  return best;
}

export interface CoverageReport {
  contextsTotal: number;
  contextsCovered: number; // count >= 1
  contextsAtTarget: number; // count >= repeat_target
  pctCovered: number;
  pctAtTarget: number;
  topMissing: { context: string; have: number; need: number }[];
  symbols: { id: string; have: number; need: number }[];
  components: { id: string; have: number; need: number }[];
  symbolsAtTarget: number;
  componentsAtTarget: number;
}

export function coverageReport(counts: Counts, targets: Targets, vocab: Vocab, topN = 40): CoverageReport {
  const total = targets.contexts.length;
  let covered = 0;
  let atTarget = 0;
  const missing: { context: string; have: number; need: number }[] = [];
  for (const c of targets.contexts) {
    const have = counts.contexts.get(c) ?? 0;
    if (have >= 1) covered++;
    if (have >= targets.repeat_target) atTarget++;
    else missing.push({ context: c, have, need: targets.repeat_target - have });
  }
  missing.sort((a, b) => b.need - a.need || a.context.localeCompare(b.context));
  const symbols = vocab.symbols.map((s) => ({
    id: s.id,
    have: counts.symbols.get(s.id) ?? 0,
    need: targets.symbol_repeat_target,
  }));
  const components = vocab.components.map((s) => ({
    id: s.id,
    have: counts.components.get(s.id) ?? 0,
    need: targets.component_repeat_target,
  }));
  return {
    contextsTotal: total,
    contextsCovered: covered,
    contextsAtTarget: atTarget,
    pctCovered: total ? (100 * covered) / total : 0,
    pctAtTarget: total ? (100 * atTarget) / total : 0,
    topMissing: missing.slice(0, topN),
    symbols,
    components,
    symbolsAtTarget: symbols.filter((s) => s.have >= s.need).length,
    componentsAtTarget: components.filter((s) => s.have >= s.need).length,
  };
}
