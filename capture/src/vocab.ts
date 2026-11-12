import vocabJson from '../../shared/vocab.json';
import targetsJson from '../../shared/coverage_targets.json';
import type { Targets, Vocab } from './types';

export const vocab = vocabJson as unknown as Vocab;
export const targets = targetsJson as unknown as Targets;

export const symbolIds: string[] = vocab.symbols.map((s) => s.id);
export const componentIds: string[] = vocab.components.map((c) => c.id);

/** LaTeX command (or single token) -> vocab symbol id. */
export const latexToSymbolId: Map<string, string> = (() => {
  const m = new Map<string, string>();
  for (const s of vocab.symbols) if (!m.has(s.latex)) m.set(s.latex, s.id);
  return m;
})();
