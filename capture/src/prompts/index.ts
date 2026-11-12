import { coverageReport } from '../coverage';
import type { PromptMode, SampleKind } from '../types';
import { diagramPrompt } from './diagrams';
import { freePrompt } from './free';
import { mathPrompt } from './math';
import { getProsePrompt, type ProseOptions } from './prose';
import { symbolsPrompt } from './symbols';
import type { GeneratedPrompt, PromptContext } from './types';

export type { GeneratedPrompt, PromptContext } from './types';

/** Auto mode: pick a kind with probability proportional to remaining coverage need, avoiding immediate repeats. */
export function chooseAutoKind(ctx: PromptContext, last?: SampleKind): SampleKind {
  const rep = coverageReport(ctx.counts, ctx.targets, ctx.vocab, 0);
  const frac = (a: number, b: number) => (b ? Math.max(0, 1 - a / b) : 0);
  const w: Record<SampleKind, number> = {
    prose: 0.15 + 1.2 * frac(rep.contextsAtTarget, rep.contextsTotal),
    symbols: 0.1 + 0.8 * frac(rep.symbolsAtTarget, rep.symbols.length),
    math: 0.1 + 0.8 * frac(rep.symbolsAtTarget, rep.symbols.length),
    diagram: 0.1 + 0.8 * frac(rep.componentsAtTarget, rep.components.length),
    free: 0.05,
  };
  if (last) w[last] *= 0.25;
  const kinds = Object.keys(w) as SampleKind[];
  const total = kinds.reduce((a, k) => a + w[k], 0);
  let r = ctx.rng() * total;
  for (const k of kinds) {
    r -= w[k];
    if (r <= 0) return k;
  }
  return 'prose';
}

export async function nextPrompt(
  mode: PromptMode,
  ctx: PromptContext,
  last?: SampleKind,
  prose?: ProseOptions,
): Promise<GeneratedPrompt> {
  const kind = mode === 'auto' ? chooseAutoKind(ctx, last) : mode;
  switch (kind) {
    case 'prose':
      return getProsePrompt(ctx, prose);
    case 'math':
      return mathPrompt(ctx);
    case 'symbols':
      return symbolsPrompt(ctx);
    case 'diagram':
      return diagramPrompt(ctx);
    case 'free':
      return freePrompt();
  }
}
