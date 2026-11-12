import { sampleWeighted } from '../rng';
import type { GeneratedPrompt, PromptContext } from './types';

/** Drill of 4-8 vocab symbols, biased toward low counts. */
export function symbolsPrompt(ctx: PromptContext): GeneratedPrompt {
  const { rng, counts, targets, vocab } = ctx;
  const n = 4 + Math.floor(rng() * 5);
  const need = (id: string) => Math.max(0, targets.symbol_repeat_target - (counts.symbols.get(id) ?? 0));
  const chosen = sampleWeighted(rng, vocab.symbols, n, (s) => 0.25 + need(s.id) ** 1.5);
  const ids = chosen.map((s) => s.id);
  return {
    kind: 'symbols',
    prompt: {
      text: `Write these symbols left to right, in order: ${ids.join('  ')}`,
      symbols: ids,
      source: 'generator',
      source_ref: null,
    },
  };
}
