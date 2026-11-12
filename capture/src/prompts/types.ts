import type { Counts } from '../coverage';
import type { Rng } from '../rng';
import type { Prompt, SampleKind, Targets, Vocab } from '../types';

export interface PromptContext {
  counts: Counts;
  targets: Targets;
  vocab: Vocab;
  rng: Rng;
}

export interface GeneratedPrompt {
  kind: SampleKind;
  prompt: Prompt;
}
