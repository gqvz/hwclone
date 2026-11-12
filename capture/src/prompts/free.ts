import type { GeneratedPrompt } from './types';

export function freePrompt(): GeneratedPrompt {
  return {
    kind: 'free',
    prompt: {
      text: 'Free writing: write anything you like (a few lines), then type what you wrote.',
      source: 'user',
      source_ref: null,
    },
  };
}
