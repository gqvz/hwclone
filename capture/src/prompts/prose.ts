import offlineBank from '../data/offline_prose.json';
import { bestByScore, scoreText } from '../coverage';
import { wrapLines } from '../lines';
import { pick } from '../rng';
import type { GeneratedPrompt, PromptContext } from './types';

export const WIKI_RANDOM = 'https://en.wikipedia.org/api/rest_v1/page/random/summary';
export const MAX_CHUNK_CHARS = 220;
export const LINE_WIDTH = 38;

export const offlineProse: string[] = offlineBank as string[];

const FOLD: [RegExp, string][] = [
  [/[‘’‚‛′´`]/g, "'"],
  [/[“”„‟″]/g, '"'],
  [/[‐-―−]/g, '-'],
  [/…/g, '...'],
  [/[  -​ ]/g, ' '],
];
const ALLOWED = /^[A-Za-z0-9 .,;:!?'"()\-%&/]*$/;

/**
 * Clean text: ASCII-fold quotes/dashes, drop parentheticals containing non-English (non-ASCII) text,
 * strip diacritics, collapse whitespace. Returns '' if anything outside [A-Za-z0-9 punctuation] remains.
 */
export function cleanText(raw: string): string {
  let s = raw;
  for (const [re, rep] of FOLD) s = s.replace(re, rep);
  // drop parentheticals / brackets containing non-ASCII letters (e.g. native-language names, IPA)
  s = s.replace(/\s*[([][^)\]]*[^\x00-\x7f][^)\]]*[)\]]/g, '');
  s = s.replace(/\s*\[[^\]]*\]/g, ''); // citation brackets
  s = s.replace(/\(\s*[,;]?\s*\)/g, '');
  s = s.normalize('NFD').replace(/[̀-ͯ]/g, '');
  s = s.replace(/\s+/g, ' ').replace(/\s+([,.;:!?])/g, '$1').trim();
  return ALLOWED.test(s) ? s : '';
}

export function splitSentences(text: string): string[] {
  return text
    .split(/(?<=[.!?])\s+(?=["']?[A-Z0-9])/)
    .map((s) => s.trim())
    .filter((s) => s.length >= 20 && /[.!?"']$/.test(s));
}

/** All windows of 1-3 consecutive sentences with total length <= maxChars. */
export function chunkSentences(sentences: string[], maxChars = MAX_CHUNK_CHARS): string[] {
  const out: string[] = [];
  for (let i = 0; i < sentences.length; i++) {
    let cur = '';
    for (let j = i; j < Math.min(sentences.length, i + 3); j++) {
      cur = cur ? cur + ' ' + sentences[j] : sentences[j];
      if (cur.length > maxChars) break;
      out.push(cur);
    }
  }
  return out;
}

export function chunksFromText(raw: string, maxChars = MAX_CHUNK_CHARS): string[] {
  const cleaned = cleanText(raw);
  if (!cleaned) {
    // Retry sentence by sentence so a single bad sentence does not discard the whole extract.
    const parts = raw.split(/(?<=[.!?])\s+/).map(cleanText).filter(Boolean);
    return chunkSentences(splitSentences(parts.join(' ')), maxChars);
  }
  return chunkSentences(splitSentences(cleaned), maxChars);
}

export interface WikiSummary {
  title?: string;
  extract?: string;
  content_urls?: { desktop?: { page?: string } };
}

export type FetchLike = (url: string, init?: { signal?: AbortSignal; headers?: Record<string, string> }) => Promise<{
  ok: boolean;
  json(): Promise<unknown>;
}>;

export async function fetchSummaries(
  n = 5,
  timeoutMs = 4000,
  fetchImpl: FetchLike | undefined = typeof fetch === 'function' ? (fetch as unknown as FetchLike) : undefined,
): Promise<WikiSummary[]> {
  if (!fetchImpl) return [];
  const one = async (): Promise<WikiSummary | null> => {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), timeoutMs);
    try {
      const r = await fetchImpl(WIKI_RANDOM, { signal: ctl.signal, headers: { Accept: 'application/json' } });
      if (!r.ok) return null;
      return (await r.json()) as WikiSummary;
    } catch {
      return null;
    } finally {
      clearTimeout(timer);
    }
  };
  const res = await Promise.all(Array.from({ length: n }, one));
  return res.filter((x): x is WikiSummary => !!x && typeof x.extract === 'string');
}

export function makeProse(text: string, source: 'wikipedia' | 'offline', ref: string | null): GeneratedPrompt {
  return {
    kind: 'prose',
    prompt: { text, lines: wrapLines(text, LINE_WIDTH), source, source_ref: ref },
  };
}

export function offlineProsePrompt(ctx: PromptContext, nCandidates = 8): GeneratedPrompt {
  const cands: number[] = [];
  while (cands.length < Math.min(nCandidates, offlineProse.length)) {
    const i = Math.floor(ctx.rng() * offlineProse.length);
    if (!cands.includes(i)) cands.push(i);
  }
  const best = bestByScore(cands, (i) => scoreText(offlineProse[i], ctx.counts, ctx.targets)) ?? pick(ctx.rng, cands);
  return makeProse(offlineProse[best], 'offline', `offline:${best}`);
}

export interface ProseOptions {
  fetchImpl?: FetchLike;
  online?: boolean;
  nFetch?: number;
  timeoutMs?: number;
}

/** Wikipedia random summaries -> chunks -> best by coverage score; offline bank on any failure. */
export async function getProsePrompt(ctx: PromptContext, opts: ProseOptions = {}): Promise<GeneratedPrompt> {
  const online = opts.online ?? (typeof navigator === 'undefined' || navigator.onLine !== false);
  if (online) {
    const sums = await fetchSummaries(opts.nFetch ?? 5, opts.timeoutMs ?? 4000, opts.fetchImpl);
    const cands: { text: string; ref: string }[] = [];
    for (const s of sums) {
      const ref = s.content_urls?.desktop?.page ?? s.title ?? 'wikipedia';
      for (const c of chunksFromText(s.extract ?? '')) if (c.length >= 40) cands.push({ text: c, ref });
    }
    const best = bestByScore(cands, (c) => scoreText(c.text, ctx.counts, ctx.targets));
    if (best) return makeProse(best.text, 'wikipedia', best.ref);
  }
  return offlineProsePrompt(ctx);
}
