export type Rng = () => number;

/** Small deterministic PRNG (mulberry32) for reproducible tests. */
export function mulberry32(seed: number): Rng {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function randInt(rng: Rng, n: number): number {
  return Math.floor(rng() * n);
}

export function pick<T>(rng: Rng, xs: readonly T[]): T {
  return xs[randInt(rng, xs.length)];
}

/** Weighted choice; weights must be >= 0 (all-zero falls back to uniform). */
export function pickWeighted<T>(rng: Rng, xs: readonly T[], weight: (x: T) => number): T {
  const ws = xs.map((x) => Math.max(0, weight(x)));
  const total = ws.reduce((a, b) => a + b, 0);
  if (total <= 0) return pick(rng, xs);
  let r = rng() * total;
  for (let i = 0; i < xs.length; i++) {
    r -= ws[i];
    if (r <= 0) return xs[i];
  }
  return xs[xs.length - 1];
}

/** Weighted sample without replacement. */
export function sampleWeighted<T>(rng: Rng, xs: readonly T[], k: number, weight: (x: T) => number): T[] {
  const pool = [...xs];
  const out: T[] = [];
  while (out.length < k && pool.length) {
    const x = pickWeighted(rng, pool, weight);
    out.push(x);
    pool.splice(pool.indexOf(x), 1);
  }
  return out;
}

export function uid(rng: Rng = Math.random): string {
  const hex = () => Math.floor(rng() * 0x10000).toString(16).padStart(4, '0');
  return `${Date.now().toString(36)}-${hex()}${hex()}`;
}
