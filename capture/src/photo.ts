import type { Pt, Stroke } from './types';

const DIRECTIONS = [[0, -1], [1, -1], [1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1]];

export function tracePhoto(image: ImageData, threshold: number): Stroke[] {
  const { width, height, data } = image;
  // Leave a blank border so the thinning pass can handle ink at the image edge.
  const stride = width + 2;
  const mask = new Uint8Array(stride * (height + 2));
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const gray = 0.2126 * data[i] + 0.7152 * data[i + 1] + 0.0722 * data[i + 2];
      mask[(y + 1) * stride + x + 1] = Number(255 - (255 - gray) * data[i + 3] / 255 < threshold);
    }
  }
  const offsets = DIRECTIONS.map(([x, y]) => y * stride + x);

  // Zhang–Suen thinning removes the ink edges while preserving connected paths.
  let changed: boolean;
  const neighbors = new Uint8Array(8);
  const marked = new Uint8Array(mask.length);
  let iterations = 0;
  do {
    changed = false;
    for (let pass = 0; pass < 2; pass++) {
      const remove: number[] = [];
      for (let i = stride + 1; i < mask.length - stride - 1; i++) {
        if (!mask[i]) continue;
        let count = 0;
        let transitions = 0;
        for (let k = 0; k < 8; k++) {
          neighbors[k] = mask[i + offsets[k]];
          count += neighbors[k];
        }
        if (count < 2 || count > 6) continue;
        for (let k = 0; k < 8; k++) {
          if (!neighbors[k] && neighbors[(k + 1) % 8]) transitions++;
        }
        if (transitions !== 1) continue;
        const [n, , e, , s, , w] = neighbors;
        if (pass === 0 ? (n && e && s) || (e && s && w) : (n && e && w) || (n && s && w)) continue;
        remove.push(i);
        marked[i] = 1;
      }
      for (const i of remove) {
        // Keep one pixel if the pass would erase a tiny isolated island.
        const keep = offsets.every(offset => !mask[i + offset] || (marked[i + offset] && offset > 0));
        if (!keep) mask[i] = 0;
      }
      for (const i of remove) marked[i] = 0;
      changed ||= remove.length > 0;
    }
    if (changed && ++iterations >= 64) {
      throw new Error('Large dark area detected. Lower the threshold or crop out shadows and paper edges.');
    }
  } while (changed);

  const graph = new Map<number, number[]>();
  mask.forEach((ink, i) => {
    if (!ink) return;
    graph.set(i, offsets.flatMap((offset, k) => {
      if (!mask[i + offset]) return [];
      // A diagonal is redundant if either intervening orthogonal connection exists.
      if (k % 2 && (mask[i + offsets[k - 1]] || mask[i + offsets[(k + 1) % 8]])) return [];
      return [i + offset];
    }));
  });

  const xy = (i: number) => [i % stride - 1, Math.floor(i / stride) - 1];
  const continuations = new Map<number, Map<number, number>>();
  for (const [center, arms] of graph) {
    if (arms.length < 3) continue;
    const [cx, cy] = xy(center);
    const directions = arms.map(arm => {
      let previous = center;
      let end = arm;
      for (let step = 0; step < 5 && graph.get(end)!.length === 2; step++) {
        const next = graph.get(end)!.find(i => i !== previous)!;
        if (next === center) break;
        previous = end;
        end = next;
      }
      const [x, y] = xy(end);
      const length = Math.hypot(x - cx, y - cy);
      return [(x - cx) / length, (y - cy) / length];
    });
    const pairs = arms.flatMap((a, i) => arms.slice(i + 1).map((b, j) => {
      const [x, y] = directions[i + j + 1];
      return { a, b, dot: x * directions[i][0] + y * directions[i][1] };
    })).sort((a, b) => a.dot - b.dot);
    const next = new Map<number, number>();
    for (const { a, b, dot } of pairs) {
      if (dot > -0.65 || next.has(a) || next.has(b)) continue;
      next.set(a, b);
      next.set(b, a);
    }
    continuations.set(center, next);
  }

  const visited = new Set<number>();
  const edge = (a: number, b: number) => Math.min(a, b) * mask.length + Math.max(a, b);
  const strokes: Stroke[] = [];
  const addStroke = (path: number[]) => {
    const points: Pt[] = path.map(i => {
      const [x, y] = xy(i);
      return [x, y, 0, 0.5];
    });
    strokes.push({ id: strokes.length, pointer_type: 'pen', pressure_reported: false, points });
  };
  const follow = (start: number, next: number) => {
    const path = [start];
    let previous = start;
    let current: number | undefined = next;
    while (current !== undefined && !visited.has(edge(previous, current))) {
      visited.add(edge(previous, current));
      path.push(current);
      const arms: number[] = graph.get(current)!;
      const onward: number | undefined = arms.length === 2
        ? arms.find(i => i !== previous)
        : continuations.get(current)?.get(previous);
      previous = current;
      current = onward;
    }
    addStroke(path);
  };
  for (const [i, arms] of graph) {
    if (!arms.length) addStroke([i]);
    if (arms.length === 2) continue;
    for (const j of arms) {
      if (!continuations.get(i)?.has(j) && !visited.has(edge(i, j))) follow(i, j);
    }
  }
  // Closed loops have no endpoint.
  for (const [i, arms] of graph) {
    for (const j of arms) if (!visited.has(edge(i, j))) follow(i, j);
  }
  return strokes;
}
