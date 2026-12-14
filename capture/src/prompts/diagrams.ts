import { pick, pickWeighted, randInt, sampleWeighted, type Rng } from '../rng';
import type { Counts } from '../coverage';
import type { DiagramSpec, Targets, Vocab } from '../types';
import type { GeneratedPrompt, PromptContext } from './types';

export interface NetlistEntry {
  name: string;
  type: string; // vocab component id
  nodes: string[];
  value?: string;
}

const PREFIX_ORDER: [string, string][] = [
  // longest prefixes first
  ['VAC', 'vsource_ac'],
  ['LED', 'led'],
  ['GND', 'ground'],
  ['CP', 'capacitor_polar'],
  ['DZ', 'zener'],
  ['SW', 'switch'],
  ['LP', 'lamp'],
  ['QP', 'pnp'],
  ['OA', 'opamp'],
  ['R', 'resistor'],
  ['C', 'capacitor'],
  ['L', 'inductor'],
  ['D', 'diode'],
  ['V', 'vsource'],
  ['I', 'isource'],
  ['B', 'battery'],
  ['Q', 'npn'],
  ['M', 'nmos'],
  ['U', 'opamp'],
];

/** Parse the PLAN §4 circuit DSL (one component per line or ';'-separated). */
export function parseNetlist(src: string): NetlistEntry[] {
  const out: NetlistEntry[] = [];
  for (const line of src.split(/[\n;]/)) {
    const toks = line.trim().split(/\s+/).filter(Boolean);
    if (toks.length < 3) continue;
    const name = toks[0];
    const type = PREFIX_ORDER.find(([p]) => name.toUpperCase().startsWith(p))?.[1];
    if (!type) continue;
    const rest = toks.slice(1).filter((t) => !t.startsWith('@'));
    const isNode = (t: string) => /^[A-Za-z_][A-Za-z0-9_+-]*$/.test(t) || t === '0';
    const nodes: string[] = [];
    let value: string | undefined;
    for (const t of rest) {
      if (isNode(t) && value === undefined && nodes.length < (type === 'opamp' || type === 'npn' || type === 'pnp' || type === 'nmos' ? 3 : 2)) nodes.push(t);
      else value = value ? value + ' ' + t : t;
    }
    out.push({ name, type, nodes, value });
  }
  return out;
}

const TWO_TERM = ['resistor', 'capacitor', 'capacitor_polar', 'inductor', 'diode', 'led', 'zener', 'switch', 'lamp'];
const SOURCES = ['vsource', 'vsource_ac', 'battery', 'isource'];
const PREFIX: Record<string, string> = {
  resistor: 'R', capacitor: 'C', capacitor_polar: 'CP', inductor: 'L', diode: 'D', led: 'LED', zener: 'DZ',
  switch: 'SW', lamp: 'LP', vsource: 'V', vsource_ac: 'VAC', battery: 'B', isource: 'I',
  npn: 'Q', pnp: 'QP', nmos: 'M', opamp: 'U',
};
const VALUES: Record<string, string[]> = {
  resistor: ['100', '1k', '4.7k', '10k', '47k'],
  capacitor: ['10n', '100n', '1u', '10u'],
  capacitor_polar: ['10u', '100u', '470u'],
  inductor: ['1m', '10m', '100u'],
  vsource: ['5V', '9V', '12V', '3.3V'],
  vsource_ac: ['1V', '5V'],
  battery: ['1.5V', '9V'],
  isource: ['1mA', '10mA'],
};

function needWeight(counts: Counts, targets: Targets) {
  return (id: string) => 0.3 + Math.max(0, targets.component_repeat_target - (counts.components.get(id) ?? 0));
}

function fmt(type: string, idx: Map<string, number>): string {
  const p = PREFIX[type];
  const n = (idx.get(p) ?? 0) + 1;
  idx.set(p, n);
  return `${p}${n}`;
}

export interface CircuitBuild {
  netlist: string;
  components: { type: string; label: string | null }[];
  template: 'ladder' | 'bjt' | 'mos' | 'pnp' | 'opamp';
}

export function buildCircuit(rng: Rng, counts: Counts, targets: Targets, forceTemplate?: CircuitBuild['template']): CircuitBuild {
  const w = needWeight(counts, targets);
  const idx = new Map<string, number>();
  const lines: string[] = [];
  const comps: { type: string; label: string | null }[] = [];
  const add = (type: string, nodes: string[], label?: string) => {
    const name = fmt(type, idx);
    const vals = VALUES[type];
    const value = label ?? (vals ? pick(rng, vals) : '');
    lines.push(`${name} ${nodes.join(' ')}${value ? ' ' + value : ''}`);
    comps.push({ type, label: name });
    return name;
  };
  const tplW: [CircuitBuild['template'], number][] = [
    ['ladder', 2],
    ['bjt', w('npn') * 1.2],
    ['pnp', w('pnp') * 1.2],
    ['mos', w('nmos') * 1.2],
    ['opamp', w('opamp') * 1.5],
  ];
  const template = forceTemplate ?? pickWeighted(rng, tplW, (x) => x[1])[0];

  if (template === 'ladder') {
    add(pickWeighted(rng, SOURCES, w), ['in', 'gnd']);
    const nSeries = 1 + randInt(rng, 3);
    const nodes = ['in'];
    for (let i = 1; i <= nSeries; i++) nodes.push(i === nSeries ? 'out' : `n${i}`);
    for (let i = 0; i < nSeries; i++) add(pickWeighted(rng, TWO_TERM, w), [nodes[i], nodes[i + 1]]);
    const nShunt = 1 + randInt(rng, 2);
    const shuntNodes = sampleWeighted(rng, nodes.slice(1), Math.min(nShunt, nodes.length - 1), () => 1);
    for (const n of shuntNodes) add(pickWeighted(rng, TWO_TERM, w), [n, 'gnd']);
  } else if (template === 'opamp') {
    add('vsource', ['in', 'gnd']);
    add('resistor', ['in', 'inn']);
    add('resistor', ['inn', 'out']);
    add('opamp', ['gnd', 'inn', 'out'], '');
  } else {
    const t = template === 'bjt' ? 'npn' : template === 'pnp' ? 'pnp' : 'nmos';
    if (t === 'pnp') {
      add('vsource', ['vcc', 'gnd'], '9V');
      add('resistor', ['vcc', 'e']);
      add(t, ['b', 'c', 'e'], '');
      add('resistor', ['c', 'gnd']);
      add('resistor', ['in', 'b']);
    } else {
      add('vsource', ['vcc', 'gnd'], '9V');
      add('resistor', ['vcc', 'c']);
      add(t, ['b', 'c', 'e'], '');
      add('resistor', ['e', 'gnd']);
      add('resistor', ['in', 'b']);
    }
  }
  comps.push({ type: 'ground', label: null }, { type: 'wire', label: null });
  // junction dots where >= 3 terminals meet
  const deg = new Map<string, number>();
  for (const e of parseNetlist(lines.join('\n'))) for (const n of e.nodes) deg.set(n, (deg.get(n) ?? 0) + 1);
  if ([...deg].some(([n, d]) => n !== 'gnd' && d >= 3)) comps.push({ type: 'junction', label: null });
  return { netlist: lines.join('\n'), components: comps, template };
}

export function circuitSpec(rng: Rng, counts: Counts, targets: Targets, forceTemplate?: CircuitBuild['template']): DiagramSpec {
  const b = buildCircuit(rng, counts, targets, forceTemplate);
  return {
    type: 'circuit',
    instructions:
      'Draw this circuit schematic the way you normally would. Draw each component symbol, join them with straight wires, ' +
      'put a dot where three or more wires meet, and write the labels (R1, C1, ...) next to the parts.',
    components: b.components,
    netlist: b.netlist,
    elements: [],
  };
}

const CURVES: { id: string; expr: string; yRange: string }[] = [
  { id: 'sin', expr: 'y = sin(x)', yRange: '-1..1' },
  { id: 'cos', expr: 'y = cos(x)', yRange: '-1..1' },
  { id: 'parabola', expr: 'y = x^2', yRange: '0..4' },
  { id: 'exp-decay', expr: 'y = e^(-x)', yRange: '0..1' },
  { id: 'line', expr: 'y = 2x + 1', yRange: '-2..6' },
  { id: 'exp-growth', expr: 'y = e^x', yRange: '0..8' },
];
const AXIS_LABELS: [string, string][] = [['x', 'y'], ['t', 'V'], ['t', 'i'], ['x', 'f(x)'], ['t', 'x'], ['f', 'A']];

export function graphSpec(rng: Rng): DiagramSpec {
  const curve = pick(rng, CURVES);
  const [xl, yl] = pick(rng, AXIS_LABELS);
  const elements = ['axes', 'arrowheads', 'ticks', `curve:${curve.id}`, `xlabel:${xl}`, `ylabel:${yl}`];
  if (rng() < 0.3) elements.push('grid');
  return {
    type: 'graph',
    instructions:
      `Draw a graph: x axis and y axis with arrowheads, about 4 tick marks on each axis, the curve ${curve.expr} ` +
      `across the plot, and label the axes "${xl}" and "${yl}".` + (elements.includes('grid') ? ' Add a light grid.' : ''),
    components: [],
    netlist: null,
    elements,
  };
}

export function diagramPrompt(ctx: PromptContext, type?: DiagramSpec['type']): GeneratedPrompt {
  const { rng, counts, targets, vocab } = ctx;
  const circuitNeed = vocab.components.reduce(
    (a, c) => a + Math.max(0, targets.component_repeat_target - (counts.components.get(c.id) ?? 0)),
    0,
  );
  const chosen = type ?? (rng() < Math.min(0.85, 0.35 + circuitNeed / (vocab.components.length * targets.component_repeat_target))
    ? 'circuit' : 'graph');
  const spec = chosen === 'circuit' ? circuitSpec(rng, counts, targets) : graphSpec(rng);
  return {
    kind: 'diagram',
    prompt: { text: spec.instructions, diagram: spec, source: 'generator', source_ref: null },
  };
}

export function componentPrompt(ctx: PromptContext): GeneratedPrompt {
  const { rng, counts, targets } = ctx;
  const ids = sampleWeighted(rng, [...TWO_TERM, ...SOURCES, 'ground', 'junction'], 4, needWeight(counts, targets));
  const instructions = 'Draw each component once, left to right, with a gap between the components.';
  return {
    kind: 'diagram',
    prompt: {
      text: instructions,
      source: 'generator',
      diagram: {
        type: 'circuit',
        instructions,
        components: ids.map(type => ({ type })),
      },
    },
  };
}

export type { Vocab };
