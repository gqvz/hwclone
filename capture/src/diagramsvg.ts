// Reference rendering (inline SVG strings, DOM independent) of what a diagram prompt asks the user to draw.
import { parseNetlist, type NetlistEntry } from './prompts/diagrams';
import type { DiagramSpec } from './types';

const ST = 'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"';

/** Horizontal two-terminal glyph from (0,0) to (L,0), body centred. */
function body2(type: string, L: number): string {
  const c = L / 2;
  switch (type) {
    case 'resistor': {
      const a = c - 20;
      let d = `M0 0 H${a}`;
      const zz = [0, -8, 8, -8, 8, -8, 0];
      zz.forEach((y, i) => (d += ` L${a + (i + 0.5) * (40 / 6)} ${y}`));
      return `<path d="${d} L${a + 40} 0 H${L}" ${ST}/>`;
    }
    case 'capacitor':
      return `<path d="M0 0 H${c - 4} M${c - 4} -12 V12 M${c + 4} -12 V12 M${c + 4} 0 H${L}" ${ST}/>`;
    case 'capacitor_polar':
      return `<path d="M0 0 H${c - 4} M${c - 4} -12 V12 M${c + 8} -12 Q${c + 2} 0 ${c + 8} 12 M${c + 5} 0 H${L} M${c - 14} -10 h6 M${c - 11} -13 v6" ${ST}/>`;
    case 'inductor': {
      const a = c - 20;
      return `<path d="M0 0 H${a} a5 8 0 0 1 10 0 a5 8 0 0 1 10 0 a5 8 0 0 1 10 0 a5 8 0 0 1 10 0 H${L}" ${ST}/>`;
    }
    case 'diode':
    case 'led':
    case 'zener': {
      const bar = type === 'zener' ? `M${c + 8} -10 l-4 -2 M${c + 8} -10 V10 l4 2` : `M${c + 8} -10 V10`;
      const arrows = type === 'led' ? `M${c - 2} -14 l8 -8 M${c + 6} -16 l8 -8` : '';
      return `<path d="M0 0 H${c - 8} M${c - 8} -10 V10 L${c + 8} 0 Z ${bar} M${c + 8} 0 H${L} ${arrows}" ${ST}/>`;
    }
    case 'vsource':
      return `<path d="M0 0 H${c - 16} M${c + 16} 0 H${L}" ${ST}/><circle cx="${c}" cy="0" r="16" ${ST}/><path d="M${c - 8} 0 h6 M${c - 5} -3 v6 M${c + 4} 0 h6" ${ST}/>`;
    case 'vsource_ac':
      return `<path d="M0 0 H${c - 16} M${c + 16} 0 H${L}" ${ST}/><circle cx="${c}" cy="0" r="16" ${ST}/><path d="M${c - 9} 0 q4.5 -9 9 0 t9 0" ${ST}/>`;
    case 'isource':
      return `<path d="M0 0 H${c - 16} M${c + 16} 0 H${L}" ${ST}/><circle cx="${c}" cy="0" r="16" ${ST}/><path d="M${c - 9} 0 H${c + 9} M${c + 3} -5 l6 5 l-6 5" ${ST}/>`;
    case 'battery':
      return `<path d="M0 0 H${c - 8} M${c - 8} -14 V14 M${c - 2} -7 V7 M${c + 4} -14 V14 M${c + 10} -7 V7 M${c + 10} 0 H${L}" ${ST}/>`;
    case 'switch':
      return `<path d="M0 0 H${c - 14} M${c + 14} 0 H${L} M${c - 14} 0 L${c + 10} -14" ${ST}/><circle cx="${c - 14}" cy="0" r="2.5" fill="currentColor"/><circle cx="${c + 14}" cy="0" r="2.5" fill="currentColor"/>`;
    case 'lamp':
      return `<path d="M0 0 H${c - 14} M${c + 14} 0 H${L} M${c - 10} -10 L${c + 10} 10 M${c - 10} 10 L${c + 10} -10" ${ST}/><circle cx="${c}" cy="0" r="14" ${ST}/>`;
    default:
      return `<path d="M0 0 H${L}" ${ST}/>`;
  }
}

function place2(type: string, x0: number, y0: number, x1: number, y1: number, label: string): string {
  const L = Math.hypot(x1 - x0, y1 - y0);
  const ang = (Math.atan2(y1 - y0, x1 - x0) * 180) / Math.PI;
  const vertical = Math.abs(x1 - x0) < 1;
  const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  const t = label ? (vertical ? `<text x="${mx + 20}" y="${my + 4}" font-size="12" fill="currentColor">${esc(label)}</text>` : `<text x="${mx}" y="${my - 22}" text-anchor="middle" font-size="12" fill="currentColor">${esc(label)}</text>`) : '';
  return `<g transform="translate(${x0} ${y0}) rotate(${ang})">${body2(type, L)}</g>${t}`;
}

const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
const dot = (x: number, y: number) => `<circle cx="${x}" cy="${y}" r="3.5" fill="currentColor"/>`;
const wire = (...pts: number[]) => `<path d="M${pts[0]} ${pts[1]} ${pts.slice(2).reduce((a, v, i) => a + (i % 2 === 0 ? ' L' : ' ') + v, '')}" ${ST}/>`;
function ground(x: number, y: number): string {
  return `<path d="M${x} ${y} V${y + 8} M${x - 12} ${y + 8} H${x + 12} M${x - 8} ${y + 13} H${x + 8} M${x - 4} ${y + 18} H${x + 4}" ${ST}/>`;
}
function svgWrap(w: number, h: number, inner: string): string {
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${w} ${h}" width="100%" style="max-height:${h}px" role="img" aria-label="reference drawing" color="currentColor">${inner}</svg>`;
}

function labelOf(e: NetlistEntry): string {
  return e.value ? `${e.name} ${e.value}` : e.name;
}

function ladder(es: NetlistEntry[]): string {
  const src = es[0];
  const two = es.slice(1);
  const chain = two.filter((e) => e.nodes[1] !== 'gnd' && e.nodes[0] !== 'gnd');
  const shunts = two.filter((e) => e.nodes[1] === 'gnd');
  const nodes = ['in', ...chain.map((e) => e.nodes[1])];
  const segW = 120, x0 = 50, yT = 40, yB = 190;
  const W = x0 + nodes.length * segW + 30;
  let s = '';
  s += place2(src.type, x0, yB, x0, yT, labelOf(src));
  const xs = new Map<string, number>();
  nodes.forEach((n, i) => xs.set(n, x0 + i * segW));
  chain.forEach((e, i) => (s += place2(e.type, xs.get(nodes[i])!, yT, xs.get(nodes[i + 1])!, yT, labelOf(e))));
  s += wire(x0, yB - 0, x0 + (nodes.length - 1) * segW + 30, yB).replace('M' + x0 + ' ' + yB, `M${x0} ${yB}`);
  // fix source orientation: source drawn bottom->top, wire bottom rail
  for (const e of shunts) {
    const x = xs.get(e.nodes[0]) ?? x0 + (nodes.length - 1) * segW;
    s += place2(e.type, x, yT, x, yB, labelOf(e));
    const deg = [...chain.filter((c) => c.nodes[0] === e.nodes[0] || c.nodes[1] === e.nodes[0])].length;
    if (deg >= 2) s += dot(x, yT);
  }
  const last = (nodes.length - 1) * segW + x0;
  s += wire(last, yT, last + 30, yT);
  s += ground(x0 + 60, yB);
  return svgWrap(W, 230, s);
}

function amp(es: NetlistEntry[]): string {
  const q = es.find((e) => ['npn', 'pnp', 'nmos'].includes(e.type))!;
  const rs = es.filter((e) => e.type === 'resistor');
  const pnp = q.type === 'pnp';
  const [rIn, rTop, rBot] = [rs.find((r) => r.nodes.includes('in'))!, rs.find((r) => r.nodes.includes(pnp ? 'vcc' : 'vcc')) ?? rs[0], rs.find((r) => r.nodes.includes('gnd')) ?? rs[1]];
  let s = '';
  const qx = 170, qy = 115;
  // transistor symbol: base bar + circle + collector/emitter
  s += `<circle cx="${qx + 12}" cy="${qy}" r="28" ${ST}/>`;
  s += `<path d="M${qx} ${qy - 16} V${qy + 16} M${qx} ${qy - 8} L${qx + 24} ${qy - 24} V${qy - 40} M${qx} ${qy + 8} L${qx + 24} ${qy + 24} V${qy + 40}" ${ST}/>`;
  if (q.type !== 'nmos') s += `<path d="M${qx + 14} ${qy + 18} l${pnp ? -2 : 7} ${pnp ? 8 : 1} " ${ST}/>`;
  s += place2('resistor', 40, qy, qx, qy, rIn.name + (rIn.value ? ' ' + rIn.value : ''));
  const topNode = pnp ? rBot : rTop;
  const botNode = pnp ? rTop : rBot;
  const xr = qx + 24;
  s += place2('resistor', xr, 20, xr, qy - 40, labelOf(pnp ? botNode : topNode));
  s += place2('resistor', xr, qy + 40, xr, 215, labelOf(pnp ? topNode : botNode));
  s += `<text x="${qx + 60}" y="${qy + 4}" font-size="12" fill="currentColor">${esc(q.name)}</text>`;
  s += wire(xr, 20, xr + 90, 20) + `<text x="${xr + 95}" y="24" font-size="12" fill="currentColor">${pnp ? 'GND' : '+Vcc'}</text>`;
  s += ground(xr, 215);
  return svgWrap(330, 250, s);
}

function opampSvg(es: NetlistEntry[]): string {
  const [vin, r1, r2] = [es.find((e) => e.type === 'vsource'), es.filter((e) => e.type === 'resistor')[0], es.filter((e) => e.type === 'resistor')[1]];
  const ox = 170, oy = 110;
  let s = '';
  s += `<path d="M${ox} ${oy - 45} V${oy + 45} L${ox + 80} ${oy} Z" ${ST}/>`;
  s += `<text x="${ox + 8}" y="${oy - 14}" font-size="14" fill="currentColor">-</text><text x="${ox + 8}" y="${oy + 26}" font-size="14" fill="currentColor">+</text>`;
  s += place2('resistor', 40, oy - 20, ox, oy - 20, r1 ? labelOf(r1) : 'R1');
  s += wire(ox + 80, oy, ox + 130, oy, ox + 130, oy - 70, ox + 75, oy - 70);
  s += wire(ox - 30, oy - 70, ox - 30, oy - 20);
  s += place2('resistor', ox - 30, oy - 70, ox + 110, oy - 70, r2 ? labelOf(r2) : 'R2');
  s += dot(ox - 30, oy - 20);
  s += wire(ox, oy + 20, ox - 30, oy + 20, ox - 30, oy + 60) + ground(ox - 30, oy + 60);
  s += place2('vsource', 20, oy + 50, 20, oy - 20, vin ? labelOf(vin) : 'V1');
  return svgWrap(340, 230, s);
}

export function circuitSvg(netlist: string): string {
  const es = parseNetlist(netlist);
  if (!es.length) return '';
  if (es.some((e) => e.type === 'opamp')) return opampSvg(es);
  if (es.some((e) => ['npn', 'pnp', 'nmos'].includes(e.type))) return amp(es);
  return ladder(es);
}

function curveFn(id: string): (u: number) => number {
  // u in [0,1] -> y in [0,1] (screen-up normalized)
  switch (id) {
    case 'sin': return (u) => 0.5 + 0.4 * Math.sin(u * 4 * Math.PI);
    case 'cos': return (u) => 0.5 + 0.4 * Math.cos(u * 4 * Math.PI);
    case 'parabola': return (u) => 0.1 + 0.8 * (2 * u - 1) ** 2;
    case 'exp-decay': return (u) => 0.08 + 0.85 * Math.exp(-4 * u);
    case 'exp-growth': return (u) => 0.08 + 0.85 * ((Math.exp(3.5 * u) - 1) / (Math.exp(3.5) - 1));
    default: return (u) => 0.15 + 0.7 * u;
  }
}

export function graphSvg(spec: DiagramSpec): string {
  const els = spec.elements ?? [];
  const W = 300, H = 200, x0 = 40, y0 = 170, x1 = 280, y1 = 20;
  const curve = (els.find((e) => e.startsWith('curve:')) ?? 'curve:line').slice(6);
  const xl = els.find((e) => e.startsWith('xlabel:'))?.slice(7) ?? 'x';
  const yl = els.find((e) => e.startsWith('ylabel:'))?.slice(7) ?? 'y';
  const midAxis = curve === 'sin' || curve === 'cos';
  const ax = midAxis ? (y0 + y1) / 2 : y0;
  let s = '';
  if (els.includes('grid')) for (let i = 1; i <= 4; i++) s += `<path d="M${x0 + (i * (x1 - x0)) / 5} ${y1} V${y0} M${x0} ${y0 - (i * (y0 - y1)) / 5} H${x1}" stroke="currentColor" stroke-opacity=".2"/>`;
  s += `<path d="M${x0} ${ax} H${x1} m-7 -4 l7 4 l-7 4 M${x0} ${y0} V${y1} m-4 7 l4 -7 l4 7" ${ST}/>`;
  for (let i = 1; i <= 4; i++) {
    const tx = x0 + (i * (x1 - x0 - 10)) / 4.2;
    s += `<path d="M${tx} ${ax - 4} V${ax + 4}" ${ST}/>`;
    const ty = y0 - (i * (y0 - y1 - 10)) / 4.2;
    s += `<path d="M${x0 - 4} ${ty} H${x0 + 4}" ${ST}/>`;
  }
  const f = curveFn(curve);
  let d = '';
  for (let i = 0; i <= 80; i++) {
    const u = i / 80;
    d += `${i ? 'L' : 'M'}${(x0 + 6 + u * (x1 - x0 - 20)).toFixed(1)} ${(y0 - f(u) * (y0 - y1)).toFixed(1)} `;
  }
  s += `<path d="${d}" ${ST} stroke="#d9480f"/>`;
  s += `<text x="${x1 - 4}" y="${ax + 18}" text-anchor="end" font-size="13" fill="currentColor">${esc(xl)}</text><text x="${x0 - 12}" y="${y1 + 4}" text-anchor="end" font-size="13" fill="currentColor">${esc(yl)}</text>`;
  return svgWrap(W, H, s);
}

export function diagramSvg(spec: DiagramSpec): string {
  if (spec.type === 'graph') return graphSvg(spec);
  if (spec.netlist) return circuitSvg(spec.netlist);
  const components = (spec.components ?? []).map(({ type }, i) => {
    const x = i * 90 + 10;
    if (type === 'ground') return ground(x + 35, 16);
    if (type === 'junction') return dot(x + 35, 25);
    return place2(type, x, 25, x + 70, 25, '');
  });
  return components.length ? svgWrap(components.length * 90, 50, components.join('')) : '';
}
