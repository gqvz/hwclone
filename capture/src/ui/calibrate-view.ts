import { CARD_WIDTH_MM, pxPerMmFromCardWidth } from '../calibrate';
import { DEFAULT_PX_PER_MM } from '../settings';
import { btn, h } from './dom';

/** Full-screen calibration: drag the handle until the rectangle matches a credit card's width. */
export function showCalibration(root: HTMLElement, currentPxPerMm: number, onDone: (pxPerMm: number | null) => void): void {
  let width = Math.round(CARD_WIDTH_MM * (currentPxPerMm || DEFAULT_PX_PER_MM));
  const rect = h('div', { class: 'card-rect' });
  const handle = h('div', { class: 'card-handle', text: '↔' });
  rect.append(h('div', { class: 'card-label', text: 'Credit card (85.6 mm wide)' }), handle);
  const readout = h('div', { class: 'readout' });
  const apply = () => {
    width = Math.max(80, Math.min(window.innerWidth - 24, width));
    rect.style.width = width + 'px';
    rect.style.height = Math.round(width / 1.586) + 'px';
    readout.textContent = `${width} px = 85.6 mm  ->  ${(width / CARD_WIDTH_MM).toFixed(3)} px/mm`;
  };
  let startX = 0, startW = 0, drag = false;
  handle.style.touchAction = 'none';
  handle.addEventListener('pointerdown', (e) => {
    drag = true;
    startX = e.clientX;
    startW = width;
    handle.setPointerCapture(e.pointerId);
    e.preventDefault();
  });
  handle.addEventListener('pointermove', (e) => {
    if (!drag) return;
    width = Math.round(startW + (e.clientX - startX));
    apply();
  });
  const end = () => (drag = false);
  handle.addEventListener('pointerup', end);
  handle.addEventListener('pointercancel', end);
  const step = (d: number) => () => {
    width += d;
    apply();
  };
  root.replaceChildren(
    h('div', { class: 'screen calib' },
      h('h2', { text: 'Calibrate screen size' }),
      h('p', { text: 'Lay a credit card flat on the screen, along the rectangle. Drag the handle (or use the buttons) until the rectangle is exactly as wide as the card.' }),
      rect,
      readout,
      h('div', { class: 'row' }, btn('-1 px', step(-1)), btn('+1 px', step(1)), btn('-5 px', step(-5)), btn('+5 px', step(5))),
      h('div', { class: 'row' },
        btn('Cancel', () => onDone(null)),
        btn('Use this size', () => onDone(pxPerMmFromCardWidth(width)), 'primary'),
      ),
    ),
  );
  apply();
}
