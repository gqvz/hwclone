import { expect, it, vi } from 'vitest';
import { InkCanvas } from '../src/canvas';

it('scrolls with two fingers and resumes writing after both lift', () => {
  const screen = document.createElement('div');
  const host = document.createElement('div');
  screen.append(host);
  Object.defineProperties(screen, {
    clientHeight: { value: 300 },
    scrollHeight: { value: 650 },
  });
  const ink = new InkCanvas(host);
  ink.scrollContainer = screen;
  ink.canvas.setPointerCapture = vi.fn();
  const send = (event: string, pointerId: number, clientY: number, pointerType = 'touch') => {
    ink.canvas.dispatchEvent(new PointerEvent(event, { pointerId, clientY, pointerType }));
  };

  try {
    send('pointerdown', 1, 200);
    expect(ink.recorder.livePoints).toHaveLength(1);
    send('pointerdown', 2, 210);
    expect(ink.recorder.livePoints).toBeNull();
    send('pointermove', 1, 160);
    send('pointermove', 2, 170);
    expect(screen.scrollTop).toBe(40);
    send('pointerup', 2, 170);
    send('pointermove', 1, 140);
    send('pointerup', 1, 140);
    expect(screen.scrollTop).toBe(40);
    expect(ink.recorder.strokes).toHaveLength(0);

    send('pointerdown', 3, 120);
    send('pointerup', 3, 120);
    send('pointerdown', 4, 140, 'pen');
    send('pointerup', 4, 140, 'pen');
    expect(ink.recorder.strokes.map(stroke => stroke.pointer_type)).toEqual(['touch', 'pen']);
  } finally {
    ink.destroy();
  }
});

it('pans the tag view in both directions without selecting a stroke', () => {
  const ink = new InkCanvas(document.createElement('div'));
  ink.canvas.setPointerCapture = vi.fn();
  ink.width = ink.height = 100;
  ink.viewSize = { width: 200, height: 200 };
  const selected = vi.fn();
  const cancel = vi.fn();
  ink.view = { up: selected, cancel };
  const send = (event: string, pointerId: number, x: number, y: number) => {
    ink.canvas.dispatchEvent(new PointerEvent(event, {
      pointerId, clientX: x, clientY: y, pointerType: 'touch',
    }));
  };

  try {
    send('pointerdown', 1, 60, 70);
    send('pointerdown', 2, 70, 80);
    send('pointermove', 1, 40, 40);
    send('pointermove', 2, 50, 50);
    send('pointerup', 1, 40, 40);
    send('pointerup', 2, 50, 50);
    expect(cancel).toHaveBeenCalledOnce();
    expect(selected).not.toHaveBeenCalled();

    send('pointerdown', 3, 10, 10);
    send('pointerup', 3, 10, 10);
    expect(selected).toHaveBeenCalledWith(30, 40);
  } finally {
    ink.destroy();
  }
});
