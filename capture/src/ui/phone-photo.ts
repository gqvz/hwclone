import { toDataURL } from 'qrcode';
import { btn, h } from './dom';

const ROOT = '/__hwclone_photo';
const headers = { 'X-Hwclone-Photo': '1' };

interface PhotoLink {
  receive: string;
  upload: string;
}

const LINK_KEY = 'hwclone.phone-photo';
let link: PhotoLink | undefined;
try {
  const saved = sessionStorage.getItem(LINK_KEY);
  if (saved) link = JSON.parse(saved) as PhotoLink;
} catch {
  // Links still work for the current page when session storage is unavailable.
}

function rememberLink(value?: PhotoLink): void {
  link = value;
  try {
    if (value) sessionStorage.setItem(LINK_KEY, JSON.stringify(value));
    else sessionStorage.removeItem(LINK_KEY);
  } catch {
    // Keep the in-memory link.
  }
}

export function phonePhotoReceiver(onPhoto: (file: Blob) => Promise<void>) {
  const panel = h('div', { class: 'phone-photo' });
  const status = h('p', { attrs: { role: 'status' } });
  const open = btn('Upload from phone', () => void start());
  let active: AbortController | undefined;
  let timer: number | undefined;
  panel.append(open, status);

  const stop = () => {
    active?.abort();
    active = undefined;
    window.clearTimeout(timer);
  };

  const start = async () => {
    if (active) return;
    const controller = new AbortController();
    active = controller;
    const { signal } = controller;
    open.disabled = true;
    status.textContent = 'Opening phone upload link…';
    try {
      if (!link) {
        const response = await fetch(ROOT, { method: 'POST', headers, signal });
        if (!response.ok) throw new Error('Phone upload needs the capture server.');
        rememberLink(await response.json() as PhotoLink);
      }
      const { receive, upload } = link!;
      const url = new URL('.', location.href);
      url.hash = 'photo=' + upload;
      const qr = await toDataURL(url.href, { width: 180 });
      if (signal.aborted || !panel.isConnected) return;
      panel.replaceChildren(
        h('p', { text: 'Scan with your phone on the same Wi-Fi, or open the link on your phone.' }),
        h('img', { attrs: { src: qr, alt: 'QR code for the phone upload link', width: '180', height: '180' } }),
        h('a', { class: 'phone-photo-link', text: url.href, attrs: { href: url.href, target: '_blank', rel: 'noopener' } }),
        status,
      );
      status.textContent = 'Waiting for a photo…';
      const poll = async () => {
        if (signal.aborted || !panel.isConnected) return;
        try {
          const response = await fetch(ROOT + '/receive/' + receive, { signal, cache: 'no-store' });
          if (response.status === 404) {
            rememberLink();
            stop();
            open.disabled = false;
            status.textContent = 'Phone link expired. Open a new link.';
            panel.replaceChildren(open, status);
            return;
          }
          if (!response.ok) throw new Error('Connection interrupted.');
          if (response.status !== 204) {
            const file = await response.blob();
            if (signal.aborted || !panel.isConnected) return;
            await onPhoto(file);
            if (signal.aborted || !panel.isConnected) return;
            stop();
            status.textContent = 'Photo received. Enter its width and select Extract paths.';
            panel.append(btn('Receive another photo', () => void start(), 'small'));
            return;
          }
        } catch {
          if (!signal.aborted) status.textContent = 'Connection interrupted. Retrying…';
        }
        if (!signal.aborted) timer = window.setTimeout(poll, 1200);
      };
      void poll();
    } catch (e) {
      if (signal.aborted) return;
      stop();
      open.disabled = false;
      status.textContent = (e as Error).message;
      panel.replaceChildren(open, status);
    }
  };
  return { panel, stop, resume: () => { if (link) void start(); } };
}

async function transferablePhoto(file: File): Promise<Blob> {
  if (!/^image\/hei[cf]/i.test(file.type) && !/\.hei[cf]$/i.test(file.name)) return file;
  // Some phones can decode their HEIC originals even when the laptop cannot.
  const url = URL.createObjectURL(file);
  try {
    const image = new Image();
    image.src = url;
    await image.decode();
    const scale = Math.min(1, 2400 / Math.max(image.naturalWidth, image.naturalHeight));
    const canvas = document.createElement('canvas');
    canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
    canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
    const ctx = canvas.getContext('2d');
    if (!ctx) throw new Error();
    ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
    const jpeg = await new Promise<Blob | null>(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.93));
    if (!jpeg) throw new Error();
    return jpeg;
  } catch {
    throw new Error('Your browser could not convert this HEIC photo. Take a new photo or choose a JPEG or PNG.');
  } finally {
    URL.revokeObjectURL(url);
  }
}

export function showPhonePhotoUpload(root: HTMLElement, key: string): void {
  const status = h('p', { attrs: { role: 'status' } });
  const buttons: HTMLButtonElement[] = [];
  const picker = (label: string, camera = false) => {
    const input = h('input', {
      attrs: { type: 'file', accept: 'image/*', hidden: '', ...(camera ? { capture: 'environment' } : {}) },
    });
    const choose = btn(label, () => input.click(), camera ? 'primary' : '');
    buttons.push(choose);
    input.addEventListener('change', async () => {
      const file = input.files?.[0];
      if (!file) return;
      input.value = '';
      buttons.forEach(button => { button.disabled = true; });
      status.textContent = 'Sending photo…';
      try {
        const photo = await transferablePhoto(file);
        const type = photo.type || 'application/octet-stream';
        const response = await fetch(ROOT + '/upload/' + key, {
          method: 'POST', headers: { ...headers, 'Content-Type': type }, body: photo,
        });
        if (!response.ok) throw new Error(await response.text() || 'Could not send photo.');
        status.textContent = 'Photo sent. Continue on your laptop.';
      } catch (e) {
        status.textContent = (e as Error).message;
      } finally {
        buttons.forEach(button => { button.disabled = false; });
      }
    });
    return h('span', {}, choose, input);
  };

  root.replaceChildren(h('div', { class: 'screen photo-screen' },
    h('h1', { text: 'Send handwriting photo' }),
    h('p', { class: 'hint', text: 'Photograph the prompt shown on your laptop. Keep this page open to send more photos.' }),
    h('div', { class: 'row' }, picker('Take photo', true), picker('Choose image')),
    status,
  ));
}
