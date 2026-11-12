type Child = Node | string | null | undefined | false;
interface Props {
  class?: string;
  text?: string;
  html?: string;
  attrs?: Record<string, string>;
  on?: Partial<{ [K in keyof HTMLElementEventMap]: (e: HTMLElementEventMap[K]) => void }>;
}

export function h<K extends keyof HTMLElementTagNameMap>(tag: K, props: Props = {}, ...children: Child[]): HTMLElementTagNameMap[K] {
  const e = document.createElement(tag);
  if (props.class) e.className = props.class;
  if (props.text !== undefined) e.textContent = props.text;
  if (props.html !== undefined) e.innerHTML = props.html;
  for (const [k, v] of Object.entries(props.attrs ?? {})) e.setAttribute(k, v);
  for (const [k, fn] of Object.entries(props.on ?? {})) e.addEventListener(k, fn as EventListener);
  for (const c of children) if (c) e.append(c);
  return e;
}

export function btn(label: string, onClick: () => void, cls = ''): HTMLButtonElement {
  return h('button', { class: 'btn ' + cls, text: label, attrs: { type: 'button' }, on: { click: onClick } });
}

let toastTimer = 0;
export function toast(msg: string, ms = 2600): void {
  let t = document.getElementById('toast');
  if (!t) {
    t = h('div', { attrs: { id: 'toast', role: 'status' } });
    document.body.appendChild(t);
  }
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = window.setTimeout(() => t!.classList.remove('show'), ms);
}

export function download(filename: string, text: string, mime = 'application/json'): void {
  const url = URL.createObjectURL(new Blob([text], { type: mime }));
  const a = h('a', { attrs: { href: url, download: filename } });
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
