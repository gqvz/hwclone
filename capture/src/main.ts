import 'katex/dist/katex.min.css';
import './style.css';
import { App } from './app';

const root = document.getElementById('app')!;
new App(root).init().catch((e) => {
  root.textContent = 'Failed to start: ' + (e as Error).message;
});
