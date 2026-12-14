import 'katex/dist/katex.min.css';
import './style.css';
import { App } from './app';
import { showPhonePhotoUpload } from './ui/phone-photo';

const root = document.getElementById('app')!;
const uploadKey = /^#photo=([0-9a-f]{32})$/.exec(location.hash)?.[1];
if (uploadKey) {
  showPhonePhotoUpload(root, uploadKey);
} else {
  new App(root).init().catch((e) => {
    root.textContent = 'Failed to start: ' + (e as Error).message;
  });
}
