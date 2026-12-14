import { attach } from './media.js';

// The hero samples the rendered point-cloud movie. Scrubbing follows its recorded
// camera path. The paired player below shows the original, unstyled frames.
export function projection(root, poster) {
  const canvas = root.querySelector('canvas');
  const range = root.querySelector('input');
  const context = canvas.getContext('2d');
  const label = root.querySelector('span');
  const frame = document.createElement('canvas');
  frame.width = 860;
  frame.height = 432;
  const input = frame.getContext('2d', { willReadFrequently: true });
  const view = context.createImageData(canvas.width, canvas.height);
  const still = new Image();
  let video;

  function render(source) {
    const scale = (source.videoWidth || source.naturalWidth) / 1568;
    input.drawImage(source, 282 * scale, 0, frame.width * scale, frame.height * scale,
      0, 0, frame.width, frame.height);
    const image = input.getImageData(0, 0, frame.width, frame.height);
    const pixels = image.data;
    const output = view.data;
    output.fill(0);
    // Keep the particle pattern fixed between frames, including the sparse outer halo.
    let seed = 123;
    const noise = () => ((seed = Math.imul(seed, 1664525) + 1013904223 | 0) >>> 0) / 4294967296;
    for (let i = 0; i < pixels.length; i += 4) {
      const x = i / 4 % frame.width;
      const y = Math.floor(i / 4 / frame.width);
      const r = pixels[i], g = pixels[i + 1], b = pixels[i + 2];
      const scatter = noise();
      const dx = noise() - 0.5;
      const dy = noise() - 0.5;
      const light = noise();
      // The source render has a uniform neutral gray background.
      if (Math.abs(r - 126) + Math.abs(g - 126) + Math.abs(b - 126) < 24) {
        pixels[i + 3] = 0;
        continue;
      }
      const spread = scatter < 0.76 ? 2 : 5 + Math.pow((scatter - 0.76) / 0.24, 3) * 580;
      const px = Math.round((x - 430) * 2.02 + 840 + dx * spread);
      const py = Math.round(y * 2.02 + 122 + dy * spread);
      if (px < 0 || px >= canvas.width - 1 || py < 0 || py >= canvas.height - 1) continue;
      const pos = (py * canvas.width + px) * 4;
      const intensity = 0.8 + light * 0.66;
      const alpha = scatter < 0.76 ? 186 : 80 + light * 170;
      for (const offset of [pos, pos + 4, pos + canvas.width * 4, pos + canvas.width * 4 + 4]) {
        output[offset] = r * intensity;
        output[offset + 1] = g * intensity;
        output[offset + 2] = b * intensity;
        output[offset + 3] = offset === pos || light > 0.6 ? alpha : alpha * 0.55;
      }
    }
    context.putImageData(view, 0, 0);
    input.putImageData(image, 0, 0);
    context.save();
    context.globalCompositeOperation = 'destination-over';
    context.globalAlpha = 0.83;
    context.drawImage(frame, 840 - 430 * 2.02, 122, frame.width * 2.02, frame.height * 2.02);
    context.restore();
  }

  still.onload = () => { if (!video?.videoWidth) render(still); };
  still.src = poster;
  function seek() {
    if (video.seeking || !video.readyState) return;
    const target = range.valueAsNumber / 10;
    if (Math.abs(video.currentTime - target) > 0.04) video.currentTime = target;
    else render(video);
  }
  range.oninput = () => {
    if (!video) {
      video = document.createElement('video');
      video.playsInline = video.muted = true;
      video.crossOrigin = 'anonymous';
      video.onloadeddata = video.onseeked = seek;
      attach(video, 'fantasyworld/pc_3', label);
    }
    seek();
  };
}
