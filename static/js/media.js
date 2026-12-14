const base = 'https://amap-cvlab.oss-cn-zhangjiakou.aliyuncs.com/github/fantasy-world-20261214/';
const sources = new WeakMap();

export function release(video) {
  const session = sources.get(video);
  if (!session) return;
  sources.delete(video);
  session.abort();
  video.pause();
  session.hls?.destroy();
  video.removeAttribute('src');
  video.load();
}

function original(key) {
  if (key === 'film') return './assets/fantasyworld/FantasyWorld-1.0-480p.mp4';
  const name = key.replace(/depth_(\d+)$/, (_, n) => n === '0' ? 'depth' : `depth (${n})`);
  return `./assets/${name}.mp4`;
}

// Each video owns one HLS session. Replacing a scene releases its buffers and listeners.
export function attach(video, key, status, quality) {
  release(video);
  const session = new AbortController();
  const { signal } = session;
  sources.set(video, session);
  const url = base + key + '/master.m3u8';
  const Hls = window.Hls;
  const active = () => !signal.aborted;
  if (quality) quality.parentElement.hidden = true;

  function fail() {
    if (active()) status.textContent = 'Unable to load this video. Check your connection and try again.';
  }

  function fallback() {
    if (!active()) return;
    const resume = !video.paused;
    const time = video.currentTime;
    session.hls?.destroy();
    session.hls = null;
    if (quality) quality.parentElement.hidden = true;
    video.addEventListener('error', fail, { once: true, signal });
    video.src = original(key);
    if (time) video.currentTime = time;
    if (resume) play(video);
  }

  if (Hls?.isSupported()) {
    // A single low-quality first segment can span most of a short scene.
    const connection = navigator.connection;
    const hls = new Hls({
      startLevel: -1,
      testBandwidth: false,
      abrEwmaDefaultEstimate: connection?.saveData ? 400000 :
        Math.min(connection?.downlink ?? 2.5, 5) * 1000000,
      maxBufferLength: 12,
      maxMaxBufferLength: 18,
      backBufferLength: 12
    });
    session.hls = hls;
    if (quality) {
      hls.on(Hls.Events.MANIFEST_PARSED, (_, { levels }) => {
        if (!active() || levels.length < 2) return;
        quality.replaceChildren(new Option('Auto', '-1'), ...levels.map((level, i) =>
          new Option(`${level.height}p`, i)));
        quality.parentElement.hidden = false;
      });
      quality.addEventListener('change', () => {
        hls.currentLevel = Number(quality.value);
      }, { signal });
    }
    hls.on(Hls.Events.ERROR, (_, { fatal }) => {
      if (fatal && session.hls) fallback();
    });
    hls.loadSource(url);
    hls.attachMedia(video);
  } else if (video.canPlayType('application/vnd.apple.mpegurl')) {
    video.addEventListener('error', fallback, { once: true, signal });
    video.src = url;
  } else {
    fallback();
  }
}

export function play(video) {
  video.play().catch(error => {
    // Pausing or replacing a source can cancel an outstanding play request.
    if (error.name !== 'AbortError') video.controls = true;
  });
}

export function openPlayer(key, title, poster) {
  document.querySelectorAll('main video').forEach(video => video.pause());
  const dialog = document.querySelector('#player');
  const video = dialog.querySelector('video');
  const status = dialog.querySelector('.status');
  status.textContent = '';
  dialog.querySelector('h2').textContent = title;
  video.poster = poster;
  video.loop = key !== 'film';
  dialog.showModal();
  attach(video, key, status, dialog.querySelector('select'));
  play(video);
  dialog.addEventListener('close', () => release(video), { once: true });
}
