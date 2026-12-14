import { attach, openPlayer, play, release } from './media.js';
import { projection } from './projection.js';

const $ = selector => document.querySelector(selector);
const poster = name => `./static/img/posters/${name}.jpg`;
const menu = $('#menu');
const dialog = $('#player');
const diagram = $('#diagram');
const viewer = $('.diagram-view');
const zoom = $('#diagram-zoom');

menu.onclick = () => menu.setAttribute('aria-expanded', String(menu.getAttribute('aria-expanded') !== 'true'));
document.addEventListener('click', event => {
  if (!menu.contains(event.target)) menu.setAttribute('aria-expanded', 'false');
});
document.addEventListener('keydown', event => {
  if (event.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') {
    menu.setAttribute('aria-expanded', 'false');
    menu.focus();
  }
});

$('#watch-film').onclick = () => openPlayer('film', 'FantasyWorld', poster('film'));
for (const modal of [dialog, diagram]) {
  modal.querySelector('.close-dialog').onclick = () => modal.close();
  modal.onclick = event => {
    if (event.target === modal) modal.close();
  };
}

$('.diagram-open').onclick = () => {
  viewer.classList.remove('zoomed');
  zoom.textContent = 'Actual size';
  diagram.showModal();
};

// Keep the selected part of the figure in view when switching to its native size.
function toggleZoom(x = 0.5, y = 0.5) {
  const enlarged = viewer.classList.toggle('zoomed');
  zoom.textContent = enlarged ? 'Fit image' : 'Actual size';
  if (enlarged) {
    viewer.scrollLeft = x * viewer.scrollWidth - viewer.clientWidth / 2;
    viewer.scrollTop = y * viewer.scrollHeight - viewer.clientHeight / 2;
  }
}
zoom.onclick = () => toggleZoom();
viewer.querySelector('img').onclick = event => {
  toggleZoom(event.offsetX / event.target.width, event.offsetY / event.target.height);
};

const motion = [[1, 'City river'], [2, 'Canal at dusk'], [3, 'Night market'], [4, 'White kitchen'],
  [5, 'Dining room'], [6, 'Flower vase'], [7, 'Picture window'], [0, 'Sunset train']];
motion.forEach(([id, label]) => {
  const name = 'depth_' + id;
  const button = document.createElement('button');
  button.setAttribute('aria-label', 'Play ' + label);
  button.innerHTML = `<img src="${poster(name)}" alt="" width="592" height="336" loading="lazy">
    <span><svg aria-hidden="true"><use href="#play"/></svg>${label}</span>`;
  button.onclick = () => openPlayer('fantasyworld/large_camera_motion/' + name, label, poster(name));
  $('.views').append(button);
});

function sceneExplorer() {
  const panel = $('#pair');
  const [main, cloud] = panel.querySelectorAll('video');
  const seek = panel.querySelector('input');
  const toggle = $('#toggle');
  const status = $('#pair + .status');
  const scenes = [[5, 'Corner café'], [3, 'Neon alley'], [2, 'Cabin'], [1, 'Open kitchen'],
    [6, 'Blue cabinets'], [8, 'Kitchen island'], [9, 'Wood studio']];
  const clips = [main, cloud];
  let scene;
  let loaded = false;

  function load() {
    if (loaded) return;
    loaded = true;
    attach(main, 'fantasyworld/video_' + scene, status);
    attach(cloud, 'fantasyworld/pc_' + scene, status);
  }

  function pause() {
    clips.forEach(clip => clip.pause());
  }

  function start() {
    load();
    clips.forEach(play);
  }

  function showPosition(time) {
    seek.value = time;
    seek.style.setProperty('--progress', 100 * time / seek.max + '%');
    panel.querySelector('output').textContent = '0:0' + Math.floor(time) + ' / 0:08';
  }

  main.onplay = main.onpause = () => {
    toggle.setAttribute('aria-label', main.paused ? 'Play both' : 'Pause both');
    toggle.classList.toggle('playing', !main.paused);
    if (main.paused) cloud.pause();
  };
  main.ontimeupdate = () => {
    if (!loaded) return;
    showPosition(main.currentTime);
    if (cloud.readyState >= 2 && !cloud.seeking && Math.abs(cloud.currentTime - main.currentTime) > 0.15) {
      cloud.currentTime = main.currentTime;
    }
  };
  seek.oninput = () => {
    load();
    const time = seek.valueAsNumber;
    showPosition(time);
    clips.forEach(clip => { clip.currentTime = time; });
  };
  toggle.onclick = () => main.paused ? start() : pause();
  clips.forEach(clip => { clip.onclick = toggle.onclick; });
  if (document.fullscreenEnabled) {
    $('#enlarge').onclick = () => document.fullscreenElement ? document.exitFullscreen() : panel.requestFullscreen();
  } else {
    $('#enlarge').hidden = true;
  }

  function choose(button, id, autoplay) {
    $('.strip [aria-pressed=true]')?.setAttribute('aria-pressed', 'false');
    button.setAttribute('aria-pressed', 'true');
    loaded = false;
    clips.forEach(release);
    scene = id;
    status.textContent = '';
    main.poster = poster('video_' + id);
    cloud.poster = poster('pc_' + id);
    showPosition(0);
    if (autoplay) start();
  }

  scenes.forEach(([id, label], i) => {
    const button = document.createElement('button');
    button.innerHTML = `<img loading="lazy" width="528" height="304" src="${poster('video_' + id)}" alt=""><span>${label}</span>`;
    button.setAttribute('aria-pressed', 'false');
    button.onclick = () => choose(button, id, true);
    $('.strip').append(button);
    if (!i) choose(button, id, false);
  });

  const observer = new IntersectionObserver(([entry]) => {
    if (!entry.isIntersecting) pause();
    else if (!loaded && !dialog.open && !matchMedia('(prefers-reduced-motion: reduce)').matches) start();
  }, { threshold: 0.25 });
  observer.observe(panel);
}

function comparison() {
  const panel = $('.comparison');
  const [ours, other] = panel.querySelectorAll('video');
  const status = $('.comparison + .status');
  const baseline = $('#baseline');
  let active = false;

  function update() {
    const scene = $('#example').value;
    const mode = $('#mode').value;
    baseline.lastElementChild.disabled = mode === 'pc';
    if (baseline.selectedOptions[0].disabled) baseline.selectedIndex = 0;
    const method = baseline.value.toLowerCase();
    const filename = mode + '_' + scene;
    const alt = method === 'wonderworld' && scene === '3' ? 'video_2' : filename;
    status.textContent = '';
    $('#baseline-label').textContent = baseline.value;
    other.setAttribute('aria-label', baseline.value);
    ours.poster = poster(filename);
    other.poster = poster(method + '-' + alt);
    if (!active) return;
    attach(ours, 'fantasyworld/' + filename, status);
    attach(other, method + '/' + alt, status);
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches && !dialog.open) {
      play(ours);
      play(other);
    }
  }

  $('.filters').onchange = update;
  update();
  const observer = new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting && !active) {
      active = true;
      update();
    } else if (!entry.isIntersecting) {
      ours.pause();
      other.pause();
    }
  });
  observer.observe(panel);
}

$('#copy-citation').onclick = async () => {
  const code = $('#BibTeX code');
  const label = $('#copy-citation span');
  try {
    await navigator.clipboard.writeText(code.textContent);
    label.textContent = 'Copied';
  } catch {
    window.getSelection().selectAllChildren(code);
    label.textContent = 'Text selected';
  }
  setTimeout(() => { label.textContent = 'Copy BibTeX'; }, 2200);
};

sceneExplorer();
comparison();
projection($('.projection'), poster('pc_3'));
