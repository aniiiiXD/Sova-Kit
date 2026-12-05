import fs from 'node:fs/promises';
import path from 'node:path';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';
import {readProject} from './project.mjs';
import {readReviewFrame} from './review.mjs';

const exec = promisify(execFile);
const round = x => Math.round(x * 1000) / 1000;
const escapeHtml = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));

/**
 * Pick review times for every scene: near the start, the middle and near the end.
 * Frames sit slightly inside each scene so a cut or fade does not hide the content.
 */
export function reviewTimes(project, {perScene = 3} = {}) {
  if (![1, 2, 3].includes(perScene)) throw new Error('--per-scene must be 1, 2 or 3');
  let start = 0;
  const frames = [];
  for (const scene of project.scenes) {
    const seconds = Math.round(scene.seconds * project.fps) / project.fps;
    const inset = Math.min(0.2, seconds / 4);
    const points = perScene === 1 ? [seconds / 2]
      : perScene === 2 ? [inset, seconds - inset]
      : [inset, seconds / 2, seconds - inset];
    const labels = perScene === 1 ? ['middle'] : perScene === 2 ? ['start', 'end'] : ['start', 'middle', 'end'];
    points.forEach((offset, i) => frames.push({scene: scene.id, label: labels[i], headline: scene.headline, at: round(start + offset)}));
    start += seconds;
  }
  return {frames, duration: round(start)};
}

export function slideshowHtml(title, frames) {
  const items = frames.map((f, i) =>
    `<figure data-i="${i}"><img src="${escapeHtml(f.file)}" alt="${escapeHtml(f.scene)} ${escapeHtml(f.label)}">` +
    `<figcaption><b>${escapeHtml(f.scene)}</b> · ${escapeHtml(f.label)} · ${f.at.toFixed(2)}s<br>${escapeHtml(f.headline ?? '')}</figcaption></figure>`).join('\n');
  return `<!doctype html><meta charset="utf-8"><title>${escapeHtml(title)} · continuity review</title>
<style>
body{margin:0;font:14px system-ui;background:#111;color:#eee}
header{padding:10px 16px;display:flex;gap:12px;align-items:center;position:sticky;top:0;background:#111;border-bottom:1px solid #333}
button{background:#333;color:#eee;border:0;padding:6px 12px;border-radius:6px;cursor:pointer}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px;padding:16px}
main.show{display:block;text-align:center}main.show figure{display:none;margin:0 auto;max-width:min(96vw,1400px)}main.show figure.on{display:block}
figure{margin:0;background:#1b1b1b;border-radius:8px;overflow:hidden}img{width:100%;display:block}
figcaption{padding:8px 10px;color:#bbb;font-size:12px}
</style>
<header><b>${escapeHtml(title)}</b><button id="mode">Slideshow</button><button id="prev">◀</button><button id="next">▶</button><button id="play">Auto-play</button><span id="pos"></span></header>
<main id="m">
${items}
</main>
<script>
const m=document.getElementById('m'),figs=[...m.children];let i=0,timer=null;
function show(n){i=(n+figs.length)%figs.length;figs.forEach((f,k)=>f.classList.toggle('on',k===i));document.getElementById('pos').textContent=(i+1)+' / '+figs.length}
document.getElementById('mode').onclick=()=>{m.classList.toggle('show');show(i)};
document.getElementById('prev').onclick=()=>show(i-1);document.getElementById('next').onclick=()=>show(i+1);
document.getElementById('play').onclick=()=>{if(timer){clearInterval(timer);timer=null}else{m.classList.add('show');show(i);timer=setInterval(()=>show(i+1),1500)}};
addEventListener('keydown',e=>{if(e.key==='ArrowRight')show(i+1);if(e.key==='ArrowLeft')show(i-1)});
show(0);
</script>
`;
}

/** Extract review frames from out/film.mp4 and write a contact sheet and an HTML slideshow into out/review. */
export async function buildSlideshow(directory, {perScene = 3, columns = 3} = {}) {
  const project = await readProject(directory);
  const {frames, duration} = reviewTimes(project, {perScene});
  const outDir = path.join(directory, 'out', 'review');
  await fs.rm(outDir, {recursive: true, force: true}); // generated output only
  await fs.mkdir(outDir, {recursive: true});

  const written = [];
  for (const [i, frame] of frames.entries()) {
    const at = Math.min(frame.at, duration - 0.04);
    const image = await readReviewFrame(directory, Math.max(0, at));
    const file = `frame-${String(i + 1).padStart(2, '0')}.jpg`;
    await fs.writeFile(path.join(outDir, file), image);
    written.push({...frame, file});
  }

  const rows = Math.ceil(written.length / columns);
  try {
    await exec('ffmpeg', ['-v', 'error', '-nostdin', '-framerate', '1', '-i', path.join(outDir, 'frame-%02d.jpg'),
      '-vf', `scale=480:-2,tile=${columns}x${rows}:padding=6:color=black`, '-frames:v', '1', '-q:v', '3',
      path.join(outDir, 'sheet.jpg')]);
  } catch (error) {
    throw new Error('Could not build the contact sheet with FFmpeg', {cause: error});
  }
  await fs.writeFile(path.join(outDir, 'slideshow.html'), slideshowHtml(project.name, written));
  await fs.writeFile(path.join(outDir, 'frames.json'), JSON.stringify(written, null, 2) + '\n');
  return {directory: outDir, frames: written.length, sheet: path.join(outDir, 'sheet.jpg'), slideshow: path.join(outDir, 'slideshow.html')};
}
