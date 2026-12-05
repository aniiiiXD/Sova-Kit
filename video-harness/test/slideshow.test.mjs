import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {execFileSync} from 'node:child_process';
import {init,readProject} from '../lib/project.mjs';
import {reviewTimes,slideshowHtml,buildSlideshow} from '../lib/slideshow.mjs';

const hasFfmpeg = (() => { try { execFileSync('ffmpeg', ['-version'], {stdio: 'ignore'}); return true; } catch { return false; } })();
const project = {fps: 30, scenes: [{id: 'a', seconds: 4, headline: 'First'}, {id: 'b', seconds: 2, headline: 'Second'}]};

test('reviewTimes samples start, middle and end of each scene inside its bounds', () => {
  const {frames, duration} = reviewTimes(project);
  assert.equal(duration, 6);
  assert.deepEqual(frames.map(f => `${f.scene}:${f.label}`), ['a:start', 'a:middle', 'a:end', 'b:start', 'b:middle', 'b:end']);
  assert.deepEqual(frames.map(f => f.at), [0.2, 2, 3.8, 4.2, 5, 5.8]);
  assert.deepEqual(reviewTimes(project, {perScene: 1}).frames.map(f => f.at), [2, 5]);
  assert.throws(() => reviewTimes(project, {perScene: 4}), /1, 2 or 3/);
});

test('slideshow HTML escapes film text', () => {
  const html = slideshowHtml('<script>x</script>', [{file: 'frame-01.jpg', scene: 'a"b', label: 'start', at: 1, headline: '<img onerror=alert(1)>'}]);
  assert.ok(!html.includes('<script>x</script>'));
  assert.ok(!html.includes('<img onerror'));
  assert.ok(html.includes('&lt;img onerror=alert(1)&gt;'));
});

test('buildSlideshow writes frames, a contact sheet and a slideshow for a rendered film', {skip: !hasFfmpeg}, async t => {
  const temp = await fs.mkdtemp(path.join(os.tmpdir(), 'vh-slides-'));
  t.after(() => fs.rm(temp, {recursive: true, force: true}));
  const dir = path.join(temp, 'film');
  await init(dir);
  const manifest = await readProject(dir);
  const seconds = manifest.scenes.reduce((n, s) => n + s.seconds, 0);
  await fs.mkdir(path.join(dir, 'out'), {recursive: true});
  execFileSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', `testsrc=size=320x180:rate=${manifest.fps}:duration=${seconds}`,
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', path.join(dir, 'out/film.mp4')]);

  const result = await buildSlideshow(dir, {perScene: 2, columns: 3});
  assert.equal(result.frames, manifest.scenes.length * 2);
  for (const name of ['sheet.jpg', 'slideshow.html', 'frames.json', 'frame-01.jpg']) await fs.access(path.join(dir, 'out/review', name));
  assert.ok((await fs.stat(result.sheet)).size > 1000);
  // Running again replaces its own output instead of failing or mixing old frames.
  assert.equal((await buildSlideshow(dir, {perScene: 1})).frames, manifest.scenes.length);
  await assert.rejects(fs.access(path.join(dir, 'out/review', `frame-${String(manifest.scenes.length + 1).padStart(2, '0')}.jpg`)));
});

test('buildSlideshow asks for a render when there is no film yet', async t => {
  const temp = await fs.mkdtemp(path.join(os.tmpdir(), 'vh-slides-'));
  t.after(() => fs.rm(temp, {recursive: true, force: true}));
  const dir = path.join(temp, 'film');
  await init(dir);
  await assert.rejects(buildSlideshow(dir), /Render the film first/);
});
