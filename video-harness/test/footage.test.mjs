import {test} from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {execFileSync} from 'node:child_process';
import {parseSilences,planKeeps,remapTime,normalizeTranscript,mapWords,groupCaptions,captionPlan,detectSilences,renderCuts,probe} from '../lib/footage.mjs';

const hasFfmpeg = (() => { try { execFileSync('ffmpeg', ['-version'], {stdio: 'ignore'}); return true; } catch { return false; } })();

test('parseSilences reads ffmpeg output, clamps negatives and closes a trailing silence', () => {
  const log = [
    '[silencedetect @ 0x1] silence_start: -0.0014',
    '[silencedetect @ 0x1] silence_end: 0.8 | silence_duration: 0.8',
    '[silencedetect @ 0x1] silence_start: 4.5',
    '[silencedetect @ 0x1] silence_end: 6.1 | silence_duration: 1.6',
    '[silencedetect @ 0x1] silence_start: 9.2'
  ].join('\n');
  assert.deepEqual(parseSilences(log, 10), [{start: 0, end: 0.8}, {start: 4.5, end: 6.1}, {start: 9.2, end: 10}]);
});

test('planKeeps keeps speech, pads into pauses and drops slivers', () => {
  const keeps = planKeeps(10, [{start: 0, end: 1}, {start: 4, end: 6}], {pad: 0.1, minKeep: 0.25});
  assert.deepEqual(keeps, [{start: 0.9, end: 4.1}, {start: 5.9, end: 10}]);
  // A tiny gap of speech between two silences is removed.
  assert.deepEqual(planKeeps(10, [{start: 2, end: 4}, {start: 4.1, end: 6}], {pad: 0, minKeep: 0.25}),
    [{start: 0, end: 2}, {start: 6, end: 10}]);
  // No silence keeps everything.
  assert.deepEqual(planKeeps(5, []), [{start: 0, end: 5}]);
  assert.throws(() => planKeeps(5, [{start: 0, end: 5}], {pad: 0}), /Nothing left/);
});

test('remapTime shifts times past cuts and rejects times inside them', () => {
  const keeps = [{start: 0, end: 2}, {start: 5, end: 8}];
  assert.equal(remapTime(1, keeps), 1);
  assert.equal(remapTime(6, keeps), 3);
  assert.equal(remapTime(3.5, keeps), null);
});

test('normalizeTranscript accepts mlx/openai segments and flat word lists', () => {
  const segments = {segments: [{words: [{word: ' Hello', start: 0, end: 0.4}, {word: ' world.', start: 0.5, end: 1}]}]};
  assert.deepEqual(normalizeTranscript(segments).map(w => w.text), ['Hello', 'world.']);
  assert.equal(normalizeTranscript({words: [{text: 'hi', start: 0, end: 0.2}]})[0].text, 'hi');
  assert.throws(() => normalizeTranscript({text: 'no timings'}), /word timings/);
});

test('mapWords re-times words after cuts and drops words spoken inside removed pauses', () => {
  const keeps = [{start: 0, end: 2}, {start: 5, end: 8}];
  const words = [
    {text: 'one', start: 0.2, end: 0.6},
    {text: 'ghost', start: 3, end: 3.4},
    {text: 'two', start: 5.5, end: 6}
  ];
  assert.deepEqual(mapWords(words, keeps), [
    {text: 'one', start: 0.2, end: 0.6},
    {text: 'two', start: 2.5, end: 3}
  ]);
});

test('groupCaptions breaks on length, gaps and sentence ends and never overlaps', () => {
  const words = [
    {text: 'This', start: 0, end: 0.3}, {text: 'is', start: 0.3, end: 0.5}, {text: 'it.', start: 0.5, end: 0.9},
    {text: 'Next', start: 1.0, end: 1.3}, {text: 'line', start: 1.25, end: 1.6},
    {text: 'after', start: 3.0, end: 3.3}
  ];
  const groups = groupCaptions(words, {maxChars: 32, maxWords: 6, maxGap: 0.6});
  assert.deepEqual(groups.map(g => g.map(w => w.text)), [['This', 'is', 'it.'], ['Next', 'line'], ['after']]);
  const flat = groups.flat();
  for (let i = 1; i < flat.length; i++) assert.ok(flat[i].start >= flat[i - 1].end, 'captions must not overlap');
  assert.ok(groupCaptions([{text: 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa', start: 0, end: 1}, {text: 'bb', start: 1, end: 2}], {maxChars: 32}).length === 2);
});

test('captionPlan returns the talking-head-edit plan shape', () => {
  const plan = captionPlan({words: [{text: 'hi', start: 0, end: 0.3}, {text: 'there', start: 3, end: 3.4}]}, [{start: 0, end: 1}, {start: 2.8, end: 4}]);
  assert.deepEqual(Object.keys(plan), ['titles', 'captions', 'camera']);
  assert.equal(plan.captions.flat()[1].start, 1.2);
  assert.throws(() => captionPlan({words: [{text: 'x', start: 1.5, end: 1.9}]}, [{start: 0, end: 1}]), /No spoken words/);
});

test('cutting a real clip removes the silent gap and keeps audio and video aligned', {skip: !hasFfmpeg}, async t => {
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'vh-footage-'));
  t.after(() => fs.rm(dir, {recursive: true, force: true}));
  const source = path.join(dir, 'source.mp4');
  // 6 s clip: tone, silence from 2 s to 4 s, tone.
  execFileSync('ffmpeg', ['-v', 'error', '-f', 'lavfi', '-i', 'color=c=black:s=320x240:r=30:d=6',
    '-f', 'lavfi', '-i', 'sine=frequency=440:duration=6', '-af', "volume=enable='between(t,2,4)':volume=0",
    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', source]);

  const {info, silences} = await detectSilences(source, {noiseDb: -35, minSilence: 0.5});
  assert.equal(silences.length, 1);
  assert.ok(Math.abs(silences[0].start - 2) < 0.2 && Math.abs(silences[0].end - 4) < 0.2);

  const keeps = planKeeps(info.duration, silences, {pad: 0.1});
  const output = path.join(dir, 'cut.mp4');
  const result = await renderCuts(source, output, keeps);
  assert.ok(result.duration > 3.9 && result.duration < 4.6, `unexpected duration ${result.duration}`);
  assert.equal(result.hasAudio, true);
  await assert.rejects(renderCuts(source, output, keeps), /already exists/);
  assert.ok((await probe(output)).width === 320);
});
