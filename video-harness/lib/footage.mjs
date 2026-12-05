import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {execFile} from 'node:child_process';
import {promisify} from 'node:util';

const exec = promisify(execFile);
const round = x => Math.round(x * 1000) / 1000;

// ---------- Pure planning logic (no media tools needed) ----------

/** Parse ffmpeg silencedetect output into [{start, end}] in source seconds. */
export function parseSilences(log, duration) {
  const silences = [];
  let start = null;
  for (const line of String(log).split('\n')) {
    const s = line.match(/silence_start:\s*(-?[\d.]+)/);
    if (s) { start = Math.max(0, Number(s[1])); continue; }
    const e = line.match(/silence_end:\s*(-?[\d.]+)/);
    if (e && start !== null) {
      silences.push({start, end: Math.min(duration, Number(e[1]))});
      start = null;
    }
  }
  if (start !== null) silences.push({start, end: duration}); // audio ends in silence
  return silences.filter(x => x.end > x.start);
}

/**
 * Turn silences into the segments to keep. Each keep is widened by `pad` seconds
 * into the neighbouring silence so speech is not clipped and pauses keep a short breath.
 */
export function planKeeps(duration, silences, {pad = 0.08, minKeep = 0.25} = {}) {
  if (!(duration > 0)) throw new Error('Clip duration must be positive');
  if (!(pad >= 0) || !(minKeep >= 0)) throw new Error('pad and minKeep must be nonnegative');
  const sorted = [...silences].sort((a, b) => a.start - b.start);
  const raw = [];
  let cursor = 0;
  for (const s of sorted) {
    if (s.start > cursor) raw.push({start: cursor, end: s.start});
    cursor = Math.max(cursor, s.end);
  }
  if (cursor < duration) raw.push({start: cursor, end: duration});
  const widened = raw.map(k => ({start: Math.max(0, k.start - pad), end: Math.min(duration, k.end + pad)}));
  const merged = [];
  for (const k of widened) {
    const last = merged.at(-1);
    if (last && k.start <= last.end) last.end = Math.max(last.end, k.end);
    else merged.push({...k});
  }
  const keeps = merged.filter(k => k.end - k.start >= minKeep).map(k => ({start: round(k.start), end: round(k.end)}));
  if (!keeps.length) throw new Error('Nothing left after removing silence. Lower --noise or raise --min-silence.');
  return keeps;
}

/** Map a source-time position to edit time, or null when it falls inside a cut. */
export function remapTime(t, keeps) {
  let offset = 0;
  for (const k of keeps) {
    if (t >= k.start && t <= k.end) return round(offset + (t - k.start));
    offset += k.end - k.start;
  }
  return null;
}

/** Normalize Whisper-style output (mlx/openai: segments[].words[].word; or {words:[{text,start,end}]}). */
export function normalizeTranscript(raw) {
  const flat = Array.isArray(raw?.words) ? raw.words
    : Array.isArray(raw?.segments) ? raw.segments.flatMap(s => s.words ?? [])
    : null;
  if (!flat) throw new Error('Transcript has no word timings. Transcribe with word timestamps enabled.');
  const words = flat
    .map(w => ({text: String(w.text ?? w.word ?? '').trim(), start: Number(w.start), end: Number(w.end)}))
    .filter(w => w.text && Number.isFinite(w.start) && Number.isFinite(w.end) && w.end >= w.start);
  if (!words.length) throw new Error('Transcript contains no usable words');
  return words;
}

/** Re-time words onto the edited timeline; drop words that fall inside removed silence. */
export function mapWords(words, keeps) {
  if (!keeps) return words.map(w => ({...w}));
  const out = [];
  let offset = 0;
  for (const k of keeps) {
    for (const w of words) {
      const start = Math.max(w.start, k.start), end = Math.min(w.end, k.end);
      // A word belongs to the keep that contains its midpoint.
      const mid = (w.start + w.end) / 2;
      if (mid < k.start || mid > k.end || end <= start) continue;
      out.push({text: w.text, start: round(offset + (start - k.start)), end: round(offset + (end - k.start))});
    }
    offset += k.end - k.start;
  }
  return out;
}

/** Group words into readable caption lines. Output matches the talking-head-edit plan format. */
export function groupCaptions(words, {maxChars = 32, maxWords = 6, maxGap = 0.6} = {}) {
  const groups = [];
  let current = [], prevEnd = 0;
  const flush = () => { if (current.length) groups.push(current); current = []; };
  for (const w of words) {
    const last = current.at(-1);
    const length = current.reduce((n, x) => n + x.text.length + 1, 0) + w.text.length;
    if (last && (length > maxChars || current.length >= maxWords || w.start - last.end > maxGap || /[.?!]$/.test(last.text))) flush();
    // Captions must be ordered and non-overlapping.
    const start = Math.max(w.start, prevEnd);
    const end = Math.max(w.end, start + 0.05);
    current.push({text: w.text, start: round(start), end: round(end)});
    prevEnd = end;
  }
  flush();
  return groups;
}

export function captionPlan(transcript, keeps, options) {
  const words = mapWords(normalizeTranscript(transcript), keeps);
  if (!words.length) throw new Error('No spoken words remain after the cuts');
  return {titles: [], captions: groupCaptions(words, options), camera: []};
}

// ---------- Media tools (need FFmpeg / FFprobe) ----------

async function tool(command, args, options = {}) {
  try {
    return await exec(command, args, {maxBuffer: 64 * 1024 * 1024, timeout: 15 * 60 * 1000, ...options});
  } catch (error) {
    if (error.code === 'ENOENT') throw new Error(`Install ${command} (FFmpeg) on the host to edit footage`);
    const detail = String(error.stderr ?? error.message).trim().split('\n').slice(-3).join(' | ');
    throw new Error(`${command} failed: ${detail}`, {cause: error});
  }
}

export async function probe(file) {
  const {stdout} = await tool('ffprobe', ['-v', 'error', '-protocol_whitelist', 'file', '-show_entries',
    'format=duration:stream=codec_type,width,height,avg_frame_rate', '-of', 'json', file]);
  const info = JSON.parse(stdout);
  const duration = Number(info.format?.duration);
  const video = info.streams?.find(s => s.codec_type === 'video');
  if (!Number.isFinite(duration) || duration <= 0 || !video) throw new Error('Could not read a video stream and duration from the clip');
  return {duration, width: video.width, height: video.height, hasAudio: info.streams.some(s => s.codec_type === 'audio')};
}

export async function detectSilences(file, {noiseDb = -30, minSilence = 0.5} = {}) {
  const info = await probe(file);
  if (!info.hasAudio) throw new Error('This clip has no audio track, so there is no speech to cut around');
  const {stderr} = await tool('ffmpeg', ['-hide_banner', '-nostdin', '-protocol_whitelist', 'file', '-i', file,
    '-vn', '-af', `silencedetect=noise=${noiseDb}dB:d=${minSilence}`, '-f', 'null', '-']);
  return {info, silences: parseSilences(stderr, info.duration)};
}

/** Render the kept segments into a new file. Refuses to overwrite. */
export async function renderCuts(input, output, keeps) {
  try { await fs.access(output); throw new Error(`${output} already exists; choose a new --out`); }
  catch (error) { if (error.code !== 'ENOENT') throw error; }
  const parts = keeps.map((k, i) =>
    `[0:v]trim=start=${k.start}:end=${k.end},setpts=PTS-STARTPTS[v${i}];` +
    `[0:a]atrim=start=${k.start}:end=${k.end},asetpts=PTS-STARTPTS[a${i}]`);
  const inputs = keeps.map((_, i) => `[v${i}][a${i}]`).join('');
  const graph = `${parts.join(';')};${inputs}concat=n=${keeps.length}:v=1:a=1[v][a]`;
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'vh-cut-'));
  try {
    const script = path.join(dir, 'graph.txt');
    await fs.writeFile(script, graph);
    await tool('ffmpeg', ['-hide_banner', '-nostdin', '-n', '-protocol_whitelist', 'file', '-i', input,
      '-filter_complex_script', script, '-map', '[v]', '-map', '[a]',
      '-c:v', 'libx264', '-crf', '18', '-preset', 'medium', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '192k',
      '-movflags', '+faststart', output]);
  } finally {
    await fs.rm(dir, {recursive: true, force: true});
  }
  return probe(output);
}

/** Local transcription with MLX Whisper if it is installed. Never installs or downloads on its own. */
export async function transcribe(video, {model} = {}) {
  if (!model) throw new Error('Pass --model <local model directory or Hugging Face repo>');
  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'vh-asr-'));
  try {
    const wav = path.join(dir, 'speech.wav');
    await tool('ffmpeg', ['-hide_banner', '-nostdin', '-n', '-protocol_whitelist', 'file', '-i', video,
      '-map', '0:a:0', '-ac', '1', '-ar', '16000', wav]);
    const code = 'import json,sys,mlx_whisper\n' +
      'r=mlx_whisper.transcribe(sys.argv[1],path_or_hf_repo=sys.argv[2],word_timestamps=True)\n' +
      'print(json.dumps(r,ensure_ascii=False))';
    try {
      const {stdout} = await tool('python3', ['-c', code, wav, model], {timeout: 60 * 60 * 1000, maxBuffer: 256 * 1024 * 1024});
      return JSON.parse(stdout);
    } catch (error) {
      if (/No module named 'mlx_whisper'/.test(String(error.cause?.stderr ?? ''))) {
        throw new Error('MLX Whisper is not installed. Run: pip install mlx-whisper (Apple silicon), or pass a transcript from your own tool to vh captions.');
      }
      throw error;
    }
  } finally {
    await fs.rm(dir, {recursive: true, force: true});
  }
}
