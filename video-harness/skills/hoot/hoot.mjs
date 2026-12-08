#!/usr/bin/env node
// Hoot: a short film of what every Orca terminal is doing.
//   hoot.mjs look                     Read every terminal and print a digest
//   hoot.mjs film [--notes <file>]    Render the film from the last look
import {spawn} from 'node:child_process';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const here=path.dirname(fileURLToPath(import.meta.url));
const json=value=>JSON.stringify(value,null,2)+'\n';
const exists=file=>fs.access(file).then(()=>true,()=>false);

export const limits={featured:5,rows:8,screen:18,columns:62,asked:140,doing:170,needs:110,headline:60};
const moving=['working','monitoring','thinking','running'];
const stuck=['blocked','waiting','permission','failed','interrupted'];
const names={claude:'Claude',codex:'Codex',opencode:'OpenCode',gemini:'Gemini',cursor:'Cursor',amp:'Amp',devin:'Devin'};

function run(exe,args,{cwd}={}) {
  return new Promise((resolve,reject)=>{
    const child=spawn(exe,args,{cwd,stdio:['ignore','pipe','pipe']});
    let out='',err='';
    child.stdout.on('data',chunk=>out+=chunk);
    child.stderr.on('data',chunk=>err+=chunk);
    child.once('error',reject);
    child.once('close',code=>resolve({code,out,err}));
  });
}

// Orca prints its JSON reply on stdout for failures too, so the exit code alone is not the answer.
async function orca(...args) {
  for(const exe of [process.env.HOOT_ORCA,'orca','/Applications/Orca.app/Contents/Resources/bin/orca'].filter(Boolean)) {
    let reply;
    try {reply=await run(exe,[...args,'--json']);}
    catch(error) {if(error.code==='ENOENT')continue;throw error;}
    let parsed;
    try {parsed=JSON.parse(reply.out);}
    catch {throw new Error(`orca ${args.join(' ')} gave no JSON: ${(reply.err||reply.out).trim().slice(0,300)}`);}
    if(!parsed.ok)throw new Error(`orca ${args.join(' ')}: ${parsed.error?.message??'failed'}`);
    return parsed.result;
  }
  throw new Error('The Orca CLI was not found. Open Orca, or set HOOT_ORCA to the path of its `orca` command.');
}

// Terminal screens can show credentials. Nothing that looks like one reaches the snapshot or the film.
export function redact(text) {
  return String(text)
    .replace(/\b(sk|pk|rk)[-_][A-Za-z0-9_-]{16,}/g,'[hidden]')
    .replace(/\bgh[pousr]_[A-Za-z0-9]{20,}/g,'[hidden]')
    .replace(/\bgithub_pat_[A-Za-z0-9_]{20,}/g,'[hidden]')
    .replace(/\b(AKIA|ASIA)[0-9A-Z]{16}\b/g,'[hidden]')
    .replace(/\bxox[abprs]-[A-Za-z0-9-]{10,}/g,'[hidden]')
    .replace(/\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}(\.[A-Za-z0-9_-]+)?/g,'[hidden]')
    .replace(/\b(Bearer|Basic)\s+[A-Za-z0-9._~+/=-]{12,}/g,'$1 [hidden]')
    .replace(/([A-Za-z0-9_.-]*(?:key|token|secret|passw(?:or)?d|credential)[A-Za-z0-9_.-]*["']?\s*[:=]\s*)["']?[^\s"',;]{6,}["']?/gi,'$1[hidden]')
    .replace(/:\/\/([^\s:/@]+):[^\s@/]{3,}@/g,'://$1:[hidden]@')
    .replace(/\b[A-Fa-f0-9]{32,}\b/g,'[hidden]')
    .replace(/\b(?=[A-Za-z0-9+_-]*\d)(?=[A-Za-z0-9+_-]*[a-z])(?=[A-Za-z0-9+_-]*[A-Z])[A-Za-z0-9+_-]{40,}={0,2}/g,'[hidden]');
}

const oneLine=text=>redact(text??'').replace(/\s+/g,' ').trim();
export function clip(text,max) {
  if(text.length<=max)return text;
  const cut=text.slice(0,max-1),space=cut.lastIndexOf(' ');
  return `${(space>max*.6?cut.slice(0,space):cut).replace(/[\s,;:.]+$/,'')}…`;
}
const firstSentence=text=>(/^.*?[.!?](?=\s|$)/.exec(text)?.[0]??text);
const rule=line=>/^\s*[─━═-]{20,}\s*$/.test(line);
const empty=line=>/^[\s─━═│┃║┌┐└┘├┤┬┴┼╭╮╰╯╔╗╚╝╠╣╦╩╬▀▄█▌▐╹╻╸╺>❯›-]*$/.test(line);

// Keep what a person would read: drop the input box and status bar, borders and blank runs.
export function tidy(screen) {
  let lines=(screen??[]).map(line=>redact(String(line).replace(/\s+$/,'')));
  const tail=lines.map((line,index)=>rule(line)&&index>=lines.length-8?index:-1).filter(index=>index>=0);
  if(tail.length>=2)lines=lines.slice(0,tail[0]);
  lines=lines.filter(line=>!empty(line));
  const indent=Math.min(...lines.map(line=>line.search(/\S/)));
  return lines.slice(-limits.screen).map(line=>line.slice(Number.isFinite(indent)?indent:0));
}

export function ago(since,now) {
  const minutes=Math.max(0,Math.round((now-since)/60000));
  if(minutes<1)return 'under a minute';
  if(minutes<60)return `${minutes} min`;
  if(minutes<60*36)return `${Math.round(minutes/60)} h`;
  return `${Math.round(minutes/1440)} days`;
}

function phrase(terminal,now) {
  const who=terminal.agent?names[terminal.agent]??terminal.agent[0].toUpperCase()+terminal.agent.slice(1):null;
  const time=terminal.since?ago(terminal.since,now):null;
  if(terminal.self)return `${who??'This terminal'} is making this film`;
  if(!who||terminal.kind==='quiet')return time?`${who?`${who}, quiet`:'Quiet'} for ${time}`:'No status from Orca';
  const span=time?` for ${time}`:'',back=time?` ${time} ago`:'';
  return {
    working:`${who} has been working${span}`,
    blocked:`${who} has been blocked${span}`,
    waiting:`${who} has been waiting for you${span}`,
    permission:`${who} has needed a permission${span}`,
    failed:`${who} failed${back}`,
    interrupted:`${who} was interrupted${back}`,
    done:`${who} finished${back}`
  }[terminal.state]??`${who} has been ${terminal.state}${span}`;
}

export function describe(terminal,tree,agent,screen,draft,now,self=process.env.ORCA_TERMINAL_HANDLE) {
  const state=agent?.state??'none';
  const kind=moving.includes(state)?'working':stuck.includes(state)?'stuck':state==='done'?'finished':'quiet';
  const told={
    handle:terminal.handle,
    title:oneLine(terminal.title).replace(/^[^\p{L}\p{N}]+/u,'')||tree?.displayName||'Terminal',
    repo:tree?.repo??path.basename(terminal.worktreePath??''),
    branch:(terminal.branch??tree?.branch??'').replace('refs/heads/',''),
    folder:terminal.worktreePath??tree?.path??'',
    agent:agent?.agentType??terminal.agentIdentity??null,
    state,kind,
    since:agent?.stateStartedAt??terminal.lastOutputAt??null,
    asked:oneLine(agent?.prompt),
    said:oneLine(agent?.lastAssistantMessage).replace(/\*\*|`/g,''),
    tool:agent?.toolName??null,
    // Orca's composer text. It can be a suggestion the app drew, so it is never shown as something the user typed.
    composer:oneLine(draft),
    screen:tidy(screen),
    self:terminal.handle===self
  };
  return {...told,status:phrase(told,now)};
}

const order={stuck:0,working:1,finished:2,quiet:3};
export const rank=terminals=>[...terminals].sort((a,b)=>a.self-b.self||order[a.kind]-order[b.kind]||(b.since??0)-(a.since??0));

export async function look() {
  const now=Date.now();
  const [summary,list]=await Promise.all([orca('worktree','ps','--limit','200'),orca('terminal','list','--limit','200')]);
  const trees=new Map(),agents=new Map();
  for(const tree of summary.worktrees??[]) {
    trees.set(tree.worktreeId,tree);
    for(const agent of tree.agents??[])agents.set(agent.paneKey,agent);
  }
  const terminals=await Promise.all((list.terminals??[]).map(async terminal=>{
    let screen=[],draft='';
    // A terminal can close between the list and the read. It still appears, without a screen.
    try {
      const read=(await orca('terminal','read','--terminal',terminal.handle,'--screen','--limit','80')).terminal;
      screen=read.tail??[];draft=read.draft??'';
    } catch {}
    return describe(terminal,trees.get(terminal.worktreeId),agents.get(`${terminal.tabId}:${terminal.leafId}`),screen,draft,now);
  }));
  return {version:1,takenAt:now,terminals:rank(terminals)};
}

export function digest(snapshot) {
  const rows=snapshot.terminals.map((terminal,index)=>[
    `${index+1}. ${terminal.title}${terminal.self?' (this terminal)':''}`,
    `   where: ${[terminal.repo,terminal.branch].filter(Boolean).join(', ')}`,
    `   state: ${terminal.status} [${terminal.state}]`,
    terminal.asked&&`   asked: ${clip(terminal.asked,300)}`,
    terminal.said&&`   last said: ${clip(terminal.said,500)}`,
    terminal.tool&&`   tool in use: ${terminal.tool}`,
    terminal.composer&&`   composer text, not sent and possibly only a suggestion: ${clip(terminal.composer,200)}`,
    terminal.screen.length?`   on screen:\n${terminal.screen.map(line=>`     | ${line.slice(0,160)}`).join('\n')}`:'   on screen: nothing readable'
  ].filter(Boolean).join('\n'));
  const shown=Math.min(snapshot.terminals.length,limits.featured);
  return `Hoot look at ${new Date(snapshot.takenAt).toLocaleString()}: ${snapshot.terminals.length} terminal${snapshot.terminals.length===1?'':'s'}\n\n${rows.join('\n\n')}\n\n`
    +`The film gives a scene to terminals 1 to ${shown}${snapshot.terminals.length>shown?' and lists the rest in the roll call':''}.\n`;
}

function checkNotes(notes,count) {
  if(!notes||typeof notes!=='object'||Array.isArray(notes))throw new Error('Notes must be a JSON object');
  const problems=[];
  if(notes.headline!==undefined&&(typeof notes.headline!=='string'||notes.headline.length>limits.headline))problems.push(`headline: at most ${limits.headline} characters`);
  for(const [number,note] of Object.entries(notes.terminals??{})) {
    if(!(Number(number)>=1&&Number(number)<=count))problems.push(`terminal ${number}: the look has terminals 1 to ${count}`);
    for(const key of ['doing','needs']) {
      const value=note?.[key];
      if(value===undefined||value===null||value==='')continue;
      if(typeof value!=='string')problems.push(`terminal ${number} ${key}: must be text`);
      else if(value.length>limits[key])problems.push(`terminal ${number} ${key}: ${value.length} characters, at most ${limits[key]}`);
    }
  }
  if(problems.length)throw new Error(`Fix the notes and run film again:\n${problems.join('\n')}`);
}

// One roll call, one scene for each featured terminal, one list of what needs the user. Never over 30 seconds.
export function scenes(snapshot,notes={}) {
  checkNotes(notes,snapshot.terminals.length);
  const when=new Date(snapshot.takenAt);
  const clock=when.toLocaleTimeString('en-GB',{hour:'numeric',minute:'2-digit',hour12:true}).replace(/\s+/g,' ');
  const day=when.toLocaleDateString('en-GB',{weekday:'long',day:'numeric',month:'long'});
  const evidence={kind:'recorded',source:`orca worktree ps and orca terminal read --screen, ${when.toISOString()}`};
  const all=snapshot.terminals.map((terminal,index)=>{
    const note=notes.terminals?.[index+1];
    const fallback=terminal.self?'':terminal.kind==='stuck'?`${terminal.status}.`:terminal.kind==='finished'?'Read the result and reply.':'';
    const working=terminal.kind==='working'||terminal.self;
    return {
      number:index+1,title:clip(terminal.title,60),repo:terminal.repo,branch:terminal.branch,status:terminal.status,kind:terminal.kind,self:terminal.self,
      asked:clip(terminal.asked,limits.asked),
      doing:note?.doing||(terminal.self?'Making this film.':clip(firstSentence(terminal.said)||(working&&terminal.tool?`Running ${terminal.tool}.`:''),limits.doing)),
      label:working?'Now':'Last',
      needs:note?(note.needs??''):fallback,
      screen:terminal.screen.map(line=>line.slice(0,limits.columns))
    };
  });
  const waiting=all.filter(terminal=>terminal.needs);
  const count=all.length,busy=all.filter(terminal=>terminal.kind==='working').length;
  const total=count?`${count} terminal${count===1?'':'s'}.`:'No terminals are open.';
  const verdict=!count?'':waiting.length?`${waiting.length} need${waiting.length===1?'s':''} you.`:'Nothing needs you.';
  const headline=notes.headline||`${total} ${verdict}`.trim();
  const roll={id:'roll',type:'title',variant:'roll',seconds:count?5:4,headline,evidence,hoot:{
    lines:notes.headline?[notes.headline]:[total,verdict].filter(Boolean),day,clock,
    rows:all.slice(0,limits.rows).map(({title,repo,status,needs,kind})=>({title,repo,status,kind,needs:Boolean(needs)})),
    more:Math.max(0,count-limits.rows)
  }};
  if(!count)return [roll];
  const featured=all.slice(0,limits.featured);
  const seconds=Math.min(8,Math.floor(20/featured.length*2)/2);
  return [
    roll,
    ...featured.map((terminal,index)=>({
      id:`terminal-${terminal.number}`,type:'title',variant:'terminal',seconds,headline:terminal.title,evidence,
      hoot:{...terminal,index,count:featured.length,clock}
    })),
    {id:'needs',type:'title',variant:'needs',seconds:5,headline:waiting.length?'Needs you':'Nothing needs you.',evidence,hoot:{
      items:waiting.slice(0,4).map(({title,needs})=>({title,needs})),more:Math.max(0,waiting.length-4),busy,count,clock
    }}
  ];
}

async function harness() {
  for(const file of [process.env.VIDEO_HARNESS_ROOT&&path.join(process.env.VIDEO_HARNESS_ROOT,'bin/vh.mjs'),path.join(here,'../../bin/vh.mjs')].filter(Boolean)) {
    if(await exists(file))return [process.execPath,file];
  }
  return ['vh'];
}
async function vh(...args) {
  const [exe,...first]=await harness();
  let reply;
  try {reply=await run(exe,[...first,...args]);}
  catch(error) {throw new Error(error.code==='ENOENT'?'Video Harness was not found. Set VIDEO_HARNESS_ROOT to its checkout.':error.message);}
  if(reply.code!==0)throw new Error(`vh ${args[0]} failed:\n${(reply.err||reply.out).trim().split('\n').slice(-12).join('\n')}`);
  return reply.out;
}

export async function home() {
  if(process.env.HOOT_HOME)return path.resolve(process.env.HOOT_HOME);
  if(process.env.SOVA_KIT_DATA_DIR)return path.join(path.resolve(process.env.SOVA_KIT_DATA_DIR),'film/hoot');
  const sibling=path.join(here,'../../../../Sova-Kit-data');
  return await exists(sibling)?path.join(sibling,'film/hoot'):path.join(os.homedir(),'.hoot');
}

const brand={background:'#F6F3EC',foreground:'#10143A',accent:'#FFD21F',fontFamily:'"Helvetica Neue", Helvetica, Arial, sans-serif'};

// The film project is made once, in <home>/project, and reused. Only the scenes change from one Hoot to the next.
async function project(dir,say) {
  const manifest=path.join(dir,'film.json');
  if(!await exists(manifest)) {
    say('First Hoot on this machine: creating the film project.');
    await fs.mkdir(path.dirname(dir),{recursive:true});
    await vh('init',dir);
    const film=JSON.parse(await fs.readFile(manifest,'utf8'));
    await fs.writeFile(manifest,json({...film,name:'Hoot',brand,assets:[],scenes:scenes({takenAt:Date.now(),terminals:[]})}));
    await fs.rm(path.join(dir,'public/assets'),{recursive:true,force:true});
    for(const [font,role] of [['fraunces','display'],['space-grotesk','body']]) {
      try {await vh('fetch-font',dir,font,'--role',role);}
      catch(error) {say(`Could not fetch the ${font} font, so a system font stands in: ${error.message.split('\n')[0]}`);}
    }
  }
  if(!await exists(path.join(dir,'node_modules/@remotion/cli/remotion-cli.js'))) {
    say('Installing the renderer. This happens once and takes a few minutes and about 1 GB.');
    await vh('setup',dir);
  }
}

export async function film({notes,open=true,say=console.log}={}) {
  const base=await home(),dir=path.join(base,'project'),saved=path.join(base,'look.json');
  await project(dir,say);
  let snapshot=await exists(saved)?JSON.parse(await fs.readFile(saved,'utf8')):null;
  if(!snapshot||Date.now()-snapshot.takenAt>15*60000) {
    snapshot=await look();
    await fs.writeFile(saved,json(snapshot));
  }
  const cut=scenes(snapshot,notes?JSON.parse(await fs.readFile(path.resolve(notes),'utf8')):{});
  const manifest=path.join(dir,'film.json');
  const current=JSON.parse(await fs.readFile(manifest,'utf8'));
  await fs.writeFile(manifest,json({...current,name:`Hoot, ${new Date(snapshot.takenAt).toLocaleString('en-GB')}`,scenes:cut}));
  await fs.copyFile(path.join(here,'Scene.jsx'),path.join(dir,'src/Scene.jsx'));
  await vh('render',dir);
  const stamp=new Date(snapshot.takenAt-new Date().getTimezoneOffset()*60000).toISOString().slice(0,16).replace(/[-:]/g,'').replace('T','-');
  const reel=path.join(base,'reels',`hoot-${stamp}.mp4`);
  await fs.mkdir(path.dirname(reel),{recursive:true});
  await fs.copyFile(path.join(dir,'out/film.mp4'),reel);
  if(open&&process.platform==='darwin')await run('open',[reel]);
  const waiting=cut.at(-1).hoot.items??[];
  say(`${reel}\n${cut.reduce((sum,scene)=>sum+scene.seconds,0)} seconds, ${snapshot.terminals.length} terminal${snapshot.terminals.length===1?'':'s'}, looked at ${new Date(snapshot.takenAt).toLocaleTimeString()}.`);
  say(waiting.length?`Needs you:\n${waiting.map(item=>`- ${item.title}: ${item.needs}`).join('\n')}`:'Nothing needs you.');
  return {reel,scenes:cut};
}

async function main() {
  const [command,...rest]=process.argv.slice(2);
  const option=name=>{const at=rest.indexOf(`--${name}`);return at<0?undefined:rest[at+1];};
  if(command==='look') {
    const snapshot=await look(),dir=await home();
    await fs.mkdir(dir,{recursive:true});
    await fs.writeFile(path.join(dir,'look.json'),json(snapshot));
    console.log(digest(snapshot));
  } else if(command==='film') {
    await film({notes:option('notes'),open:!rest.includes('--no-open')});
  } else {
    console.log('Hoot: a short film of what every Orca terminal is doing.\n\n'
      +'hoot.mjs look                              Read every terminal, save the look, print a digest\n'
      +'hoot.mjs film [--notes <file>] [--no-open]  Render the film from the last look (a new one if it is over 15 minutes old)\n');
    if(command&&command!=='help'&&command!=='--help')process.exitCode=1;
  }
}

if(process.argv[1]&&await fs.realpath(process.argv[1]).catch(()=>'')===fileURLToPath(import.meta.url))main().catch(error=>{console.error(error.message);process.exitCode=1;});
