import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import {validate} from '../lib/project.mjs';
import {ago,describe,digest,limits,look,rank,redact,scenes,tidy} from '../skills/hoot/hoot.mjs';

const now=Date.UTC(2026,11,6,10,0,0);
const brand={background:'#F6F3EC',foreground:'#10143A',accent:'#FFD21F',fontFamily:'Arial, sans-serif'};
const terminal=(n,state,extra={})=>describe(
  {handle:`term_${n}`,title:`✳ Task ${n}`,worktreePath:`/work/repo-${n}`,branch:'refs/heads/main',tabId:`tab${n}`,leafId:`leaf${n}`,lastOutputAt:now-n*60000},
  {repo:`repo-${n}`,displayName:'main'},
  state&&{agentType:'claude',state,stateStartedAt:now-n*60000,prompt:`Do thing ${n}`,lastAssistantMessage:`Did **thing** ${n}. More detail follows.`,toolName:'Bash'},
  [`output line ${n}`],'',now,extra.self??'term_none');
const snapshot=count=>({version:1,takenAt:now,terminals:rank(Array.from({length:count},(_,i)=>terminal(i+1,['working','done','blocked'][i%3])))});

test('credentials on a terminal screen never reach the snapshot',()=>{
  const fake=`sk-${'a1B2'.repeat(6)}`;
  for(const line of [
    `export OPENAI_API_KEY=${fake}`,
    `Authorization: Bearer ${'Zx9'.repeat(10)}`,
    `ghp_${'a1B2c3D4'.repeat(4)} pushed`,
    `postgres://admin:hunter2secret@db.internal/app`,
    `password: correct-horse-battery`,
    `digest ${'ab12'.repeat(10)}`
  ]) {
    const shown=redact(line);
    assert.match(shown,/\[hidden\]/,line);
    assert.doesNotMatch(shown,/a1B2a1B2|Zx9Zx9|hunter2|correct-horse|ab12ab12/,line);
  }
  const plain='Move docs/ into /Users/someone/Documents/project-2/src and run 3 tests (max_tokens: 4096)';
  assert.equal(redact(plain),plain);
});

test('the screen excerpt keeps what was said and drops the input box, borders and status bar',()=>{
  const lines=tidy(['  ┌──────┬──────┐','  │ name │ size │','  └──────┴──────┘','  Want me to do that?','','─'.repeat(60),'❯','─'.repeat(60),'  ⏵⏵ auto mode on']);
  assert.deepEqual(lines,['│ name │ size │','Want me to do that?']);
  assert.equal(tidy(Array.from({length:60},(_,i)=>`line ${i}`)).length,limits.screen);
});

test('terminals that need the user come first, and this terminal comes last',()=>{
  const ranked=rank([terminal(1,'done'),terminal(2,'working',{self:'term_2'}),terminal(3,'working'),terminal(4,null),terminal(5,'blocked')]);
  assert.deepEqual(ranked.map(item=>item.handle),['term_5','term_3','term_1','term_4','term_2']);
  assert.equal(ranked[0].status,'Claude has been blocked for 5 min');
  assert.equal(ranked[2].status,'Claude finished 1 min ago');
  assert.equal(ranked[3].status,'Quiet for 4 min');
  assert.equal(ranked[4].status,'Claude is making this film');
  assert.equal(ranked[2].title,'Task 1');
  assert.equal(ranked[2].said,'Did thing 1. More detail follows.');
  assert.equal(ago(now-90*60000,now),'2 h');
});

test('every film is valid for the harness and never longer than 30 seconds',async()=>{
  for(const count of [0,1,2,3,4,5,6,9,14]) {
    const cut=scenes(snapshot(count));
    const report=await validate('.',{version:1,name:'Hoot',width:1920,height:1080,fps:30,brand,assets:[],scenes:cut});
    assert.deepEqual(report.errors,[],`${count} terminals`);
    assert.ok(report.seconds<=30,`${count} terminals ran ${report.seconds}s`);
    assert.equal(cut.filter(scene=>scene.variant==='terminal').length,Math.min(count,limits.featured));
    if(count)assert.equal(cut[0].hoot.rows.length+cut[0].hoot.more,count);
  }
});

test('without notes a finished or blocked terminal needs the user, and a working one does not',()=>{
  const cut=scenes(snapshot(3));
  assert.equal(cut[0].headline,'3 terminals. 2 need you.');
  assert.deepEqual(cut.at(-1).hoot.items.map(item=>item.title),['Task 3','Task 2']);
  const working=cut.find(scene=>scene.hoot.title==='Task 1').hoot;
  assert.equal(working.needs,'');
  assert.equal(working.doing,'Did thing 1.');
  assert.equal(working.label,'Now');
});

test('notes replace the default wording and can clear a terminal from the needs list',()=>{
  const cut=scenes(snapshot(3),{terminals:{1:{doing:'Waiting on a database password.',needs:'Give it the staging password.'},3:{doing:'Finished the report.',needs:''}}});
  assert.equal(cut[0].headline,'3 terminals. 1 needs you.');
  assert.deepEqual(cut.at(-1).hoot.items,[{title:'Task 3',needs:'Give it the staging password.'}]);
  assert.equal(cut[1].hoot.doing,'Waiting on a database password.');
  assert.throws(()=>scenes(snapshot(3),{terminals:{1:{needs:'x'.repeat(limits.needs+1)}}}),/terminal 1 needs: 111 characters, at most 110/);
  assert.throws(()=>scenes(snapshot(3),{terminals:{7:{doing:'Nothing.'}}}),/terminals 1 to 3/);
});

test('a look joins each Orca terminal to its agent and survives one that closed',async t=>{
  const dir=await fs.mkdtemp(path.join(os.tmpdir(),'hoot-'));
  t.after(()=>fs.rm(dir,{recursive:true,force:true}));
  const replies={
    'worktree ps':{worktrees:[{worktreeId:'w1',repo:'shop',displayName:'main',agents:[{paneKey:'t1:l1',agentType:'codex',state:'permission',stateStartedAt:Date.now()-120000,prompt:'Deploy it',lastAssistantMessage:'',toolName:null}]}]},
    'terminal list':{terminals:[
      {handle:'term_a',title:'◐ Deploy',worktreeId:'w1',worktreePath:'/work/shop',branch:'refs/heads/release',tabId:'t1',leafId:'l1',lastOutputAt:1},
      {handle:'term_gone',title:'zsh',worktreeId:'w1',worktreePath:'/work/shop',branch:'refs/heads/release',tabId:'t2',leafId:'l2',lastOutputAt:Date.now()-3600000}
    ]},
    'terminal read term_a':{terminal:{tail:['Allow `npm publish`? (y/n)',`NPM_TOKEN=npm_${'q7W8'.repeat(9)}`],draft:''}}
  };
  const fake=path.join(dir,'orca');
  await fs.writeFile(fake,`#!/usr/bin/env node
const replies=${JSON.stringify(replies)},args=process.argv.slice(2);
const at=args.indexOf('--terminal'),key=args.slice(0,2).join(' ')+(at<0?'':' '+args[at+1]),result=replies[key];
console.log(JSON.stringify(result?{ok:true,result}:{ok:false,error:{message:'terminal_handle_stale'}}));
process.exit(result?0:1);
`,{mode:0o755});
  process.env.HOOT_ORCA=fake;
  t.after(()=>{delete process.env.HOOT_ORCA;});
  const seen=await look();
  assert.deepEqual(seen.terminals.map(item=>[item.title,item.repo,item.branch,item.agent,item.kind]),[['Deploy','shop','release','codex','stuck'],['zsh','shop','release',null,'quiet']]);
  assert.equal(seen.terminals[0].status,'Codex has needed a permission for 2 min');
  assert.deepEqual(seen.terminals[0].screen,['Allow `npm publish`? (y/n)','NPM_TOKEN=[hidden]']);
  assert.deepEqual(seen.terminals[1].screen,[]);
  assert.match(digest(seen),/1\. Deploy\n   where: shop, release\n   state: Codex has needed a permission for 2 min \[permission\]\n   asked: Deploy it/);
  assert.doesNotMatch(JSON.stringify(seen),/q7W8/);
});
