import React from 'react';
import {AbsoluteFill,useCurrentFrame,useVideoConfig,interpolate,Easing} from 'remotion';
import {fontFamily} from './typography';

// Hoot: what every terminal is doing. Ink, paper, and one yellow that only ever means "this needs you".
// hoot.mjs copies this file into the film project on every run, so edit it here, in the skill.
const L=140,W=1640;
const ease=Easing.bezier(.16,1,.3,1);
const prog=(f,start,length=16)=>interpolate(f,[start,start+length],[0,1],{extrapolateLeft:'clamp',extrapolateRight:'clamp',easing:ease});
const serif=b=>({fontFamily:fontFamily(b,'display'),fontWeight:540,fontVariationSettings:'"SOFT" 0, "WONK" 1',letterSpacing:'-.022em'});
const mono='Menlo, "SF Mono", Consolas, "DejaVu Sans Mono", monospace';
const clamp=lines=>({display:'-webkit-box',WebkitBoxOrient:'vertical',WebkitLineClamp:lines,overflow:'hidden'});

const Page=({b,dark,children})=> <AbsoluteFill style={{background:dark?b.foreground:b.background,color:dark?b.background:b.foreground,fontFamily:fontFamily(b,'body'),overflow:'hidden'}}>{children}</AbsoluteFill>;
const Rise=({f,at,children,style})=> <div style={{overflow:'hidden',paddingBottom:'.14em',...style}}><div style={{transform:`translateY(${(1-prog(f,at,18))*110}%)`}}>{children}</div></div>;
const Fade=({f,at,children,style})=> <div style={{opacity:prog(f,at,12),...style}}>{children}</div>;

function Eyes({b,f,size=34}) {
  const lid=1-.92*(prog(f,58,4)-prog(f,62,5));
  const eye={width:size*2,height:size*2,borderRadius:'50%',background:b.accent,position:'relative',transform:`scaleY(${lid})`};
  const pupil={position:'absolute',left:size*.66,top:size*.68,width:size*.8,height:size*.8,borderRadius:'50%',background:b.foreground};
  return <div style={{display:'flex',gap:size*.56}}><div style={eye}><div style={pupil}/></div><div style={eye}><div style={pupil}/></div></div>;
}

// Filled yellow: needs the user. Filled paper: working. Hollow: finished or quiet.
function Dot({b,row,size=20}) {
  const fill=row.needs?b.accent:row.kind==='working'?b.background:'transparent';
  return <div style={{width:size,height:size,borderRadius:'50%',background:fill,boxSizing:'border-box',border:`3px solid ${row.needs?b.accent:b.background}`,opacity:row.needs||row.kind==='working'?1:.5,flex:'none'}}/>;
}

function Roll({scene,project}) {
  const f=useCurrentFrame(),b=project.brand,{lines,rows,more,day,clock}=scene.hoot;
  const pitch=rows.length>6?58:66;
  return <Page b={b} dark>
    <div style={{position:'absolute',left:L,top:84}}><Eyes b={b} f={f}/></div>
    <Fade f={f} at={4} style={{position:'absolute',right:L,top:98,fontSize:30,opacity:prog(f,4,12)*.7}}>{day}, {clock}</Fade>
    <div style={{position:'absolute',left:L,top:206,width:W}}>
      {lines.map((line,index)=> <Rise key={index} f={f} at={4+index*12}><div style={{...serif(b),fontSize:lines.length>1?124:96,lineHeight:1.06}}>{line}</div></Rise>)}
    </div>
    <div style={{position:'absolute',left:L,top:520,width:W}}>
      {rows.map((row,index)=> <Fade key={index} f={f} at={30+index*5} style={{display:'flex',alignItems:'center',gap:26,height:pitch,borderTop:`2px solid ${b.background}2E`}}>
        <Dot b={b} row={row}/>
        <div style={{fontSize:34,fontWeight:600,flex:'0 1 auto',maxWidth:620,whiteSpace:'nowrap',overflow:'hidden',textOverflow:'ellipsis'}}>{row.title}</div>
        <div style={{fontSize:28,opacity:.6,flex:'1 1 0',whiteSpace:'nowrap',overflow:'hidden',textOverflow:'ellipsis'}}>{row.repo}</div>
        <div style={{fontSize:30,flex:'none',color:row.needs?b.accent:b.background,opacity:row.needs?1:.82}}>{row.status}</div>
      </Fade>)}
      {more>0&&<Fade f={f} at={30+rows.length*5} style={{fontSize:28,opacity:prog(f,30+rows.length*5,12)*.6,paddingTop:14}}>and {more} more</Fade>}
    </div>
  </Page>;
}

function Block({f,at,label,children,lines}) {
  return <Fade f={f} at={at}>
    <div style={{fontSize:26,opacity:.6,marginBottom:8}}>{label}</div>
    <div style={{fontSize:37,lineHeight:1.3,...clamp(lines)}}>{children}</div>
  </Fade>;
}

function Terminal({scene,project}) {
  const f=useCurrentFrame(),{durationInFrames}=useVideoConfig(),b=project.brand,t=scene.hoot;
  const where=[t.repo,t.branch].filter(Boolean).join(', ');
  const sweep=prog(f,22,18),scroll=(1-prog(f,6,26))*5;
  const segment=(W-(t.count-1)*14)/t.count;
  return <Page b={b}>
    <div style={{position:'absolute',left:L,top:92,width:790,display:'flex',flexDirection:'column',gap:38}}>
      <div>
        <Fade f={f} at={2} style={{fontSize:28,opacity:prog(f,2,12)*.62,whiteSpace:'nowrap',overflow:'hidden',textOverflow:'ellipsis'}}>{where}</Fade>
        <Rise f={f} at={3} style={{marginTop:10}}><div style={{...serif(b),fontSize:t.title.length>24?74:96,lineHeight:1.06,...clamp(2)}}>{t.title}</div></Rise>
        <Fade f={f} at={12} style={{fontSize:36,fontWeight:600,marginTop:16}}>
          <span style={t.needs?{backgroundImage:`linear-gradient(${b.accent},${b.accent})`,backgroundRepeat:'no-repeat',backgroundSize:`${sweep*100}% 100%`,padding:'.04em .2em',margin:'0 -.2em'}:undefined}>{t.status}</span>
        </Fade>
      </div>
      {t.asked&&<Block f={f} at={18} label="Asked" lines={3}>{t.asked}</Block>}
      {t.doing&&<Block f={f} at={24} label={t.label} lines={4}>{t.doing}</Block>}
      {t.needs&&<Block f={f} at={30} label="Needs you" lines={3}><span style={{fontWeight:600}}>{t.needs}</span></Block>}
    </div>
    <Fade f={f} at={4} style={{position:'absolute',left:1000,top:100,width:780}}>
      <div style={{fontSize:26,opacity:.6,marginBottom:12}}>On screen at {t.clock}</div>
      <div style={{background:b.foreground,color:b.background,borderRadius:20,padding:'30px 0 30px 34px',height:t.screen.length?'auto':120,overflow:'hidden'}}>
        <div style={{fontFamily:mono,fontSize:22,lineHeight:1.62,whiteSpace:'pre',transform:`translateY(${scroll*36}px)`,WebkitMaskImage:'linear-gradient(to right,#000 86%,transparent 99%)',maskImage:'linear-gradient(to right,#000 86%,transparent 99%)'}}>
          {t.screen.length?t.screen.map((line,index)=> <div key={index} style={{opacity:.56+.44*((index+1)/t.screen.length)}}>{line||' '}</div>):<div style={{opacity:.6}}>Nothing readable on screen.</div>}
        </div>
      </div>
    </Fade>
    <div style={{position:'absolute',left:L,bottom:60,width:W,display:'flex',gap:14}}>
      {Array.from({length:t.count},(_,index)=> <div key={index} style={{width:segment,height:6,background:`${b.foreground}26`}}>
        <div style={{width:`${(index<t.index?1:index===t.index?f/durationInFrames:0)*100}%`,height:'100%',background:b.foreground}}/>
      </div>)}
    </div>
  </Page>;
}

function Needs({scene,project}) {
  const f=useCurrentFrame(),b=project.brand,{items,more,busy,count,clock}=scene.hoot;
  const rest=count-items.length-more;
  return <Page b={b} dark>
    <Rise f={f} at={3} style={{position:'absolute',left:L,top:96,width:W}}><div style={{...serif(b),fontSize:items.length?112:140,lineHeight:1.06}}>{scene.headline}</div></Rise>
    {items.length
      ?<div style={{position:'absolute',left:L,top:280,width:W}}>
        {items.map((item,index)=> <Fade key={index} f={f} at={14+index*9} style={{display:'flex',gap:40,alignItems:'baseline',padding:'24px 0',borderTop:`2px solid ${b.background}2E`}}>
          <div style={{fontSize:38,fontWeight:600,color:b.accent,width:520,flex:'none',...clamp(2)}}>{item.title}</div>
          <div style={{fontSize:36,lineHeight:1.3,...clamp(2)}}>{item.needs}</div>
        </Fade>)}
        {more>0&&<Fade f={f} at={14+items.length*9} style={{fontSize:30,opacity:prog(f,14+items.length*9,12)*.6,paddingTop:20}}>and {more} more</Fade>}
      </div>
      :<Fade f={f} at={20} style={{position:'absolute',left:L,top:300,width:W,fontSize:44,opacity:prog(f,20,12)*.86}}>{busy?`${busy} of ${count} terminal${count===1?' is':'s are'} working.`:'Every terminal is quiet.'}</Fade>}
    <div style={{position:'absolute',left:L,right:L,bottom:56,display:'flex',justifyContent:'space-between',fontSize:26,opacity:.6}}>
      <div>{items.length&&rest>0?`The other ${rest===1?'terminal needs':`${rest} terminals need`} nothing from you.`:''}</div>
      <div>Hoot, from Orca at {clock}</div>
    </div>
  </Page>;
}

export const Soundtrack=()=>null;

export function Scene({scene,project}) {
  const View={roll:Roll,terminal:Terminal,needs:Needs}[scene.variant]??Roll;
  return <View scene={scene} project={project}/>;
}
