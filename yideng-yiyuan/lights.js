'use strict';
(() => {
const $ = id => document.getElementById(id);
const bg=$('scene'), sky=$('sky'), view=$('app'), ctx=sky.getContext('2d');
const settings=$('overlay'), light=matchMedia('(prefers-color-scheme:light)'), reduce=matchMedia('(prefers-reduced-motion:reduce)');
const wishes=[
 ['平安','岁岁平安','每一程出发，都有平安抵达'],
 ['团圆','灯火可亲','万家灯火里，有一盏为你而留'],
 ['如意','新岁如意','所行皆坦途，所盼皆如愿'],
 ['喜乐','长乐未央','家人闲坐，灯火可亲'],
 ['顺遂','一路顺风','愿你出发有晴天，归来有笑颜'],
 ['安康','阖家安康','愿一家人，常相伴，常欢喜'],
 ['丰年','花开富贵','春风入户，好事满堂'],
 ['福满','福满人间','山河锦绣，岁月常新']
];
const key='yideng-yiyuan:1';
let prefs={count:0,motion:!reduce.matches,words:true};
try{
 const p=JSON.parse(localStorage.getItem(key));
 if(p&&Number.isSafeInteger(p.count)&&p.count>=0)prefs={count:p.count,motion:!!p.motion,words:!!p.words};
}catch(e){}
function save(){try{localStorage.setItem(key,JSON.stringify(prefs))}catch(e){}}
const TAU=Math.PI*2, {sin,cos}=Math, clamp=(x,a=0,b=1)=>Math.max(a,Math.min(b,x));
let seed=704;
const rnd=()=>((seed=seed*16807%2147483647)/2147483647);
let W=0,H=0,S=0,D=1,base=0,titleY=0,t=0,old=0,frame=0,dead=0,pending=0,pointer=null,held=null;
let launched=[], flecks=[], sprites=new Map();
const stars=Array.from({length:132},()=>[rnd(),rnd(),rnd()*6,rnd()]);
const ripples=Array.from({length:115},()=>[rnd(),rnd(),rnd()*6,rnd()]);
const flock=Array.from({length:26},(_,i)=>({x:rnd(),z:.014+.034*rnd(),s: .013+rnd()*.019,phase:rnd(),a:rnd()*TAU,red:i%4===0}));
// Only the transparent animation layer is redrawn on each frame.
const backgrounds = [
  [1536,'backgrounds/jiangnan-1536.webp'],
  [2304,'jiangnan.webp'],
  [3072,'backgrounds/jiangnan-3072.webp'],
  [3840,'backgrounds/jiangnan-3840.webp'],
  [4608,'backgrounds/jiangnan-4608.webp'],
  [6144,'backgrounds/jiangnan-6144.webp']
];
const badSources=new Set();
let active=null, loading=null, switchTimer=0;
let moonX=0,moonY=0,moonR=0,towerX=0,towerTop=0,towerR=0;
function selectArt(pixels){
  const available=backgrounds.filter(([w])=>!badSources.has(w));
  return available.find(([w])=>w>=Math.ceil(pixels-.01)) || available[available.length-1];
}
function setArt(entry){
  if(!entry){
    if(!active)$('resolution').textContent='背景加载失败';
    return;
  }
  const [width,url]=entry;
  if(active?.naturalWidth===width || loading?.size===width)return;
  const image=new Image();
  loading={size:width,image};
  image.alt='';image.decoding='async';image.draggable=false;
  image.onload=async()=>{
    try{if(image.decode)await image.decode()}catch{/* onload already succeeded */}
    if(loading?.image!==image)return;
    loading=null;
    active=image;
    bg.replaceChildren(image);
    bg.style.setProperty('--panorama','url("'+url+'")');
    $('resolution').textContent=image.naturalWidth+' × '+image.naturalHeight;
  };
  image.onerror=()=>{
    if(loading?.image!==image)return;
    loading=null;badSources.add(width);
    // An already painted landscape stays visible if the next tier fails.
    const fallback=[...backgrounds].reverse().find(([w])=>w<width && !badSources.has(w));
    if(!active)setArt(fallback||selectArt(width));
    else if(fallback && fallback[0]>active.naturalWidth)setArt(fallback);
  };
  image.src=url;
}
function landscape(dpr){
  // On narrower screens keep the moon, boat and pagoda in the central crop.
  // On very wide screens preserve the top of the moon and the boat reflection.
  const crop=W<H?1.42:1.2;
  const width=Math.min(3.84*H,Math.max(W,Math.min(crop*W,3*H)));
  const height=width/3;
  const top=height>H?(H-height)*.74:H-height;
  base=top+.77*height;
  moonX=W*.5-.265*width;moonY=top+.307*height;moonR=.109*height;
  towerX=W*.5+.246*width;towerTop=top+.329*height;towerR=.035*width;
  Object.assign(bg.style,{width:width+'px',height:height+'px',left:(W-width)/2+'px',top:top+'px'});
  bg.classList.toggle('extend',width<W-.01);
  bg.classList.toggle('fadeSky',top>0);
  const pixels=width*dpr;
  const entry=selectArt(pixels);
  clearTimeout(switchTimer);
  if(loading && loading.size!==entry?.[0]){
    const pendingImage=loading.image;loading=null;
    pendingImage.onload=pendingImage.onerror=null;
    pendingImage.removeAttribute('src');
  }
  if(!active){setArt(entry);return}
  // Wait for window changes to settle before fetching a different tier.
  const current=active.naturalWidth;
  if(!entry||entry[0]===current||loading)return;
  switchTimer=setTimeout(()=>setArt(entry),entry[0]<current?360:140);
}
function resize(){
  const bounds=view.getBoundingClientRect();
  W=Math.max(bounds.width,1);H=Math.max(bounds.height,1);S=Math.min(H,W*.67);
  const dpr=window.devicePixelRatio||1;
  landscape(dpr);
  D=Math.min(dpr,2,Math.sqrt(4600000/(W*H)),4096/W,4096/H);
  titleY=H*(W/H<1?.29:W/H<2?.30:.285);
  view.style.setProperty('--titleY',titleY+'px');
  const x=Math.max(1,Math.round(W*D)),y=Math.max(1,Math.round(H*D));
  if(sky.width!==x || sky.height!==y){
    sky.width=x;sky.height=y;
    ctx.setTransform(x/W,0,0,y/H,0,0);
  }
  draw();
}
function schedule(){cancelAnimationFrame(pending);pending=requestAnimationFrame(resize)}
window.addEventListener('resize',schedule);
window.addEventListener('online',()=>{badSources.clear();schedule()});
if(window.ResizeObserver)new ResizeObserver(schedule).observe(view);
if(window.visualViewport)visualViewport.addEventListener('resize',schedule);
if(light.addEventListener)light.addEventListener('change',schedule);else light.addListener(schedule);
// A browser can change its pixel ratio without resizing the CSS viewport.
function watchDensity(){
  const mq=matchMedia('(resolution: '+(window.devicePixelRatio||1)+'dppx)');
  function changed(){
    if(mq.removeEventListener)mq.removeEventListener('change',changed);else mq.removeListener(changed);
    watchDensity();schedule();
  }
  if(mq.addEventListener)mq.addEventListener('change',changed);else mq.addListener(changed);
}
watchDensity();
function glow(c,x,y,r,mid,edge) {
 const a=c.createRadialGradient(x,y,0,x,y,r);
 a.addColorStop(0,mid);a.addColorStop(.42,edge);a.addColorStop(1,'rgba(255,114,11,0)');
 c.fillStyle=a;c.fillRect(x-r,y-r,r*2,r*2)
}
// Templates for the translucent rice paper, curved seams, and the glowing opening.
function lantern(word,red=false){
 const id=word+(red?'r':'a');
 if(sprites.has(id))return sprites.get(id);
 const object=document.createElement('canvas'), big=word.length>0;
 object.width=object.height=big?720:360;
 const c=object.getContext('2d'),scale=object.width/336;
 c.translate(object.width/2,object.height/2);c.scale(scale,scale);
 glow(c,0,9,164,'#ffb340b8','#ff7a102c');
 glow(c,0,11,96,'#fff89abf','#ff9f145c');
 const path = new Path2D('M-40 -39 Q-39 -48 -32 -51 Q-1 -59 32 -51 Q39 -49 40 -39 Q44 -7 28 47 Q0 58 -28 47 Q-43 -5 -40 -39Z');
 c.save();c.clip(path);
 const paper=c.createLinearGradient(0,-58,0,53);
 paper.addColorStop(0,red?'#a31a09':'#d53809');
 paper.addColorStop(.09,red?'#ee3610':'#ff6c20');
 paper.addColorStop(.45,red?'#ff5820':'#ffab3d');
 paper.addColorStop(.83,red?'#ffb92e':'#ffde72');
 paper.addColorStop(1,'#fff4bf');
 c.fillStyle=paper;c.fillRect(-60,-60,120,120);
 glow(c,0,25,60,'#fffab2de','#ffee6255');
 c.fillStyle=red?'#90040059':'#b92e0047';
 for(const m of [-1,1]){
  c.save();c.scale(m,1);c.beginPath();c.moveTo(27,-53);c.quadraticCurveTo(29,0,19,50);c.lineTo(46,60);c.lineTo(47,-60);c.fill();
  c.strokeStyle='#ffed9b9c';c.lineWidth=.85;c.stroke();
  c.strokeStyle='#6f220038';
  c.beginPath();c.moveTo(37,-50);c.quadraticCurveTo(37,0,23,51);c.stroke();
  c.restore();
 }
 c.strokeStyle='#ffd78788';c.lineWidth=.68;
 for(let j=-46;j<=44;j+=6){c.beginPath();c.moveTo(-41,j);c.quadraticCurveTo(0,j+7,41,j);c.stroke()}
 c.lineWidth=1.55;c.strokeStyle='#fff0b2a1';
 for(const n of [-48,-45,37,40]){c.beginPath();c.moveTo(-42,n);c.quadraticCurveTo(0,n+12,42,n);c.stroke()}
 c.restore(); c.lineWidth=.9;c.strokeStyle='#ffe087c2';c.stroke(path);
 if(big){
   c.textAlign='center';c.textBaseline='middle';
   c.font='bold 22px "KaiTi", "STKaiti", "Noto Serif CJK SC", serif';c.fillStyle='#8a220afa';
   c.fillText(word[0],0,-13);c.fillText(word[1],0,12)
 }
 c.beginPath();c.ellipse(0,47,27,5.4,0,0,TAU);
 c.fillStyle='#b8480b';c.fill();c.strokeStyle='#ffde70';c.lineWidth=1.6;c.stroke();
 glow(c,0,44.5,25,'#fffde8','#fff894aa');
 c.fillStyle='#fffedb';c.beginPath();c.ellipse(0,46,7.5,2.5,0,0,TAU);c.fill();
 sprites.set(id,object);return object
}
function lamp(x,y,size,rot,alpha,word='',red=false){
 if(alpha<.008||size<.5)return;
 ctx.save();ctx.translate(x,y);ctx.rotate(rot);ctx.globalAlpha=clamp(alpha);
 const r=size*1.55;ctx.drawImage(lantern(word,red),-r,-r,2*r,2*r);ctx.restore()
}
function spark(x,y,n=12){
 if(reduce.matches)return;
 for(let j=0;j<n;j++){
   const a=rnd()*TAU, v=(.02+rnd()*.08)*S;
   flecks.push({x,y,a:cos(a)*v,b:sin(a)*v-.018*S,start:t,life:.4+.8*rnd(),r:Math.max(1,S*(.0009+rnd()*.0025))});
 }
 if(flecks.length>180)flecks.splice(0,flecks.length-180);
}
// Positions in the painting move as the viewport crops or exposes the shores.
function clearOfLandmarks(x,y,r){
 return Math.hypot(x-moonX,y-moonY)>moonR+r &&
   (Math.abs(x-towerX)>towerR+r || y<towerTop-r || y>base+r);
}
function draw(){
 ctx.clearRect(0,0,W,H);
 if(!reduce.matches){
  ctx.fillStyle=light.matches?'#ffedb9':'#ffce79';
  for(const [x,y,p,u] of stars){
    const v=.52+.48*sin(t*(.55+u)+p);
    const a=x*W+sin(p+t*.13)*.023*S, b=H*((y-t*.005*(.1+u)+1000)%1)*.87;
    const r=(.0005+.0016*u)*S;
    ctx.globalAlpha=.16+.74*v;ctx.beginPath();ctx.arc(a,b,r,0,TAU);ctx.fill();
    if(u>.83&&v>.91){ctx.fillRect(a-2.7*r,b-.21*r,r*5.4,.42*r);ctx.fillRect(a-.21*r,b-3*r,.42*r,6*r)}
  }
  for(const [x,y,p,u] of ripples){
    const cy=base+(H-base)*(.09+y*.89);
    ctx.globalAlpha=(.5+.5*sin(p+t*(.9+u)))*.40;
    ctx.fillRect(x*W+S*.012*sin(t*.44+p),cy,(.003+.024*u)*S,Math.max(.65,.0013*S));
  }
  ctx.globalAlpha=1;
 }
 if(prefs.motion){
   const time=reduce.matches?0:t;
   for(const f of flock){
     const progress=(f.phase+f.s*time)%1;
     const y=H*(.735-progress*.82),x=W*f.x+S*(.04*sin(time*.21+f.a));
     const clear=Math.abs(x-W*.5)<Math.min(.225*W,.43*H)&& Math.abs(y-titleY)<H*.18;
     const alpha=clamp(progress*6)*clamp((1-progress)*6)*(clear||!clearOfLandmarks(x,y,f.z*S*.5)?.09:.91);
     lamp(x,y,f.z*S*(.85+.24*progress),sin(f.a+time*.7)*.13,alpha,'',f.red);
   }
   // Lanterns in the foreground drift more slowly than the rising wishes.
   const big=[[.185,.47,.107,1.7],[.29,.16,.056,3],[.78,.24,.093,4.4],[.878,.436,.047,2.2],[.32,.528,.039,1.3],[.68,.487,.057,5.8]];
   for(let j=0;j<big.length;j++){
     const [u,v,z,p]=big[j];
     const centerX=u*W, centerY=v*H;
     const x=centerX+.02*S*cos(time*.19+p),y=centerY+.025*S*sin(time*.38+p);
     if(!clearOfLandmarks(centerX,centerY,S*(.55*z+.032)))continue;
     if(Math.abs(centerY-titleY)<H*.18&&Math.abs(centerX-W*.5)<Math.min(.20*W,.37*H))continue;
     lamp(x,y,S*z,.105*sin(time*.53+p),.97,'',j%3===0 || j===2);
   }
 }
 for(const l of launched){
   const a=t-l.start, p=a/l.life;
   if(p>=1)continue;
   const s=S*(.074+.101*(1-p))*(.50+.5*clamp(a*4));
   const q=reduce.matches?.02*p:Math.pow(p,1.23);
   const x=l.x*W+(reduce.matches?0:(sin(a*.83+l.seed)-sin(l.seed))*.042*S+l.wind*S*q);
   const y=(l.y-(l.y+.10)*q)*H;
   lamp(x,y,s,reduce.matches?0:.078*sin(a*1.45+l.seed),clamp((1-p)*6),l.word,l.red);
 }
 if(held) lamp(held.x*W,held.y*H,S*.172,0,1,held.word,held.red);
 for (const f of flecks){
   const a=t-f.start,p=a/f.life;if(p>=1)continue;
   ctx.globalAlpha=1-p;ctx.fillStyle='#ffe196';ctx.beginPath();
   ctx.arc(f.x+f.a*a,f.y+f.b*a-.016*S*a*a,f.r*(1-p*.68),0,TAU);ctx.fill();
 }
 ctx.globalAlpha=1;
}
function setTitle(w){
 $('title').classList.toggle('bless',!!w);
 $('word').textContent=w?w[1]:'一灯一愿';
 $('stamp').textContent=w?'祈福':'新春';
 $('hint').textContent=w?w[2]:'轻触屏幕，放飞心愿灯';
 $('title').classList.remove('reveal');void $('title').offsetWidth;$('title').classList.add('reveal');
}
function present(){return settings.hidden&&!document.hidden}
function tick(now){
 if(!present()){frame=0;return}
 frame=requestAnimationFrame(tick);
 const dt=now-old;
 if(dt<(reduce.matches?100:1000/40))return;
 old=now;t+=Math.min(.13,dt*.001);
 if(dead&&t>dead){dead=0;setTitle(null)}
 while(launched.length&&launched[0].start+launched[0].life<t)launched.shift();
 if(flecks.length)flecks=flecks.filter(f=>t-f.start<f.life);
 draw();
}
function syncRun(){
 cancelAnimationFrame(frame);frame=0;old=performance.now();
 if(present())frame=requestAnimationFrame(tick);
 else{held=null;pointer=null;save()}
}
function coords(x,y){
 return {x:clamp(x/W,.08*S/W,1-.08*S/W),y:clamp((y-S*.068)/H,.105,.91)};
}
function place(x,y){
 const spot=coords(x,y);
 held={...spot,seed:rnd()*TAU,wind:(rnd()-.5)*.22,life:reduce.matches?3:6+spot.y*5,word:wishes[prefs.count%wishes.length][0],red:prefs.count%2===0};
 spark(spot.x*W,spot.y*H,8);
}
function release(){
 if(!held)return;
 const w=wishes[prefs.count%wishes.length];
 // Keep released paper lanterns clear of the short blessing in the middle.
 if(Math.abs(held.x-.5)<.22&&Math.abs(held.y-titleY/H)<.17)held.y=titleY/H+.23;
 launched.push({...held,start:t});if(launched.length>20)launched.shift();
 spark(held.x*W,held.y*H,24);held=null;pointer=null;
 prefs.count++;save();
 if(prefs.words){setTitle(w);dead=t+4.6}
 draw()
}
sky.addEventListener('pointerdown',e=>{
 if(pointer!==null||!e.isPrimary||e.button!==0||!present())return;
 pointer=e.pointerId;sky.setPointerCapture(pointer);place(e.clientX,e.clientY)
});
sky.addEventListener('pointermove',e=>{
 if(e.pointerId!==pointer||!held)return;
 const xy=coords(e.clientX,e.clientY);
 if(Math.hypot((xy.x-held.x)*W,(xy.y-held.y)*H)>S*.006)spark(e.clientX,e.clientY,3);
 Object.assign(held,xy)
});
sky.addEventListener('pointerup',e=>{if(e.pointerId===pointer)release()});
for(const ev of ['pointercancel','lostpointercapture'])sky.addEventListener(ev,e=>{if(pointer===e.pointerId){held=null;pointer=null}});
function one(){if(present()&&!held){place((.32+.36*rnd())*W,.82*H);release()}}
sky.addEventListener('keydown',e=>{if(!e.repeat&&(e.key==='Enter'||e.key===' ')){e.preventDefault();one()}});
sky.addEventListener('click',e=>{if(e.detail===0&&!e.pointerType)one()});
function reflect(){
 for(const k of ['motion','words'])$(k).setAttribute('aria-checked',String(prefs[k]));
 $('total').textContent=prefs.count+' 盏';
}
function menu(show){
 settings.hidden=!show;
 sky.tabIndex=show?-1:0;
 if(show){reflect();$('close').focus()}else $('settings').focus({preventScroll:true});
 syncRun()
}
$('settings').onclick=()=>menu(true);$('close').onclick=()=>menu(false);
settings.onclick=e=>{if(e.target===settings)menu(false)};
document.addEventListener('keydown',e=>{
 if(settings.hidden)return;
 if(e.key==='Escape')menu(false);
 if(e.key==='Tab'){
  if(e.shiftKey&&document.activeElement===$('close')){e.preventDefault();$('words').focus()}
  if(!e.shiftKey&&document.activeElement===$('words')){e.preventDefault();$('close').focus()}
 }
});
for(const k of ['motion','words'])$(k).onclick=()=>{
 prefs[k]=!prefs[k];reflect();save();
 if(k==='words'&&!prefs.words){dead=0;setTitle(null)}
 draw()
};
let timer;
function message(text){$('tip').textContent=text;$('tip').hidden=false;clearTimeout(timer);timer=setTimeout(()=>$('tip').hidden=true,3200)}
const isFull=()=>document.fullscreenElement||document.webkitFullscreenElement;
function fullUI(){
 view.toggleAttribute('data-full',!!isFull());$('full').title=isFull()?'退出全屏':'进入全屏';
 $('full').setAttribute('aria-label',$('full').title);schedule();
}
const fail=()=>message('暂时无法切换全屏，可以在当前窗口继续放灯');
$('full').onclick=async()=>{
 try{
   if(isFull())await (document.exitFullscreen||document.webkitExitFullscreen).call(document);
   else await (view.requestFullscreen||view.webkitRequestFullscreen).call(view);
 }catch(e){fail()}fullUI()
};
for(const ev of ['fullscreenchange','webkitfullscreenchange'])document.addEventListener(ev,fullUI);
for(const ev of ['fullscreenerror','webkitfullscreenerror'])document.addEventListener(ev,fail);
document.addEventListener('visibilitychange',syncRun);window.addEventListener('pagehide',save);window.addEventListener('pageshow',syncRun);
resize();syncRun()
})();
