(() => {
  const byId = id => document.getElementById(id);
  const street = byId('street'), world = byId('world'), avenue = byId('avenue');
  const player = byId('play'), motion = byId('motion');
  const frames = [...document.querySelectorAll('.frame')];
  const times = [...byId('moments').children];
  const lastBeat = frames.length-1;
  const reduced = matchMedia('(prefers-reduced-motion: reduce)');
  const interval=3000;
  const route=[-16.65,-12.3,-7.15,-3.8,.1,5.05,10.1,14.4];
  const stops=['walk','dinner','hall','change','crossing','spring','reply','end'];
  let beat = -1, wanted = !reduced.matches, inView = false, timer = 0;
  let elapsed=0, started=0;
  function offset(now){
    return Math.max(0,Math.min(interval,elapsed+(timer?now-started:0)));
  }
  function journey(now){
    if(reduced.matches||beat===lastBeat)return {x:route[beat],moving:0};
    // Coast through intermediate stops, breaking stride to read the interruption.
    const start=beat===0||beat===3, end=beat===2||beat===6;
    const u=Math.max(0,(offset(now)/interval-(beat===3?.25:0))/(beat===3?.75:1));
    const ramp=.26, length=1-ramp*(Number(start)+Number(end))/2;
    const ease=d=>d*d/(2*ramp);
    const portion=start&&u<ramp?ease(u):
      end&&u>1-ramp?length-ease(1-u):u-(start?ramp/2:0);
    const moving=Math.min(1,start?u/ramp:1,end?(1-u)/ramp:1);
    return {x:route[beat]+(route[beat+1]-route[beat])*portion/length,moving};
  }

  // Playback has its own clock. The page never moves when the replay changes.
  function syncPlayer(){
    const run = wanted && inView && !document.hidden && beat < lastBeat;
    if(!run&&timer){
      elapsed=offset(performance.now());
      clearTimeout(timer);timer=0;
    }else if(run&&!timer){
      started=performance.now();
      timer=setTimeout(()=>select(beat+1),interval-elapsed);
      refresh();
    }
    player.textContent=run?'Ⅱ':'▶';
    player.title=run?'Pause replay':beat===lastBeat?'Replay the day':'Play the day';
    player.setAttribute('aria-label',player.title);
  }
  function select(i){
    clearTimeout(timer);timer=elapsed=0;
    beat=i;
    if(i===lastBeat)wanted=false;
    frames.forEach((panel,idx)=>panel.hidden=i!==idx);
    times.forEach((button,idx)=>button.setAttribute('aria-current',String(i===idx)));
    const {scene,line}=frames[i].dataset;
    byId('sceneName').textContent=scene;
    byId('storyLine').textContent=line;
    byId('clock').textContent=byId('storyTime').textContent=times[i].dataset.t;
    byId('island').textContent=i===lastBeat?'Passed':i===3?'Interruption':scene;
    byId('screens').scrollTop=0;
    byId('moments').style.setProperty('--played',i/lastBeat*100+'%');
    avenue.dataset.frame=stops[i];
    syncPlayer();
    refresh();
  }
  player.hidden=false;
  player.onclick=()=>{
    wanted=!timer;
    // A reader can press Play even with only the lower controls in view.
    if(wanted)inView=true;
    if(wanted&&beat===lastBeat)select(0);
    else syncPlayer();
  };
  times.forEach((button,i)=>button.onclick=()=>{wanted=false;select(i)});
  document.querySelector('.go .main').addEventListener('click',e=>{
    if(e.ctrlKey||e.metaKey||e.shiftKey||e.altKey)return;
    wanted=!reduced.matches;
    select(0);
  });
  function deepLink(){
    if(location.hash==='#meetup'){
      wanted=false;
      select(3);
    }
  }
  addEventListener('hashchange',deepLink);

  // Share the WebGL context between views. A paused street needs no redraws.
  const coast=byId('coast'), hall=byId('hall'), context=hall.getContext('2d');
  let draw, request=0, scrollFrame=0, t=0, last=0, previous='';
  let paused=reduced.matches, visible=false, nearStreet=false, dusk=false, night=false;
  function render(now){
    request=0;
    if(!draw||document.hidden)return;
    const walking=nearStreet&&timer&&!reduced.matches;
    const key=beat+':'+offset(now)+':'+coast.clientWidth+'x'+coast.clientHeight;
    if(nearStreet&&previous!==key){
      draw({street:true,beat,after:0,night:0,t:0,...journey(now)});
      if(hall.width!==coast.width||hall.height!==coast.height){
        hall.width=coast.width;hall.height=coast.height;
      }
      context.clearRect(0,0,hall.width,hall.height);
      context.drawImage(coast,0,0);
      previous=key;
      avenue.classList.add('painted');avenue.classList.remove('fallback');
    }
    const delta=Math.min(110,now-last);
    last=now;
    if(visible){
      if(!paused)t+=delta/1000;
      draw({beat:dusk||night?lastBeat:0,after:dusk||night?1:0,night:night?1:0,t});
      world.classList.add('ready');
    }
    if(walking||(visible&&!paused))request=requestAnimationFrame(tick);
  }
  function tick(now){
    if(now-last>=(nearStreet&&timer?31:48))render(now);
    else request=requestAnimationFrame(tick);
  }
  function refresh(){
    if(!request&&draw&&!document.hidden)request=requestAnimationFrame(render);
  }
  function update(){
    scrollFrame=0;
    const r=street.getBoundingClientRect(), h=innerHeight;
    const hz=byId('horizon').getBoundingClientRect();
    const nightView=document.querySelector('.night-view').getBoundingClientRect();
    const fraction=(Math.min(h,r.bottom)-Math.max(0,r.top))/Math.min(h,r.height);
    inView=fraction>=.56;
    nearStreet=r.top<h+80&&r.bottom>-80;
    if(r.top<h&&r.bottom>0&&!draw)avenue.classList.add('fallback');
    syncPlayer();
    night=nightView.top<h+120&&nightView.bottom>-150;
    dusk=!night&&hz.top<h&&hz.bottom>0;
    visible=r.top>0||dusk||night;
    world.dataset.frame=night?'night':dusk?'dusk':'dawn';
    world.classList.toggle('dusk',dusk);
    world.classList.toggle('dark',night);
    world.style.transform=visible&&!dusk&&!night?'translateY('+Math.min(0,r.top-h)+'px)':'';
    byId('sunlight').style.transform=dusk?'translateY(20vh)':'';
    refresh();
  }
  const schedule=()=>{if(!scrollFrame)scrollFrame=requestAnimationFrame(update)};
  addEventListener('scroll',schedule,{passive:true});
  addEventListener('resize',schedule);
  addEventListener('pageshow',schedule);
  document.addEventListener('visibilitychange',update);
  function setMotion(value){
    paused=value;world.classList.toggle('paused',paused);
    motion.textContent=paused?'▶':'Ⅱ';motion.title=paused?'Animate town':'Pause town animation';
    motion.setAttribute('aria-label',motion.title);
    update();
  }
  motion.onclick=()=>setMotion(!paused);
  reduced.addEventListener('change',()=>{
    if(reduced.matches)wanted=false;
    setMotion(reduced.matches);
  });

  select(0);deepLink();setMotion(paused);
  async function start(){
    if(navigator.connection?.saveData)return;
    const gl=coast.getContext('webgl2',{alpha:true,antialias:false,powerPreference:'low-power'});
    if(!gl)return;
    const {harbour}=await import('./harbour.js');
    draw=harbour(coast,gl);motion.hidden=false;refresh();
  }
  coast.addEventListener('webglcontextlost', e=>{
    e.preventDefault();draw=null;previous='';motion.hidden=true;
    world.classList.remove('ready');
    context.clearRect(0,0,hall.width,hall.height);
    avenue.classList.remove('painted');
    avenue.classList.add('fallback');
  });
  coast.addEventListener('webglcontextrestored',()=>start().catch(console.warn));
  start().catch(console.warn);
})();
