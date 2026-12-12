import {Simulation, DT, pointAt, illustrativeForecast} from './engine.mjs';
import {Camera} from './camera.mjs';
import './help.mjs';
import {mountFormation} from './intro.mjs';

const $=id=>document.getElementById(id);
const sim=new Simulation();
const camera=new Camera();
const colors={driver:'#68717E',traffic:'#E10600',persistence:'#9BA2AB'};
let booted=false,running=false,resumeAfterFormation=true;
let source='illustrative', connected=false, requestPending=false, generation=0;
let accumulator=0,lastFrame=performance.now(),lastRequest=-1;
let previousPositions=null;
let initialCameraSet=false;
const ctx=$('trackCanvas').getContext('2d'), chart=$('chartCanvas').getContext('2d');

function canvasSize(canvas) {
  const {width,height}=canvas.getBoundingClientRect(),ratio=devicePixelRatio||1;
  if(canvas.width!==Math.round(width*ratio)||canvas.height!==Math.round(height*ratio)) {
    canvas.width=Math.round(width*ratio); canvas.height=Math.round(height*ratio);
  }
  canvas.getContext('2d').setTransform(ratio,0,0,ratio,0,0);
  return {w:width,h:height};
}
function trackProjection(w,h) {
  const points=sim.track.points;
  if(sim.track.id!=='monza') return {
    metresToPixels:Math.min(w,h),
    xy:(x,y)=>({x:x*w,y:y*h}),
  };
  const xs=points.map(p=>p[0]),ys=points.map(p=>p[1]);
  const minX=Math.min(...xs),maxX=Math.max(...xs),minY=Math.min(...ys),maxY=Math.max(...ys);
  const metresToPixels=Math.min((w-48)/(maxX-minX),(h-48)/(maxY-minY));
  const left=(w-(maxX-minX)*metresToPixels)/2,top=(h-(maxY-minY)*metresToPixels)/2;
  return {metresToPixels,xy:(x,y)=>({x:left+(x-minX)*metresToPixels,y:top+(maxY-y)*metresToPixels})};
}
function position(s,w,h,projection) {
  const p=pointAt(sim.track,s),here=projection.xy(p.x,p.y);
  const next=projection.xy(p.x+Math.cos(p.angle),p.y+Math.sin(p.angle));
  return {...here,angle:Math.atan2(next.y-here.y,next.x-here.x)};
}
function pathTrack(context,projection) {
  context.beginPath();
  sim.track.points.forEach(([x,y],i)=>{const p=projection.xy(x,y);i?context.lineTo(p.x,p.y):context.moveTo(p.x,p.y);});
  context.closePath();
}
function pathLane(context,projection,offset) {
  const pts=sim.track.points;
  context.beginPath();
  pts.forEach((point,i)=>{
    const before=pts[(i+pts.length-1)%pts.length],after=pts[(i+1)%pts.length];
    const dx=after[0]-before[0],dy=after[1]-before[1],length=Math.hypot(dx,dy)||1;
    const p=projection.xy(point[0]-dy/length*offset,point[1]+dx/length*offset);
    i?context.lineTo(p.x,p.y):context.moveTo(p.x,p.y);
  });
  context.closePath();
}
function pathRoad(context,projection) {
  const pts=sim.track.points,widths=sim.track.widths,left=[],right=[];
  for(let i=0;i<pts.length;i++) {
    const a=pts[(i+pts.length-1)%pts.length],b=pts[(i+1)%pts.length];
    const dx=b[0]-a[0],dy=b[1]-a[1],length=Math.hypot(dx,dy)||1,nx=-dy/length,ny=dx/length;
    const [rightWidth,leftWidth]=widths[i];
    left.push(projection.xy(pts[i][0]+nx*leftWidth,pts[i][1]+ny*leftWidth));
    right.push(projection.xy(pts[i][0]-nx*rightWidth,pts[i][1]-ny*rightWidth));
  }
  context.beginPath();
  for(const p of left)context.lineTo(p.x,p.y);
  for(let i=right.length-1;i>=0;i--)context.lineTo(right[i].x,right[i].y);
  context.closePath();
}
function renderTrack() {
  const {w,h}=canvasSize(ctx.canvas);
  ctx.clearRect(0,0,w,h);
  const projection=trackProjection(w,h),targetAlpha=previousPositions&&running?accumulator/DT:1;
  let targetDistance=sim.target.s;
  if(previousPositions?.target&&running) {
    let delta=sim.target.s-previousPositions.target.s;
    if(delta < -sim.track.length/2)delta+=sim.track.length;
    targetDistance=previousPositions.target.s+delta*targetAlpha;
  }
  const target=pointAt(sim.track,targetDistance);
  const targetPoint=projection.xy(target.x,target.y);
  if(!initialCameraSet){camera.focus({x:targetPoint.x/w,y:targetPoint.y/h},14);initialCameraSet=true;}
  camera.update({x:targetPoint.x/w,y:targetPoint.y/h});
  ctx.save();
  ctx.translate(w/2-camera.x*w*camera.zoom,h/2-camera.y*h*camera.zoom);
  ctx.scale(camera.zoom,camera.zoom);
  ctx.lineJoin='round'; ctx.lineCap='round';
  if(sim.track.id==='monza') {
    pathRoad(ctx,projection);ctx.fillStyle='#C8C9C7';ctx.fill();
    ctx.strokeStyle='rgba(250,248,243,.86)';ctx.lineWidth=.3*projection.metresToPixels;
    ctx.setLineDash([4*projection.metresToPixels,5*projection.metresToPixels]);
    for(const offset of [-1.75,1.75]){pathLane(ctx,projection,offset);ctx.stroke();}
    ctx.setLineDash([]);
  } else {
    pathTrack(ctx,projection);ctx.strokeStyle='#D1D5DA';ctx.lineWidth=55;ctx.stroke();
    ctx.strokeStyle='#FFF';ctx.lineWidth=51;ctx.stroke();ctx.strokeStyle='#E0E3E7';ctx.lineWidth=45;ctx.stroke();
    ctx.strokeStyle='#FFF';ctx.lineWidth=1.2;ctx.setLineDash([3,10]);ctx.stroke();ctx.setLineDash([]);
  }
  const start=position(0,w,h,projection);
  ctx.save();ctx.translate(start.x,start.y);ctx.rotate(start.angle);
  for(let i=0;i<6;i++) {
    const unit=sim.track.id==='monza'?projection.metresToPixels:1;
    ctx.fillStyle=i%2?'#0B0C0E':'#EAE6DF';ctx.fillRect(-unit,-6*unit+i*2*unit,2*unit,2*unit);
    ctx.fillStyle=i%2?'#EAE6DF':'#0B0C0E';ctx.fillRect(unit,-6*unit+i*2*unit,2*unit,2*unit);
  }
  ctx.restore();
  ctx.font='11px monospace';ctx.fillStyle='#8D8F93';
  if(sim.track.id!=='monza')ctx.fillText('START / FINISH',start.x-28,start.y-22);
  // Only real simulated cars are drawn here. Forecasts belong in the chart.
  for(const car of [...sim.cars,sim.target]) {
    const old=previousPositions?.[car.id];
    let distance=car.s,lane=car.lane??0;
    if(old) {
      let delta=car.s-old.s;
      if(delta < -sim.track.length/2)delta+=sim.track.length;
      const alpha=running?accumulator/DT:1;
      distance=old.s+delta*alpha;
      lane=old.lane+(lane-old.lane)*alpha;
    }
    const p=position(distance,w,h,projection),unit=sim.track.id==='monza'?projection.metresToPixels:3.3;
    const offset=(lane-.5)*(sim.track.id==='monza'?3.5*unit:32);
    const x=p.x-Math.sin(p.angle)*offset,y=p.y+Math.cos(p.angle)*offset;
    ctx.save();ctx.translate(x,y);ctx.rotate(p.angle);
    ctx.fillStyle='#252A31';
    if(sim.track.id==='monza') {
      ctx.scale(unit,unit);
      for(const px of [-1.65,1.65]){ctx.fillRect(px-.35,-1.1,.7,.35);ctx.fillRect(px-.35,.75,.7,.35);}
      ctx.fillStyle=car.color;ctx.fillRect(-2.75,-.95,5.5,1.9);
      ctx.fillRect(-2.8,-1,.15,2);ctx.fillRect(2.65,-1,.15,2);
      ctx.fillStyle='#252A31';ctx.fillRect(-.6,-.5,1.2,1);
    } else {
      for(const px of [-5,5]){ctx.fillRect(px-2,-7,5,3);ctx.fillRect(px-2,4,5,3);}
      ctx.fillStyle=car.color;ctx.fillRect(-9,-3,18,6);
      ctx.fillRect(-10,-6,2,12);ctx.fillRect(8,-6,2,12);
      ctx.fillStyle='#252A31';ctx.fillRect(-2,-2,4,4);
    }
    ctx.restore();
    ctx.font=`bold ${12/camera.zoom}px Arial, sans-serif`;ctx.fillStyle=car.id==='target'?'#C10500':'#444C57';
    const labelOffset=sim.track.id==='monza'?4*unit:13;
    ctx.fillText(car.id==='target'?'YOU':String(car.slot+1).padStart(2,'0'),x+labelOffset,y-(sim.track.id==='monza'?2:15)*unit);
  }
  ctx.restore();
  $('zoomLevel').textContent=`${camera.zoom.toFixed(1)}×`;
  $('zoomIn').disabled=camera.zoom>=20;
  $('zoomOut').disabled=camera.zoom<=1;
  $('followCamera').setAttribute('aria-pressed',String(camera.follow));
  $('zoomIn').setAttribute('aria-pressed',String(camera.zoom>1));
  $('followCamera').textContent=camera.follow?'Following':'Follow';
  document.querySelector('.track-stage').classList.toggle('camera-zoomed',camera.zoom>1);
}
function renderChart() {
  if(!$('predictionDetails').open)return;
  const {w,h}=canvasSize(chart.canvas),left=34,right=w-10,top=8,bottom=h-21;
  chart.clearRect(0,0,w,h);
  const rows=sim.history.filter(row=>row.time>=sim.time-10);
  const forecast=sim.forecast;
  const values=[...rows.map(row=>row.speed),...(forecast?Object.values(colors).flatMap((_,i)=>forecast[Object.keys(colors)[i]]):[])];
  const low=Math.floor(Math.max(0,Math.min(...values)-25)/50)*50;
  const high=Math.max(low+100,Math.ceil((Math.max(...values)+20)/50)*50);
  const x=t=>left+(t+10)/12*(right-left),y=s=>bottom-(s-low)/(high-low)*(bottom-top);
  const cutoff=x(0);
  chart.fillStyle='#F0F1F3';chart.fillRect(cutoff,top,right-cutoff,bottom-top);
  chart.font='11px monospace';chart.lineWidth=.7;
  for(let speed=low;speed<=high;speed+=50) {
    chart.strokeStyle='#DDE0E4';chart.beginPath();chart.moveTo(left,y(speed));chart.lineTo(right,y(speed));chart.stroke();
    chart.fillStyle='#8D8F93';chart.fillText(String(speed),0,y(speed)+3);
  }
  for(const time of [-10,-8,-6,-4,-2,0,2]) {
    chart.fillStyle='#8D8F93';chart.fillText(time>0?`+${time}`:String(time),x(time)-6,h-3);
  }
  chart.strokeStyle='#15181C';chart.setLineDash([3,4]);chart.beginPath();chart.moveTo(cutoff,top);chart.lineTo(cutoff,bottom);chart.stroke();chart.setLineDash([]);
  chart.save();chart.beginPath();chart.rect(left,0,right-left,bottom+1);chart.clip();
  chart.beginPath();rows.forEach((row,i)=>i?chart.lineTo(x(row.time-sim.time),y(row.speed)):chart.moveTo(x(row.time-sim.time),y(row.speed)));
  chart.strokeStyle='#15181C';chart.lineWidth=2;chart.stroke();
  if(forecast && sim.time-forecast.time<=1) {
    const origin=sim.history.find(row=>Math.abs(row.time-forecast.time)<.001);
    for(const key of ['persistence','driver','traffic']) {
      chart.beginPath();if(origin)chart.moveTo(x(origin.time-sim.time),y(origin.speed));
      forecast[key].forEach((speed,i)=>chart.lineTo(x(forecast.time-sim.time+(i+1)*DT),y(speed)));
      chart.strokeStyle=colors[key];chart.lineWidth=1.8;chart.setLineDash(key==='persistence'?[3,4]:[]);chart.stroke();chart.setLineDash([]);
    }
  }
  chart.restore();
}
function renderNumbers() {
  const lead=sim.ahead(sim.target);
  $('speedValue').innerHTML=`${Math.round(sim.target.speed)} <small>km/h</small>`;
  $('gapValue').innerHTML=lead?`${Math.round(lead.gap)} <small>m · car ${lead.car.slot+1}</small>`:'<small>Clear track</small>'; 
  $('drivingState').textContent=sim.target.lane>.1?'Passing':lead?'Following':'Clear track';
  const elapsed=Math.max(0,sim.time-sim.startTime),minutes=Math.floor(elapsed/60),seconds=elapsed%60;
  $('simulationTime').textContent=`${String(minutes).padStart(2,'0')}:${seconds.toFixed(1).padStart(4,'0')}`;
  $('runningState').textContent=running?'Running':'Paused';
  $('play').textContent=running?'Pause':'Play';$('play').setAttribute('aria-label',running?'Pause simulation':'Play simulation');
  for(const key of Object.keys(colors)) {
    const error=sim.averageError(key);$(`${key}Error`).textContent=error===null?'—':error.toFixed(1);
  }
  $('sampleCount').textContent=sim.errors.length?`${sim.errors.length} completed forecasts · rolling MAE`:'Waiting for future observations';
  $('brake').disabled=!lead;
  if(!sim.window()) $('forecastState').textContent=sim.history.length<40?
    `Collecting history · ${sim.history.length} / 40 samples`:'Predictions resume after 10 s with consistent traffic history.';
  else if(sim.follow) $('forecastState').textContent=sim.limits?'Following predicted speed · driving limits active':'Following predicted speed · experimental';
  else if(source==='illustrative') $('forecastState').textContent='Illustrative formulas · not LSTM predictions';
  else $('forecastState').textContent='Saved models connected · synthetic driving';
}
function renderCars() {
  $('carControls').replaceChildren();
  for(const car of sim.cars) {
    const card=document.createElement('div');card.className='car-card';card.style.setProperty('--car-color',car.color);
    card.innerHTML=`<div class="car-card-header"><i></i>Car ${String(car.slot+1).padStart(2,'0')}</div>
      <div class="car-field"><label for="speed-${car.slot}">Speed<output>${car.desired} km/h</output></label><input id="speed-${car.slot}" type="range" min="80" max="330" step="5" value="${car.desired}" aria-label="Car ${car.slot+1} speed"></div>
      <div class="car-field"><label for="caution-${car.slot}">Corner caution<output>${Math.round(car.caution*100)}%</output></label><input id="caution-${car.slot}" type="range" min="0" max="100" value="${Math.round(car.caution*100)}" aria-label="Car ${car.slot+1} corner caution"></div>`;
    const inputs=card.querySelectorAll('input'),outputs=card.querySelectorAll('output');
    inputs[0].addEventListener('input',event=>{const current=sim.cars.find(c=>c.id===car.id);current.desired=+event.target.value;outputs[0].textContent=`${current.desired} km/h`;});
    inputs[1].addEventListener('input',event=>{const current=sim.cars.find(c=>c.id===car.id);current.caution=+event.target.value/100;outputs[1].textContent=`${event.target.value}%`;});
    // Changes begin a new comparison; no scores are mixed across settings.
    for(const input of inputs)input.addEventListener('change',()=>invalidate());
    $('carControls').append(card);
  }
}
function invalidate(clearHistory=false) {
  generation++;sim.clearForecasts();lastRequest=-1;
  if(clearHistory) sim.history=sim.history.slice(-1);
  predict();
}
function reset() {
  generation++;source=$('source').value;
  sim.reset($('track').value,$('scenario').value,sim.setup);sim.follow=$('follow').checked;
  lastRequest=-1;accumulator=0;previousPositions=null;
  camera.reset();initialCameraSet=false;
  const monza=sim.track.id==='monza';
  $('circuitName').textContent=monza?'Monza':'Test loop';
  $('circuitMeta').textContent=monza?'5.793 km · measured path':'3.000 km · synthetic';
  $('simulationTime').textContent='00:00.0';
  $('source').options[1].disabled=!connected||!monza;
  if(!monza && source==='trained') {$('source').value='illustrative';source='illustrative';}
  updateSource();renderCars();predict();
}
function updateSource() {
  $('sourceBadge').textContent=source==='trained'?'Trained LSTM · simulated driving':'Illustrative formulas';
  $('sourceNote').textContent=source==='trained'?'Connected to saved Monza LSTMs. Inputs are simulated, so this is not a real-race accuracy test.':
    connected?'Choose trained LSTMs in Advanced settings to compare the saved Monza models.':'Illustrative formulas are active. Saved weights are needed for LSTM forecasts.';
  $('experimentNote').textContent=source==='trained'?'Saved Monza LSTMs · synthetic driving. The simulator controls passing for every car. This is not a held-out race evaluation.':
    'Illustrative formulas · synthetic driving. A 10 s warm-up provides input history.';
}
async function predict() {
  const window=sim.window();
  if(!window) {sim.forecast=null;return;}
  if(lastRequest===sim.time)return;
  if(source==='illustrative') {
    lastRequest=sim.time;sim.setForecast(illustrativeForecast(window),'illustrative');return;
  }
  if(requestPending)return;
  requestPending=true;lastRequest=sim.time;
  const token=generation,origin={...sim.history.at(-1)};
  try {
    const response=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({window,track:sim.track.id})});
    const values=await response.json();if(!response.ok)throw new Error(values.error||'Prediction unavailable');
    if(token!==generation)return;
    for(const key of ['driver','traffic'])if(!Array.isArray(values[key])||values[key].length!==8||!values[key].every(Number.isFinite))throw new Error('Invalid model response');
    sim.setForecast({...values,persistence:Array(8).fill(origin.speed)},'trained',origin);
    $('forecastState').textContent='Saved models connected · two-second speed forecasts';
  } catch(error) {
    if(token===generation) {sim.forecast=null;$('forecastState').textContent=error.message;running=false;}
  } finally {requestPending=false;if(token!==generation)predict();}
}
function advance() {
  previousPositions=Object.fromEntries([...sim.cars,sim.target].map(car=>[car.id,{s:car.s,lane:car.lane??0}]));
  sim.step();predict();
}
$('play').addEventListener('click',()=>{running=!running;});
$('reset').addEventListener('click',reset);
$('step').addEventListener('click',()=>{running=false;advance();});
$('track').addEventListener('change',reset);$('scenario').addEventListener('change',reset);
$('source').addEventListener('change',()=>{source=$('source').value;invalidate();updateSource();});
$('follow').addEventListener('change',()=>{sim.follow=$('follow').checked;sim.errors=[];sim.pending=[];});
$('brake').addEventListener('click',()=>{sim.brakeLeader();});
document.addEventListener('visibilitychange',()=>{lastFrame=performance.now();accumulator=0;});

// Camera changes affect drawing only; they never change telemetry or forecasts.
function followCamera() {
  if(camera.follow)camera.follow=false;
  else {const {w,h}=canvasSize(ctx.canvas),projection=trackProjection(w,h),p=pointAt(sim.track,sim.target.s),mapped=projection.xy(p.x,p.y);camera.focus({x:mapped.x/w,y:mapped.y/h},14);}
}
$('zoomIn').addEventListener('click',()=>camera.zoomAt(1.35));
$('zoomOut').addEventListener('click',()=>camera.zoomAt(1/1.35));
$('fitCamera').addEventListener('click',()=>camera.reset());
$('followCamera').addEventListener('click',followCamera);
let drag=null;
const trackCanvas=$('trackCanvas');
trackCanvas.addEventListener('wheel',event=>{
  event.preventDefault();
  const rect=trackCanvas.getBoundingClientRect();
  camera.zoomAt(Math.exp(-Math.max(-300,Math.min(300,event.deltaY))*.002),
    {x:(event.clientX-rect.left)/rect.width,y:(event.clientY-rect.top)/rect.height});
},{passive:false});
trackCanvas.addEventListener('pointerdown',event=>{
  if(event.button!==0)return;
  drag={id:event.pointerId,x:event.clientX,y:event.clientY};
  trackCanvas.setPointerCapture(event.pointerId);trackCanvas.focus({preventScroll:true});
});
trackCanvas.addEventListener('pointermove',event=>{
  if(!drag||drag.id!==event.pointerId)return;
  const rect=trackCanvas.getBoundingClientRect();
  camera.pan((event.clientX-drag.x)/rect.width,(event.clientY-drag.y)/rect.height);
  drag={id:event.pointerId,x:event.clientX,y:event.clientY};
});
for(const eventName of ['pointerup','pointercancel','lostpointercapture'])trackCanvas.addEventListener(eventName,()=>{drag=null;});
trackCanvas.addEventListener('keydown',event=>{
  const actions={'+':()=>camera.zoomAt(1.35),'=':()=>camera.zoomAt(1.35),'-':()=>camera.zoomAt(1/1.35),
    '0':()=>camera.reset(),f:followCamera,F:followCamera,
    ArrowLeft:()=>camera.pan(.08,0),ArrowRight:()=>camera.pan(-.08,0),
    ArrowUp:()=>camera.pan(0,.08),ArrowDown:()=>camera.pan(0,-.08)};
  if(actions[event.key]){event.preventDefault();actions[event.key]();}
});
const trackPanel=$('trackPanel');
function fullscreenState() {
  const expanded=document.fullscreenElement===trackPanel||document.body.classList.contains('track-expanded');
  $('fullscreen').textContent=expanded?'Exit fullscreen':'Fullscreen';
  $('fullscreen').setAttribute('aria-pressed',String(expanded));
}
$('fullscreen').addEventListener('click',async()=>{
  if(document.fullscreenElement===trackPanel)await document.exitFullscreen();
  else if(document.body.classList.contains('track-expanded'))document.body.classList.remove('track-expanded');
  else {
    try {await trackPanel.requestFullscreen();}
    catch {document.body.classList.add('track-expanded');}
  }
  fullscreenState();
});
document.addEventListener('fullscreenchange',fullscreenState);
document.addEventListener('keydown',event=>{
  if(event.key==='Escape'&&document.body.classList.contains('track-expanded')
      &&!$('metricInfo').matches(':popover-open')){
    document.body.classList.remove('track-expanded');fullscreenState();$('fullscreen').focus();
  }
});

async function connect() {
  try {
    const response=await fetch('/api/status');if(!response.ok)return;
    const status=await response.json();connected=status.trained===true;
    if(connected) {
      $('source').options[1].textContent=`Trained Monza LSTMs · ${status.run}`;
      $('source').options[1].disabled=sim.track.id!=='monza';
      if(sim.track.id==='monza'){$('source').value='trained';source='trained';invalidate();}
    }
  } catch { /* Static preview stays explicitly illustrative. */ }
  updateSource();
}
function frame(now) {
  const elapsed=Math.min((now-lastFrame)/1000,.2);lastFrame=now;
  if(booted&&running&&!document.hidden) {
    accumulator+=elapsed*Number($('playback').value);
    while(accumulator>=DT) {advance();accumulator-=DT;}
  } else accumulator=0;
  if(booted) {renderTrack();renderChart();renderNumbers();}
  requestAnimationFrame(frame);
}
mountFormation({
  onLeave:()=>{if(booted)resumeAfterFormation=running;booted=false;running=false;accumulator=0;},
  onEnter:()=>{booted=true;running=resumeAfterFormation;lastFrame=performance.now();accumulator=0;},
});
renderCars();predict();connect();requestAnimationFrame(frame);
