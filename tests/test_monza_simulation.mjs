import test from 'node:test';
import assert from 'node:assert/strict';
import {Simulation,TRACKS,pointAt,illustrativeForecast,forecastDistance,projectedGap,TRAFFIC_RANGE_M} from '../app/monza_sim/engine.mjs';
import {Camera} from '../app/monza_sim/camera.mjs';
import {entranceState} from '../app/monza_sim/intro.mjs';

test('intro entry approaches from the back corner and ends on screen',()=>{
  const start=entranceState(0),end=entranceState(1);
  assert.ok(start.x<0 && start.y<0 && start.scale<end.scale);
  assert.ok(end.x>0 && end.x<100 && end.y>0 && end.y<100);
  assert.deepEqual(entranceState(-2),start);assert.deepEqual(entranceState(3),end);
});
test('tire, ERS and fuel settings affect only the simulated target physics',()=>{
  function prepared(setup) {
    const sim=new Simulation('monza','clear');sim.configure(setup);
    sim.target={...sim.target,s:0,speed:80};return sim;
  }
  const deployed=prepared({ers:true}),stored=prepared({ers:false});
  deployed.step();stored.step();
  assert.ok(deployed.target.speed>stored.target.speed);
  const light=prepared({fuel:5}),heavy=prepared({fuel:100});
  light.step();heavy.step();assert.ok(light.target.speed>heavy.target.speed);
  const soft=prepared({compound:'soft'}),hard=prepared({compound:'hard'});
  soft.target.s=hard.target.s=soft.track.length*.21;
  assert.ok(soft.cornerSpeed(soft.target)>hard.cornerSpeed(hard.target));
  assert.equal(soft.history.at(-1).features.length,14);
});
test('invalid vehicle setup is rejected rather than introducing non-finite telemetry',()=>{
  const sim=new Simulation();
  for(const bad of [{compound:'wet'},{fuel:NaN},{fuel:101},{ers:'on'}])
    assert.throws(()=>sim.configure(bad),RangeError);
  assert.equal(sim.setup.compound,'medium');
});

test('camera zoom keeps the point under the cursor in the same screen location',()=>{
  const camera=new Camera(),point={x:.3,y:.4};
  const before=camera.screen(point);
  camera.zoomAt(2,before);
  const after=camera.screen(point);
  assert.ok(Math.abs(before.x-after.x)<1e-10);
  assert.ok(Math.abs(before.y-after.y)<1e-10);
});
test('follow camera centres the moving target; manual panning releases it',()=>{
  const camera=new Camera();
  camera.focus({x:.2,y:.8});
  camera.update({x:.25,y:.75});
  assert.deepEqual(camera.screen({x:.25,y:.75}),{x:.5,y:.5});
  assert.equal(camera.follow,true);
  camera.pan(.1,0);
  assert.equal(camera.follow,false);
  const x=camera.x;
  camera.update({x:.8,y:.2});
  assert.equal(camera.x,x);
});
test('fit camera recovers the complete track from bounded zoom and pan',()=>{
  const camera=new Camera();
  camera.zoomAt(100);assert.equal(camera.zoom,6);
  camera.pan(100,-100);
  assert.ok(camera.x>=0&&camera.x<=1&&camera.y>=0&&camera.y<=1);
  camera.reset();
  assert.deepEqual(camera.screen({x:0,y:1}),{x:0,y:1});
  assert.equal(camera.zoom,1);assert.equal(camera.follow,false);
  camera.zoomAt(.1);assert.equal(camera.zoom,1);
});

test('every scene and reset keeps exactly three unique opponents',()=>{
  const sim=new Simulation();
  for(const scene of ['traffic','clear','braking','pack']) {
    sim.reset('monza',scene);
    assert.equal(sim.cars.length,3);
    assert.equal(new Set(sim.cars.map(car=>car.id)).size,3);
    for(let i=0;i<500;i++)sim.step();
    assert.equal(sim.cars.length,3);
  }
});
test('a full causal model window has 40 steps and 14 finite channels',()=>{
  const sim=new Simulation();
  assert.equal(sim.window().length,40);
  assert.ok(sim.window().every(row=>row.length===14&&row.every(Number.isFinite)));
  const snapshot=JSON.stringify(sim.window());
  sim.cars[0].desired=80;
  assert.equal(JSON.stringify(sim.window()),snapshot);
});
test('nearby traffic includes lap wrap but excludes distant and behind cars',()=>{
  const sim=new Simulation('monza','clear');sim.target.s=5780;
  sim.cars.forEach((car,i)=>car.s=sim.target.s-100-i*100);
  assert.equal(sim.ahead(sim.target),null);
  sim.cars[0].s=sim.target.s+30;sim.cars[1].s=sim.target.s+100;
  sim.cars.reverse();assert.equal(sim.ahead(sim.target).gap,30);
  assert.deepEqual(pointAt(TRACKS.monza,25),pointAt(TRACKS.monza,5818));
  sim.cars.forEach(car=>car.s=sim.target.s-100);
  sim.cars[0].s=sim.target.s+TRAFFIC_RANGE_M;
  assert.equal(sim.ahead(sim.target).gap,300);
  sim.cars[0].s+=.01;assert.equal(sim.ahead(sim.target),null);
});
test('clear track uses zero traffic with validity 0, never a valid zero gap',()=>{
  const sim=new Simulation('monza','clear');
  assert.ok(sim.window());
  assert.ok(sim.window().every(row=>row.slice(6).every(value=>value===0)));
  assert.equal(sim.ahead(sim.target),null);assert.equal(sim.brakeLeader(),false);
});
test('changing the nearest car pauses inference until consistent history returns',()=>{
  const sim=new Simulation();
  const lead=sim.ahead(sim.target).car;
  const replacement=sim.cars.find(car=>car.id!==lead.id);
  replacement.s=sim.target.s+20;sim.step();
  assert.equal(sim.window(),null);
  sim.cars.forEach((car,i)=>{car.s=sim.target.s+1000+i*100;});
  for(let i=0;i<40;i++)sim.step();
  assert.ok(sim.window());
});
test('target changes lanes, passes a slower car, then returns with clearance',()=>{
  const sim=new Simulation('oval','clear');
  sim.target={...sim.target,s:100,speed:180,desired:270,lane:0};
  sim.cars.forEach((car,i)=>{car.s=sim.target.s+60+i*850;car.speed=100;car.desired=100;});
  const lead=sim.cars[0];let sawPassingLane=false,sawPass=false,sawMerge=false;
  for(let i=0;i<400;i++) {
    sim.step();
    sawPassingLane ||= sim.target.lane>.6;
    sawPass ||= sim.target.s>sim.cars[0].s;
    if(sawPass && sim.target.lane===0){sawMerge=true;break;}
    for(const car of sim.cars) {
      const separation=Math.abs(sim.target.s-car.s);
      if(separation<9)assert.ok(Math.abs(sim.target.lane-car.lane)>.6);
    }
  }
  assert.ok(sawPassingLane);assert.ok(sawPass);assert.ok(sawMerge);
  assert.ok(sim.passes>0);
});
test('model input windows never cross a lap boundary',()=>{
  const sim=new Simulation();
  sim.history[0].s-=sim.track.length;
  assert.equal(sim.window(),null);
});
test('illustrative forecasts use only the supplied history and emit eight speeds',()=>{
  const sim=new Simulation();
  const prediction=illustrativeForecast(sim.window());
  for(const name of ['driver','traffic','persistence']) {
    assert.equal(prediction[name].length,8);
    assert.ok(prediction[name].every(value=>Number.isFinite(value)&&value>=0));
  }
  assert.ok(prediction.persistence.every(value=>value===sim.target.speed));
  assert.deepEqual(illustrativeForecast(sim.window()),prediction);
  assert.equal(forecastDistance({s:100,driver:Array(8).fill(180)},'driver'),200);
});
test('braking and long rollouts remain finite with three traffic cars',()=>{
  const sim=new Simulation('monza','pack');const leader=sim.ahead(sim.target).car;sim.brakeLeader();
  const initial=leader.speed;
  for(let i=0;i<8;i++)sim.step();
  assert.ok(sim.cars.find(car=>car.id===leader.id).speed<initial);
  for(let i=0;i<1200;i++) {
    const window=sim.window();
    if(window)sim.setForecast(illustrativeForecast(window),'illustrative');
    sim.step();
    assert.ok([sim.target,...sim.cars].every(car=>Number.isFinite(car.s)&&car.speed>=0&&car.speed<=350));
  }
  assert.equal(sim.history.length,160);
  assert.ok(sim.errors.length>0&&sim.errors.length<=80);
});
test('forecast following is explicit, bounded, and reset clears old scores',()=>{
  const sim=new Simulation();sim.follow=true;
  sim.setForecast({driver:Array(8).fill(30),traffic:Array(8).fill(30),persistence:Array(8).fill(sim.target.speed)},'illustrative');
  const before=sim.target.speed;sim.step();
  assert.ok(sim.target.speed<before);
  sim.reset('oval','clear');
  assert.equal(sim.track.id,'oval');assert.equal(sim.follow,false);assert.equal(sim.errors.length,0);
  assert.equal(sim.forecast,null);
});

test('a faster target need not catch the moving lead car within two seconds',()=>{
  const forecast={s:100,traffic:Array(8).fill(300),lead:{s:200,speed:250}};
  assert.ok(Math.abs(projectedGap(forecast)-(100-50/3.6*2))<1e-8);
  forecast.lead.s=110;
  assert.ok(projectedGap(forecast)<0);
  assert.equal(projectedGap({...forecast,lead:null}),null);
});
