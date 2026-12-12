// Deterministic fixed-step simulation. All distances are metres, speeds km/h.
import {MONZA_GEOMETRY} from './monza_geometry.mjs';
export const DT = 0.25;
export const COLORS = ['#68717E', '#89919B', '#444C57'];
export const TRAFFIC_RANGE_M = 300;
const signedGap = (a,b,length) => ((b-a+length*1.5)%length)-length/2;
export const TRACKS = {
  monza: {
    name: 'Monza', length: 5793, subtitle: 'Autodromo Nazionale · Italy',
    points: MONZA_GEOMETRY.map(([x,y])=>[x,y]),
    widths: MONZA_GEOMETRY.map(([, ,right,left])=>[right,left]),
    corners: [],
  },
  oval: {
    name: 'Test loop', length: 3000, subtitle: 'Synthetic circuit · illustration only',
    points: Array.from({length:65}, (_,i) => [.5 + .37*Math.cos(i/64*Math.PI*2), .5+.34*Math.sin(i/64*Math.PI*2)]),
    corners: [[.0,180],[.5,180]],
  },
};
export const wrap = (value, length) => ((value % length) + length) % length;
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

export function geometry(track) {
  const lengths = [0];
  for (let i=1;i<track.points.length;i++) lengths.push(lengths.at(-1)+Math.hypot(
    track.points[i][0]-track.points[i-1][0], track.points[i][1]-track.points[i-1][1]));
  return {lengths, total:lengths.at(-1)};
}
export function pointAt(track, s) {
  const {lengths,total} = track.geometry ?? geometry(track);
  const d = wrap(s,track.length)/track.length*total;
  let i=1;
  while (i<lengths.length-1 && lengths[i]<d) i++;
  const a=track.points[i-1], b=track.points[i];
  const k=(d-lengths[i-1])/(lengths[i]-lengths[i-1]);
  return {x:a[0]+(b[0]-a[0])*k,y:a[1]+(b[1]-a[1])*k,angle:Math.atan2(b[1]-a[1],b[0]-a[0])};
}

export class Simulation {
  constructor(track='monza', scenario='traffic') { this.reset(track,scenario); }
  reset(track='monza', scenario='traffic', setup={compound:'medium',ers:false,fuel:30}) {
    this.track={...TRACKS[track],id:track,geometry:geometry(TRACKS[track])};
    this.scenario=scenario;
    this.time=0; this.history=[]; this.pending=[]; this.errors=[]; this.forecast=null;
    this.follow=false; this.brakingUntil=0; this.brakingId=null; this.limits=false;
    this.configure(setup);
    this.passingId=null; this.passes=0; this.opponentPasses=0; this.passTargets=new Map();
    this.target={id:'target',s:200,speed:240,desired:310,caution:.65,color:'#E10600',lane:0};
    const gaps=scenario==='clear'?[-160,-300,-450]:[110,235,360];
    this.cars=gaps.map((gap,slot)=>({id:`car-${slot+1}`,slot,s:this.target.s+gap,
      speed:[225,240,255][slot],desired:[225,240,255][slot],
      caution:[.65,.8,.5][slot],gap,color:COLORS[slot],lane:0}));
    // Explicit 10-second simulated warm-up, never fabricated recorded history.
    this.warmingUp=true;
    for(let i=0;i<40;i++) this.step();
    this.warmingUp=false;
    this.startTime=this.time;
  }
  configure(setup) {
    const next={compound:'medium',ers:false,fuel:30,...this.setup,...setup};
    if(!['soft','medium','hard'].includes(next.compound)||typeof next.ers!=='boolean'
      ||!Number.isFinite(next.fuel)||next.fuel<5||next.fuel>100)throw new RangeError('Invalid simulator setup');
    this.setup=next;
  }
  ahead(car, fleet=[this.target,...this.cars], {range=TRAFFIC_RANGE_M,sameLane=false}={}) {
    let best=null;
    for(const other of fleet) {
      if(other.id===car.id || (sameLane && Math.abs((other.lane??0)-(car.lane??0))>.6)) continue;
      const gap=wrap(other.s-car.s,this.track.length);
      if(gap>.01 && gap<=range && (!best||gap<best.gap)) best={car:other,gap};
    }
    return best;
  }
  updatePassing() {
    if(this.warmingUp)return;
    const fleet=[this.target,...this.cars],length=this.track.length;
    for(const car of fleet) {
      let laneGoal=0,passTarget=this.passTargets.get(car.id);
      if(passTarget) {
        const other=fleet.find(candidate=>candidate.id===passTarget);
        const hasCleared=other&&signedGap(car.s,other.s,length)<-35;
        if(!other || (hasCleared&&this.laneClear(car,0,fleet))) {
          this.passTargets.delete(car.id);
          if(car.id==='target')this.passes++;else this.opponentPasses++;
        } else laneGoal=1;
      } else if((car.lane??0)<.5) {
        const lead=this.ahead(car,fleet,{sameLane:true});
        if(lead&&lead.gap<100&&this.cornerSpeed(car)>lead.car.speed+8&&this.laneClear(car,1,fleet)) {
          this.passTargets.set(car.id,lead.car.id);laneGoal=1;
        }
      }
      car.lane=clamp((car.lane??0)+clamp(laneGoal-(car.lane??0),-DT,DT),0,1);
    }
    this.passingId=this.passTargets.get(this.target.id)??null;
  }
  laneClear(car,lane,fleet=[this.target,...this.cars]) {
    const length=this.track.length;
    return fleet.every(other=>{
      if(other.id===car.id)return true;
      const intendedLane=this.passTargets.has(other.id)?1:(other.lane??0);
      if(Math.abs(intendedLane-lane)>.5)return true;
      return Math.abs(signedGap(car.s,other.s,length))>=55;
    });
  }
  brakeLeader() {
    const lead=this.ahead(this.target);
    if(!lead) return false;
    this.brakingId=lead.car.id; this.brakingUntil=this.time+3;
    return true;
  }
  cornerSpeed(car) {
    let wanted=car.desired;
    for(const [fraction,speed] of this.track.corners) {
      const distance=wrap(fraction*this.track.length-car.s,this.track.length);
      const grip=car.id==='target'?({soft:1.05,medium:1,hard:.95})[this.setup.compound]:1;
      const corner=(speed+(1-car.caution)*55)*grip;
      // v²=u²+2as gives a simple advance braking envelope.
      const allowed=Math.sqrt((corner/3.6)**2+2*5*distance)*3.6;
      wanted=Math.min(wanted,allowed);
    }
    return wanted;
  }
  step() {
    this.updatePassing();
    const fleet=[this.target,...this.cars].map(car=>({...car}));
    const updates=fleet.map(car=>{
      const lead=this.ahead(car,fleet,{sameLane:true});
      let wanted=this.cornerSpeed(car);
      let limited=false;
      if(car.id===this.brakingId && this.time<this.brakingUntil) wanted=75;
      if(car.id==='target' && this.follow && this.forecast && this.time-this.forecast.time<1) {
        const proposal=this.forecast.traffic[0];
        limited=proposal>wanted;
        wanted=Math.min(wanted,proposal);
      }
      if(lead) {
        const safe=lead.car.speed+(lead.gap-18-car.speed/3.6*.85)*1.1;
        limited ||= wanted>safe;
        wanted=Math.max(0,Math.min(wanted,safe));
      }
      const accelerationLimit=car.id==='target'?4*(1-this.setup.fuel/500)+(this.setup.ers ? .6 : 0):4;
      const acceleration=clamp((wanted-car.speed)/3.6*1.4,-8,accelerationLimit);
      let speed=clamp(car.speed+acceleration*DT*3.6,0,350);
      let travel=speed/3.6*DT;
      if(lead && travel>lead.gap-9) {
        travel=Math.max(0,lead.gap-9); speed=travel/DT*3.6; limited=true;
      }
      const gear=clamp(Math.ceil(speed/43),1,8);
      return {...car,s:car.s+travel,speed,throttle:clamp(acceleration/4*100,0,100),
        brake:acceleration<-.4?1:0,gear,rpm:clamp(6500+speed/gear*105,6500,14000),limited};
    });
    this.target=updates[0]; this.cars=updates.slice(1); this.time+=DT;
    this.limits=this.target.limited;
    const car=this.target, lead=this.ahead(car);
    const own=[car.speed,car.throttle,car.brake,car.rpm,car.gear,wrap(car.s,this.track.length)/this.track.length];
    const traffic=lead?[lead.gap,lead.car.speed,lead.car.speed-car.speed,lead.car.throttle??0,
      lead.car.brake??0,lead.car.rpm??10000,lead.car.gear??6,1]:Array(8).fill(0);
    this.history.push({time:this.time,s:car.s,speed:car.speed,features:[...own,...traffic],aheadId:lead?.car.id??null});
    if(this.history.length>160) this.history.shift();
    this.pending=this.pending.filter(item=>{
      if(this.time-item.time<2-1e-6) return true;
      this.errors.push({driver:Math.abs(item.driver.at(-1)-car.speed),
        traffic:Math.abs(item.traffic.at(-1)-car.speed),persistence:Math.abs(item.persistence.at(-1)-car.speed)});
      if(this.errors.length>80) this.errors.shift();
      return false;
    });
  }
  window() {
    const samples=this.history.slice(-40);
    if(samples.length<40 || new Set(samples.map(row=>row.aheadId).filter(Boolean)).size>1
      || new Set(samples.map(row=>Math.floor(row.s/this.track.length))).size>1) return null;
    return samples.map(row=>row.features);
  }
  setForecast(values, source, origin=this.history.at(-1)) {
    if(!origin || this.time-origin.time>1) return false;
    const lead=origin.features?.[13]?{s:origin.s+origin.features[6],speed:origin.features[7],id:origin.aheadId}:null;
    this.forecast={...values,source,time:origin.time,s:origin.s,lead};
    this.pending.push(this.forecast);
    return true;
  }
  clearForecasts() { this.forecast=null; this.pending=[]; this.errors=[]; }
  averageError(key) {
    return this.errors.length?this.errors.reduce((sum,row)=>sum+row[key],0)/this.errors.length:null;
  }
}

export function illustrativeForecast(window) {
  if(!window || window.length!==40) return null;
  const last=window.at(-1), previous=window.at(-5);
  const acceleration=clamp(last[0]-previous[0],-24,14);
  const driver=Array.from({length:8},(_,i)=>clamp(last[0]+acceleration*(i+1)*DT,0,350));
  const traffic=driver.map((speed,i)=>{
    if(!last[13]) return speed;
    const futureGap=last[6]+last[8]/3.6*(i+1)*DT;
    const safeGap=18+speed/3.6*.85;
    const desired=clamp(last[7]+(futureGap-safeGap)*1.1,0,350);
    return Math.max(0,Math.min(speed,Math.max(last[0]-8*3.6*(i+1)*DT,desired)));
  });
  return {driver,traffic,persistence:Array(8).fill(last[0])};
}

export function forecastDistance(forecast,key) {
  return forecast.s+forecast[key].reduce((sum,speed)=>sum+Math.max(0,speed)/3.6*DT,0);
}

export function projectedLeadDistance(forecast) {
  return forecast?.lead?forecast.lead.s+forecast.lead.speed/3.6*2:null;
}

export function projectedGap(forecast,key='traffic') {
  const lead=projectedLeadDistance(forecast);
  return lead===null?null:lead-forecastDistance(forecast,key);
}
