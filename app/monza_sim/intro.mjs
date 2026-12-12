// The car waits for an explicit Start click. Motion is decorative, never a gate.
export function entranceState(progress) {
  const t=Math.max(0,Math.min(1,progress));
  return {x:-25+79*t,y:-20+75*t,scale:.25+.75*t};
}
export function mountFormation({onEnter,onLeave}) {
  const $=id=>document.getElementById(id),intro=$('formationIntro'),shell=$('consoleShell'),car=$('introCar');
  const reduced=matchMedia('(prefers-reduced-motion: reduce)').matches;
  let active=false,animation=null;
  function finish() {
    if(!active)return;
    active=false;animation?.cancel();intro.hidden=true;shell.hidden=false;shell.inert=false;
    document.body.classList.remove('formation-active');onEnter();$('projectTitle').focus({preventScroll:true});
  }
  function show() {
    onLeave();active=true;animation?.cancel();intro.hidden=false;shell.hidden=true;shell.inert=true;
    document.body.classList.add('formation-active');$('armStart').disabled=false;
    if(!reduced) {
      const a=entranceState(0),b=entranceState(1);
      animation=car.animate([
        {left:`${a.x}%`,top:`${a.y}%`,transform:`translate(-50%,-50%) rotate(32deg) scale(${a.scale})`},
        {left:`${b.x}%`,top:`${b.y}%`,transform:`translate(-50%,-50%) rotate(32deg) scale(${b.scale})`},
      ],{duration:1000,easing:'cubic-bezier(.15,.75,.3,1)',fill:'forwards'});
    }
    scrollTo({top:0,behavior:'instant'});$('armStart').focus({preventScroll:true});
  }
  $('armStart').addEventListener('click',async()=>{
    if($('armStart').disabled)return;
    $('armStart').disabled=true;
    if(reduced){finish();return;}
    // Commit the entry's current visual frame before the exit, even on a fast click.
    const style=getComputedStyle(car),from={left:style.left,top:style.top,transform:style.transform};
    animation?.cancel();
    animation=car.animate([from,{left:'125%',top:'125%',transform:'translate(-50%,-50%) rotate(32deg) scale(2.2)'}],
      {duration:650,easing:'cubic-bezier(.6,0,1,.5)',fill:'forwards'});
    try{await animation.finished;}catch{}
    finish();
  });
  $('replayFormation').addEventListener('click',show);
  document.addEventListener('keydown',event=>{if(active&&event.key==='Escape')finish();});
  if(location.hash==='#console'){active=true;finish();}else show();
}
