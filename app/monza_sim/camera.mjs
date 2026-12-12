// Camera coordinates are normalized to the unzoomed circuit drawing.
const clamp=(value,low,high)=>Math.max(low,Math.min(high,value));

export class Camera {
  constructor() { this.reset(); }
  reset() { this.x=.5;this.y=.5;this.zoom=1;this.follow=false; }
  zoomAt(factor,anchor={x:.5,y:.5}) {
    if(!Number.isFinite(factor)||factor<=0)return;
    const next=clamp(this.zoom*factor,1,20);
    this.x=clamp(this.x+(anchor.x-.5)*(1/this.zoom-1/next),0,1);
    this.y=clamp(this.y+(anchor.y-.5)*(1/this.zoom-1/next),0,1);
    this.zoom=next;
    if(next===1&&!this.follow){this.x=.5;this.y=.5;}
  }
  pan(dx,dy) {
    this.follow=false;
    if(this.zoom===1)return;
    this.x=clamp(this.x-dx/this.zoom,0,1);
    this.y=clamp(this.y-dy/this.zoom,0,1);
  }
  focus(point, zoom=14) {
    this.x=point.x;this.y=point.y;this.follow=true;
    this.zoom=clamp(Math.max(this.zoom,zoom),1,20);
  }
  update(point) { if(this.follow){this.x=point.x;this.y=point.y;} }
  screen(point) {return {x:(point.x-this.x)*this.zoom+.5,y:(point.y-this.y)*this.zoom+.5};}
}
