// Audio positions measured in the mixed 48 kHz track, starting at 85.2 s.
// At 130 bpm the number of frames per beat is fractional. Round each cue
// independently, then interpolate, so rounding errors never accumulate.
export const bpm=130, fps=30, drop=85.2
export const beatFrame=beat=>Math.round(beat*60*fps/bpm)
const knots=Array.from({length:65},(_,i)=>beatFrame(i/2))
const clamp=x=>Math.max(0,Math.min(1,x))
export function smooth(x,lo,hi){
 const k=clamp((x-lo)/(hi-lo))
 return k*k*(3-2*k)
}
export function rhythm(seconds){
 const frame=Math.max(0,seconds*fps+1e-6)
 let j=0
 while(j<63 && frame>=knots[j+1])j++
 const b=Math.min(31.999,(j+clamp((frame-knots[j])/(knots[j+1]-knots[j])))/2)
 // The last bar drops the last two downbeat kicks. The percussion stays on
 // grid, with bass answers halfway through beats 31 and 32.
 const land=b<30?Math.floor(b):b<30.5?29:b<31.5?30.5:31.5
 const next=land===29?30.5:land+1
 const f=clamp((b-land)/(next-land))
 const side=(Math.floor(land)%2===0?1:-1)
 const lean=side*(1-2*smooth(f,.21,.985))
 const rebound=smooth(f,.17,.565)*(1-smooth(f,.565,1))
 const accent=land%4===0?1:land>=30?.86:land%2?.83:.70
 const kick=accent*(1-smooth(b-land,.055,.53))
 const snap=1-smooth(b%1,.035,.28)
 const hit=Math.min(1,.87*kick+.20*snap)
 const wide=smooth(b,15.12,16)
 return {b,land,lean,rebound,kick,hit,wide,side}
}
