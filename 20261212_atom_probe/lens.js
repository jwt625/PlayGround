import * as T from 'three'
export function lens(r){
 const rt=new T.WebGLRenderTarget(1920,1080,{samples:4,type:T.HalfFloatType,depthTexture:new T.DepthTexture(1920,1080)})
 const quad=new T.Mesh(new T.PlaneGeometry(2,2),new T.ShaderMaterial({
 uniforms:{rgb:{value:rt.texture},depth:{value:rt.depthTexture},clip:{value:new T.Vector2()},focus:{value:1}},
 vertexShader:'varying vec2 p; void main(){p=uv;gl_Position=vec4(position.xy,0.,1.);}',
 fragmentShader:`
 varying vec2 p;
 uniform sampler2D rgb,depth;
 uniform vec2 clip;
 uniform float focus;
 float z(vec2 pt){return clip.x*clip.y/mix(clip.y,clip.x,texture2D(depth,pt).r);}
 void main(){
 vec2 px=1./vec2(1280.,720.);
 float d=z(p), angle=6.28*fract(52.982*fract(dot(gl_FragCoord.xy,vec2(.06711,.00584))));
 float coc=clamp((abs(d/focus-1.)-.115)*19.,0.,9.);
 vec4 col=texture2D(rgb,p);
 float ao=0.;
 for(int i=0;i<24;i++){
 float f=(float(i)+.5)/24.;
 vec2 l=vec2(cos(angle),sin(angle))*px;
 float radius=2.+f*f*40.;
 float diff=(d-z(p+l*radius))/d*1040./radius;
 ao+=smoothstep(.12,1.3,diff)*(1.-smoothstep(2.,12.,diff));
 col+=texture2D(rgb,p+l*sqrt(f)*coc);
 angle+=2.39996;
 }
 col/=25.;
 col.rgb*=exp(-ao*.102)*(1.-.92*dot(p-.5,p-.5));
 gl_FragColor=col;
 #include <tonemapping_fragment>
 #include <colorspace_fragment>
 gl_FragColor.rgb+=(fract(angle*7.56)-.5)*.025*col.a;
 }`}))
 const cam=new T.Camera()
 return (s,c)=>{
 r.setRenderTarget(rt);r.render(s,c);r.setRenderTarget(null)
 const u=quad.material.uniforms
 u.clip.value.set(c.near,c.far);u.focus.value=c.userData.focus
 r.render(quad,cam)
 }}
