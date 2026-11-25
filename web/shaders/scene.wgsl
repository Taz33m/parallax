struct Camera {
  vp: mat4x4f, lightVP: mat4x4f, sun: vec4f, shift: vec4f, frame: vec4f,
}
@group(0) @binding(0) var<uniform> cam: Camera;
@group(0) @binding(1) var shadows: texture_depth_2d;
@group(0) @binding(2) var shadowSampler: sampler_comparison;
struct Vertex { @location(0) p:vec3f,@location(1) n:vec3f,@location(2) col:vec3f,@location(3) mat:f32 }
struct Surface { @builtin(position) clip:vec4f,@location(0) p:vec3f,@location(1) n:vec3f,@location(2) col:vec3f,@location(3) @interpolate(flat) mat:f32 }
@vertex fn shadow(v:Vertex)->@builtin(position) vec4f {return cam.lightVP*vec4f(v.p,1);}
@vertex fn scene(v:Vertex)->Surface{
  var s:Surface; let clip=cam.vp*vec4f(v.p,1);
  s.clip=vec4f(clip.xy+cam.shift.xy*clip.w,clip.zw);
  s.p=v.p;s.n=v.n;s.col=v.col;s.mat=v.mat;return s;
}
fn hash(v:u32)->f32 {
  var n=v;n=(n^(n>>16u))*0x7feb352du;n=(n^(n>>15u))*0x846ca68bu;
  return f32(n^(n>>16u))*(1./4294967296.);
}
@fragment fn shade(s:Surface)->@location(0) vec4f{
  let n=normalize(s.n);let sc=cam.lightVP*vec4f(s.p,1);
  let vis=textureSampleCompare(shadows,shadowSampler,sc.xy*vec2f(.5,-.5)+.5,sc.z-.0011);
  var base=s.col;
  let tile=s.p.xz*.6;let footprint=max(fwidth(tile),vec2f(.0001));
  if(s.mat==1. && n.y>.8){
    let line=abs(fract(tile+.5)-.5)/footprint;
    base*=mix(.65,1.,smoothstep(.0,1.3,min(line.x,line.y)));
    base+=.014*sin(dot(floor(tile+.5),vec2f(29.5,9.27)));
  }
  if(s.mat==2.){base*=.97+.03*cos(s.p.y*5.8);}
  if(s.mat==3.){base*=.89+.11*cos(s.p.x*60.);}
  let diffuse=max(dot(n,cam.sun.xyz),0.);
  var color=base*(.49+.15*n.y+.44*vis*diffuse);
  color=mix(color,vec3f(.82,.83,.80),smoothstep(14.,66.,1./s.clip.w)*.68);
  if(cam.frame.y>0.){
    let p=vec2u(s.clip.xy);let id=(p.x*19349663u) ^ (p.y*83492791u) ^ (u32(cam.frame.x)*2654435761u);
    let budget=1u+(u32(floor(s.p.x+64.)) + u32(floor(s.p.z+64.)) + u32(cam.frame.x/8.))%4u;
    var noise=0.;for(var k=0u;k<budget;k++){noise+=hash(id+k*2246822519u)-.5;}
    color+=vec3f(noise*.32/f32(budget))+.022*(vec3f(hash(id+3u),hash(id+7u),hash(id+11u))-.5);
  }
  return vec4f(clamp(color,vec3f(0),vec3f(1)),1./s.clip.w);
}
