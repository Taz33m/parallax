struct Display { dims:vec2f,phase:vec2f,split:f32,mode:u32,gain:f32,fixedLeft:u32 }
@group(0) @binding(0) var<uniform> u:Display;
@group(0) @binding(1) var low:texture_2d<f32>;
@group(0) @binding(2) var neural:texture_2d<f32>;
@group(0) @binding(3) var reference:texture_2d<f32>;
@group(0) @binding(4) var rejections:texture_2d<f32>;
@group(0) @binding(5) var s:sampler;
@vertex fn screen(@builtin(vertex_index) i:u32)->@builtin(position) vec4f{
  let xy=array(vec2f(-1,-1),vec2f(3,-1),vec2f(-1,3));return vec4f(xy[i],0,1);
}
@fragment fn present(@builtin(position) p:vec4f)->@location(0) vec4f{
  let uv=p.xy/u.dims;
  var lr=textureSampleLevel(low,s,uv+2.*u.phase/u.dims,0).rgb;
  if(u.fixedLeft!=0u){lr=textureLoad(low,vec2i(p.xy),0).rgb;}
  let sr=textureLoad(neural,vec2i(p.xy),0).rgb;
  var color=select(sr,lr,uv.x<u.split);
  if(u.mode==1u){
    let truth=textureLoad(reference,vec2i(p.xy),0).rgb;
    let error=clamp(dot(abs(color-truth),vec3f(1./3.))*u.gain,0.,1.);
    let cool=mix(vec3f(.045,.06,.105),vec3f(.35,.25,.56),min(error*2.,1.));
    color=mix(cool,vec3f(1.,.72,.25),max(error*2.-1.,0.));
  }
  if(u.mode==2u){
    let mask=textureLoad(rejections,vec2i(p.xy),0);
    color=sr*.65;color=mix(color,vec3f(.98,.28,.12),mask.r*.94);
    color=mix(color,vec3f(.15,.84,.80),mask.g*.84);
  }
  return vec4f(color,1);
}
