"""Offscreen GLSL transition runner (moderngl). Needs the optional extra: ``pip install numpy-vfx[gl]``.

Ships three original transitions (ZoomFlash, ShakeFlash, InkWipe; MIT like the rest of this package).
It can also load any transition in the gl-transitions format (https://github.com/gl-transitions/gl-transitions,
MIT, each file carries its author's name in the header) from a folder you point it at with `shader_dir`:
those shaders are NOT bundled here. Keep their license headers if you copy any of them.

    gl = GL(640, 360)
    frame = gl.render("ZoomFlash", a_rgb_uint8, b_rgb_uint8, 0.5)         # frames are RGB uint8
    gl.render("crosswarp", a, b, 0.5)                                    # only if shader_dir has crosswarp.glsl
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

CUSTOM = {
    "ZoomFlash": """
vec4 transition(vec2 uv){ float p=progress; vec2 c=vec2(.5);
  float zA=1.0+p*0.9, zB=1.35-p*0.35; vec4 a=vec4(0),b=vec4(0);
  for(int i=0;i<12;i++){ float k=float(i)/11.0*0.06*(p<.5?p*2.:(1.-p)*2.);
    a+=getFromColor(c+(uv-c)/(zA+k)); b+=getToColor(c+(uv-c)/(zB-k)); }
  a/=12.; b/=12.; vec4 col=mix(a,b,smoothstep(.42,.58,p));
  float fl=exp(-pow((p-.5)*6.0,2.0)); return col+vec4(fl*1.2); }""",
    "ShakeFlash": """
vec4 transition(vec2 uv){ float p=progress; float e=sin(p*3.14159);
  vec2 sh=vec2(sin(p*90.),cos(p*77.))*0.025*e; float s=1.+0.12*e;
  vec2 u=(uv-.5)/s+.5+sh; float r=0.012*e;
  vec4 a=vec4(getFromColor(u+vec2(r,0)).r,getFromColor(u).g,getFromColor(u-vec2(r,0)).b,1);
  vec4 b=vec4(getToColor(u+vec2(r,0)).r,getToColor(u).g,getToColor(u-vec2(r,0)).b,1);
  vec4 col=mix(a,b,step(.5,p)); return col+vec4(pow(e,4.)*0.6); }""",
    "InkWipe": """
float h(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}
float n(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
  return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y);}
vec4 transition(vec2 uv){ float d=distance(uv*vec2(ratio,1.),vec2(.5*ratio,.5));
  float v=d*1.1+(n(uv*6.+progress*2.)*.5+n(uv*14.)*.25)*.5; float t=progress*1.5-.1;
  float m=smoothstep(t-.02,t+.02,v); float edge=smoothstep(.06,0.,abs(v-t));
  return mix(getToColor(uv),getFromColor(uv),m)*(1.-edge*.7); }""",
}

VERT = "#version 330\nin vec2 p; out vec2 vUV; void main(){ vUV=p*.5+.5; gl_Position=vec4(p,0,1);}"


def load_shader(name: str, shader_dir: str | None = None) -> str:
    """GLSL body for a built-in transition, or `<shader_dir>/<name>.glsl` in gl-transitions format."""
    if name in CUSTOM:
        return CUSTOM[name]
    if shader_dir is None:
        raise KeyError(f"unknown transition {name!r}; built-ins: {sorted(CUSTOM)} (pass shader_dir to load gl-transitions files)")
    s = (Path(shader_dir) / f"{name}.glsl").read_text(encoding="utf-8")
    # `uniform float x; // = 0.5`  ->  `uniform float x = 0.5;`
    return re.sub(r"uniform\s+(\w+)\s+(\w+)\s*;\s*//\s*=\s*([^\n]+)", lambda m: f"uniform {m[1]} {m[2]} = {m[3].strip()};", s)


def frag(body: str) -> str:
    return ("#version 330\nuniform sampler2D _from,_to; uniform float progress,ratio; in vec2 vUV; out vec4 fc;\n"
            "vec4 getFromColor(vec2 uv){return texture(_from,uv);} vec4 getToColor(vec2 uv){return texture(_to,uv);}\n"
            + body + "\nvoid main(){ fc=transition(vUV); fc.a=1.; }")


class GL:
    """Offscreen renderer of fixed size (w, h). Needs an OpenGL 3.3 capable (possibly software) context."""

    def __init__(self, w: int, h: int, shader_dir: str | None = None):
        import moderngl
        self.ctx = moderngl.create_standalone_context()
        self.w, self.h, self.shader_dir = w, h, shader_dir
        self.fbo = self.ctx.simple_framebuffer((w, h))
        self.vbo = self.ctx.buffer(np.array([-1, -1, 1, -1, -1, 1, 1, 1], "f4").tobytes())
        self.tex = [self.ctx.texture((w, h), 3) for _ in range(2)]
        for t in self.tex:
            t.filter = (moderngl.LINEAR, moderngl.LINEAR)
            t.repeat_x = t.repeat_y = False
        self.progs = {}

    def prog(self, name: str):
        if name not in self.progs:
            p = self.ctx.program(vertex_shader=VERT, fragment_shader=frag(load_shader(name, self.shader_dir)))
            self.progs[name] = (p, self.ctx.simple_vertex_array(p, self.vbo, "p"))
        return self.progs[name]

    def render(self, name: str, a: np.ndarray, b: np.ndarray, prog: float) -> np.ndarray:
        """a, b: (h, w, 3) uint8 RGB; prog 0..1 -> (h, w, 3) uint8 RGB."""
        p, vao = self.prog(name)
        for i, f in enumerate((a, b)):
            self.tex[i].write(np.ascontiguousarray(f[::-1]).tobytes())
            self.tex[i].use(i)
        for k, v in (("_from", 0), ("_to", 1), ("progress", float(prog)), ("ratio", self.w / self.h)):
            if k in p:
                p[k].value = v   # the compiler drops unused uniforms
        self.fbo.use()
        vao.render(mode=5)
        return np.frombuffer(self.fbo.read(components=3), np.uint8).reshape(self.h, self.w, 3)[::-1]


def list_ok(w: int = 320, h: int = 180, shader_dir: str | None = None) -> tuple[list[str], list[str]]:
    """Try every built-in (and every .glsl in shader_dir) and return (names that compile and render, names that fail)."""
    gl = GL(w, h, shader_dir)
    ok, bad, z = [], [], np.zeros((h, w, 3), np.uint8)
    names = list(CUSTOM) + ([p.stem for p in sorted(Path(shader_dir).glob("*.glsl"))] if shader_dir else [])
    for n in names:
        try:
            gl.render(n, z, z, .5)
            ok.append(n)
        except Exception:
            bad.append(n)
    return ok, bad
