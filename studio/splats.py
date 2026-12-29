"""Mesh-constrained Gaussian surfels for OpenGL 3.3.

The animated skin is the depth proxy. A point sprite rasterizes each projected
covariance ellipse. Hair lives in the fitted cranium's rigid local frame.
"""

from functools import lru_cache

import moderngl as gl
import numpy as np

from .appearance import align
from .assets import MODELS
from .motion import GUIDES, PREVIOUS, bind_history
from .portrait import HAIR_TONE, SKIN_FINISH, strand_phase
from .reflectance import SHADER as RESPONSE_SHADER
from .strand_field import STEPS
from .texture import raster

PORTRAIT_LIGHT = """
uniform bool calibrated;
uniform vec3 room[29];
uniform float horizontal;
// Low-order irradiance plus the near-field gradient of the capture lights.
// Positions are in head-relative camera space, so zoom has no effect.
vec3 captureLight(vec3 n, vec3 p) {
    float x=n.x*horizontal, y=n.y, z=n.z;
    vec2 xy=clamp(p.xy*vec2(horizontal,1.)*10.,-1.2,1.2);
    vec3 l=room[0]+room[1]*x+room[2]*y+room[3]*z+
        room[4]*x*y+room[5]*x*z+room[6]*y*z+room[7]*x*x+room[8]*y*y+
        room[9]*xy.x+room[10]*xy.y+room[11]*xy.x*xy.x;
    return clamp(l,vec3(.58),vec3(1.48));
}
// One large warm key and a cool edge light. The photograph already carries
// diffuse shading, so preserve it in both the splats and the depth proxy.
void portraitLight(vec3 n, out vec3 light, out vec3 reflection) {
    vec3 lamp=normalize(vec3(-.86,.63,1.04));
    float key=smoothstep(-.44,.96,dot(n,lamp));
    float fill=max(0.,dot(n,normalize(vec3(.9,.14,.35))));
    float rim=pow(max(0.,1.-n.z),3.)*max(0.,n.x+.3*n.y);
    light=vec3(.52,.505,.52)+vec3(.645,.592,.532)*key+vec3(.087,.106,.15)*fill;
    float spec=pow(max(0.,dot(n,normalize(lamp+vec3(0.,0.,1.)))),42.);
    reflection=vec3(.038,.036,.032)*spec+vec3(.125,.151,.19)*rim;
}
"""

COMMON = (
    """
#version 330
"""
    + PREVIOUS
    + """
uniform mat3 view;
uniform vec3 center;
uniform vec2 scale;
uniform float pixels;
out vec3 rgb;
out float opacity;
flat out vec3 conic;
flat out vec2 centerDelta;
flat out mat2 localDelta;

vec2 screen(vec3 v) {
    return pixels * v.xy / (1.-1.05*v.z);
}

void projectSplat(vec3 p, vec2 axis, vec2 sigma, float bias) {
    float w = 1. - p.z * 1.05;
    gl_Position = vec4(p.xy*scale, -p.z*1.7 - bias, w);
    // EWA screen-space covariance in the two principal directions, with
    // a subpixel low-pass floor to suppress shimmer during motion.
    vec2 var = sigma*sigma*(pixels*pixels/(w*w)) + vec2(.14);
    float size = clamp(5.2*sqrt(max(var.x,var.y)), 2., 32.);
    gl_PointSize = size;
    centerDelta=vec2(0.);
    localDelta=mat2(0.);
    vec2 a = axis*inversesqrt(max(1e-12,dot(axis,axis)));
    vec2 b = vec2(-a.y,a.x);
    mat2 Q = (outerProduct(a,a)/var.x + outerProduct(b,b)/var.y)*(size*size);
    conic = vec3(Q[0][0], 2.*Q[0][1], Q[1][1]);
}
"""
)
SKIN = (
    COMMON
    + PORTRAIT_LIGHT
    + SKIN_FINISH
    + RESPONSE_SHADER
    + """
in ivec3 ids;
in vec3 bary;
in vec3 folds;
in vec2 uv;
in vec4 uvEdges;
in float radius;
uniform vec3 activity;
uniform sampler2D surface;
flat out vec2 centerUV;
flat out mat2 uvPerPixel;
flat out float diameter;
flat out vec3 sheen;
flat out float gloss;
vec3 fetch(int i, int row) {
    return texelFetch(surface, ivec2(i%256,i/256+row),0).rgb;
}
void main(){
    vec3 a=view*(fetch(ids.x,0)-center);
    vec3 b=view*(fetch(ids.y,0)-center);
    vec3 c=view*(fetch(ids.z,0)-center);
    vec3 p=a*bary.x + b*bary.y + c*bary.z;
    vec3 n=normalize(view*(fetch(ids.x,70)*bary.x + fetch(ids.y,70)*bary.y + fetch(ids.z,70)*bary.z));
    if(n.z<.02) {
        gl_Position=vec4(2.,2.,2.,1.); gl_PointSize=1.;return;
    }
    vec2 axis=vec2(-n.y,n.x)+vec2(.00001,0.);
    projectSplat(p,axis,radius*vec2(1.,max(.16,n.z)),.0013);
    // Each Gaussian carries its supporting triangle's local mapping from
    // screen pixels to photographed skin. Avoid magnifying collapsed triangles.
    centerUV=uv;
    diameter=gl_PointSize;
    mat2 edges=mat2(screen(b)-screen(a),screen(c)-screen(a));
    if(hasPrevious){
        vec3 oa=previousVertex(ids.x), ob=previousVertex(ids.y), oc=previousVertex(ids.z);
        centerDelta=previousScreen(oa*bary.x+ob*bary.y+oc*bary.z)-screen(p);
        // The skin texture follows the supporting triangle at each fragment.
        // A grazing triangle has no stable inverse, so keep its center motion.
        if(abs(determinant(edges))>.001){
            mat2 oldEdges=mat2(previousScreen(ob)-previousScreen(oa),
                               previousScreen(oc)-previousScreen(oa));
            mat2 change=(oldEdges-edges)*inverse(edges);
            if(max(length(change[0]),length(change[1]))<3.)
                localDelta=change*gl_PointSize;
        }
    }
    uvPerPixel=mat2(0.);
    if(abs(determinant(edges))>.001){
        mat2 j=mat2(uvEdges.xy,uvEdges.zw)*inverse(edges);
        float stretch=max(length(j[0]),length(j[1]));
        uvPerPixel=j*min(1.,.011/max(stretch,.000001));
    }
    portraitLight(n,rgb,sheen);
    if(calibrated) { rgb=captureLight(n,p); sheen*=.14; }
    if(measured && !calibrated){ rgb=mix(vec3(1.),rgb,.2); sheen*=.2; }
    sheen+=directionalTone(uv);
    gloss=skinLobes(n,p)*(calibrated?.48:1.);
    rgb*=1.+(.68+.32*age)*dot(folds,activity);
    opacity=.91;
    // Let the precisely clipped eyelid mesh carry the lash margin. Wide
    // splats crossing the opening would veil the moving cornea at a blink.
    vec2 eyeOffset=abs(vec2(abs(uv.x-.5)-.072,uv.y-.371));
    float lid=1.-smoothstep(.80,1.23,length(eyeOffset/vec2(.027,.023)));
    opacity*=1.-.92*lid;
}
"""
)
HAIR = (
    COMMON
    + HAIR_TONE
    + """
in vec3 local, color, tangent;
uniform bool measuredHair;
in float radius, alpha, fiberWidth;
uniform mat3 rotation;
uniform vec3 translate;
uniform mat3 oldRotation;
uniform vec3 oldOrigin;
vec2 strandWidth(vec3 axis, float strand){
    vec2 width=mix(vec2(1.48,.52),vec2(2.38,.215),strand);
    if (fiberWidth>0.) width=vec2(1.,fiberWidth/radius);
    width.x*=max(.32,length(normalize(axis+vec3(.00001)).xy));
    return width;
}
mat2 axes(vec3 axis, vec2 sigma){
    vec2 u=normalize(axis.xy+vec2(.0001));
    return mat2(u*sigma.x,vec2(-u.y,u.x)*sigma.y);
}
void main(){
    vec3 p=view*(rotation*local+translate-center);
    vec3 axis=view*rotation*tangent;
    vec3 n=normalize(view*rotation*(local-vec3(0.,.312,.021)));
    if(n.z<-.29) {
        gl_Position=vec4(2.,2.,2.,1.); gl_PointSize=1.;return;
    }
    float strand=smoothstep(1.1,1.55,length(axis));
    vec2 width=strandWidth(axis,strand);
    projectSplat(p,axis.xy+vec2(.0001),radius*width,.00025);
    if(hasPrevious){
        vec3 old=oldRotation*local+oldOrigin;
        vec3 oldAxis=oldRotation*tangent;
        centerDelta=previousScreen(old)-screen(p);
        // Carry each point within the projected hair ellipse through rotation,
        // foreshortening and zoom, with the same low-pass floor as color.
        if(min(length(axis.xy),length(oldAxis.xy))>.05){
            vec2 s=radius*width*pixels/(1.-1.05*p.z);
            vec2 t=radius*strandWidth(oldAxis,strand)*oldPixels/(1.-1.05*old.z);
            mat2 base=axes(axis,sqrt(s*s+vec2(.14)));
            mat2 prior=axes(oldAxis,sqrt(t*t+vec2(.14)));
            localDelta=(prior-base)*inverse(base)*gl_PointSize;
        }
    }
    vec3 halfDir=normalize(vec3(-.42,.62,1.));
    float along=dot(normalize(axis+vec3(.00001)),halfDir);
    float spec=.076*exp(-48.*(along-.10)*(along-.10))+.041*exp(-18.*(along+.18)*(along+.18));
    float key=clamp(dot(n,halfDir),0.,1.);
    float edge=pow(clamp(1.-abs(n.z),0.,1.),3.);
    rgb=color*(.82+.27*key)+vec3(.97,.93,.9)*spec*(.35+.65*key)*(.45+.55*strand);
    rgb+=vec3(.93,.86,.8)*edge*(.023+.052*strand)*smoothstep(-.25,.8,n.x+.42*n.y);
    if(measuredHair) {
        rgb=mix(color*(.88+.16*key),rgb,.54);
    }
    rgb=hairTone(rgb,local);
    opacity=alpha*.97*smoothstep(-.29,.025,n.z);
}
"""
)
FRAG = (
    """
#version 330
"""
    + GUIDES
    + """
flat in vec2 centerDelta;
flat in mat2 localDelta;
#ifdef TEXTURED_SKIN
"""
    + SKIN_FINISH
    + """
uniform sampler2D photo;
flat in vec2 centerUV;
flat in mat2 uvPerPixel;
flat in float diameter;
flat in vec3 sheen;
flat in float gloss;
#endif
in vec3 rgb;
in float opacity;
flat in vec3 conic;
layout(location=0) out vec4 frag;
void main() {
    vec2 d = (gl_PointCoord-vec2(.5))*vec2(1.,-1.);
    float q = dot(conic,vec3(d.x*d.x,d.x*d.y,d.y*d.y));
    if(q>6.76) discard;
    vec3 color=rgb;
    #ifdef TEXTURED_SKIN
    vec2 st=centerUV + uvPerPixel*(d*diameter);
    vec3 base=textureGrad(photo,st,uvPerPixel[0],uvPerPixel[1]).rgb;
    vec3 broad=textureGrad(photo,st,uvPerPixel[0]*3.,uvPerPixel[1]*3.).rgb;
    float detail=clamp(dot(base-broad,vec3(.299,.587,.114)),-.088,.088);
    vec4 m=textureGrad(skinMaterial,st,uvPerPixel[0],uvPerPixel[1]);
    color=(finishTone(base,m)+.24*detail)*rgb+sheen*(1.+detail*3.);
    color+=gloss*m.b*vec3(1.,.957,.89);
    #endif
    frag=vec4(color,opacity*exp(-.5*q));
    guides=geometryGuides(centerDelta+localDelta*d,frag.a);
}
"""
)


@lru_cache(maxsize=1)
def samples():
    """Quasi-uniform UV samples with physical radii from the local area ratio."""
    side = 800
    with np.load(MODELS / "gnm_head.npz") as data:
        groups = dict(zip(data["vertex_group_names"], data["vertex_groups"]))
        faces = data["triangles"]
        valid = groups["skin_exterior"][faces].mean(1) > 0.6
        rest = data["template_vertex_positions"]
        valid &= (rest[faces, 1].mean(1) > 0.15) & (rest[faces, 2].mean(1) > -0.02)
        faces = faces[valid]
        xyz = rest[faces]
        uv = data["triangle_uvs"][valid].copy()
    uv[:, :, 1] = 1 - uv[:, :, 1]
    uv = uv * side - 0.5
    y, x, tri, bc = [np.concatenate(v) for v in zip(*raster(uv, side, side))]
    a, b, c = xyz.transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    u, v, w = uv.transpose(1, 0, 2)
    m, n = (v - u).T
    p, q = (w - u).T
    density = np.maximum(np.abs(m * q - n * p), 1e-6)
    sigma = (0.69 * np.sqrt(area / density)).clip(0.0002, 0.0025)
    coords = (np.column_stack((x, y)) + 0.5) / side
    # The eyes, nose and mouth retain the dense grid. The shaded proxy also
    # covers the smoother scalp, ears and neck, so use wider samples there.
    points = np.einsum("ij,ijk->ik", bc, xyz[tri])
    detail = (points[:, 2] > 0.059) & (points[:, 1] > 0.195) & (points[:, 1] < 0.366)
    keep = detail | ((x % 2 == 0) & (y % 2 == 0))
    radius = np.where(detail, 1.0, 1.75) * sigma[tri]
    tri, bc, coords, radius = tri[keep], bc[keep], coords[keep], radius[keep]
    folds = crease_weights(points[keep])
    edges = np.column_stack((v - u, w - u)) / side
    return np.ascontiguousarray(faces[tri], dtype="i"), np.column_stack(
        (bc, folds, coords, edges[tri], radius)
    ).astype("f")


def crease_weights(points):
    """Signed crease and highlight pairs fixed to the skin, in template mm."""
    x, y, z = points.T * 1000.0
    side = np.abs(x)

    def fold(d):
        return 0.055 * np.exp(-(((d + 2.1) / 1.65) ** 2)) - 0.109 * np.exp(-((d / 1.31) ** 2))

    t = np.clip((264 - y) / 40.0, 0, 1)
    smile = fold(side - 16 - 16 * np.sin(1.5 * t)) * np.exp(-(((y - 245) / 18) ** 4))
    arc = y + 0.0036 * x * x + 0.48 * np.sin(x * 0.24)
    brow = (fold(arc - 341) + 0.65 * fold(arc - 349)) * np.exp(-((x / 38) ** 4))
    at_eye = np.exp(-(((side - 53) / 9) ** 2))
    squint = at_eye * (
        fold(y - 300 + 0.32 * (side - 48)) + 0.62 * fold(y - 296 + 0.55 * (side - 48))
    )
    face = np.clip((z - 68.0) / 28.0, 0, 1)
    return np.column_stack((smile, brow, squint)) * face[:, None]


class FacialMotion:
    """Measure expression against the saved neutral identity, independent of pose."""

    def __init__(self):
        with np.load(MODELS / "gnm_head.npz") as data:
            groups = dict(zip(data["vertex_group_names"], data["vertex_groups"]))
            base = data["template_vertex_positions"]
        lip = np.flatnonzero(groups["upper_lip"] > 0.5)
        self.corners = lip[[np.argmin(base[lip, 0]), np.argmax(base[lip, 0])]]
        self.regions = [
            np.flatnonzero(groups[side + part] > 0.5)[::3]
            for side in ("left", "right")
            for part in ("_brow_region", "_orbital_region")
        ]

    def distances(self, vertices):
        a, b = vertices[self.corners]
        l0, l1, r0, r1 = (vertices[ids].mean(0) for ids in self.regions)
        return np.array(
            [
                np.linalg.norm(a - b),
                0.5 * (np.linalg.norm(l0 - l1) + np.linalg.norm(r0 - r1)),
            ]
        )

    def activity(self, vertices):
        smile, brow = self.distances(vertices) - self.neutral
        return tuple(np.clip([smile / 0.011, brow / 0.002, -brow / 0.002], 0, 1))


def hair_gaussians(points, phase=None):
    """Use segment length and cross section as independent principal axes."""
    guides = np.linalg.norm(points[:, 8:], axis=1) > 1.73
    if not guides.any() or guides.sum() % STEPS:
        coat = np.column_stack((points, np.zeros(len(points), "f")))
        return coat if phase is None else np.column_stack((coat, phase))
    hair = points[guides].reshape(-1, STEPS, 11)
    diff = np.diff(hair[:, :, :3], axis=1)
    chord = np.linalg.norm(diff, axis=2)
    segments = (hair[:, :-1] + hair[:, 1:]) * 0.5
    segments[:, :, 6] = np.clip(chord * 0.55, 0.00038, 0.0058)
    segments[:, :, 8:] = diff * (1.82 / np.maximum(chord[:, :, None], 1e-7))
    thickness = np.float32([0.00016, 0.00019, 0.00017, 0.00015, 0.00011, 0.000074])
    width = np.broadcast_to(thickness, chord.shape)
    # The inner layer goes first. Interleave guides from different regions
    # in order of lift above their roots, preventing tip-over-root banding.
    lift = np.linalg.norm(hair[:, :, :3] - [0, 0.312, 0.021], axis=2)
    if np.percentile(chord, 95) > 0.007:
        # Long locks consist of multiple joined guides. Sort by distance to a
        # common cranial ellipsoid so the roots do not cross the outer layer.
        depth = (segments[:, :, :3] - [0, 0.312, 0.021]) / [0.081, 0.101, 0.102]
        key = np.linalg.norm(depth, axis=2)
    else:
        key = (lift[:, :-1] + lift[:, 1:]) * 0.5 - lift[:, :1]
    order = np.argsort(key.ravel(), kind="stable")
    fibers = np.column_stack((segments.reshape(-1, 11), width.ravel()))[order]
    coat = np.column_stack((points[~guides], np.zeros((~guides).sum(), "f")))
    if phase is not None:
        seeds = phase[guides].reshape(-1, STEPS)[:, :-1].ravel()
        fibers = np.column_stack((fibers, seeds[order]))
        coat = np.column_stack((coat, phase[~guides]))
    return np.vstack((coat, fibers)).astype("f")


class Splats:
    def __init__(self, ctx):
        self.ctx = ctx
        self.surface = ctx.texture((256, 140), 3, dtype="f4")
        self.buffer = np.zeros((140 * 256, 3), "f")
        self.skin = ctx.program(
            vertex_shader=SKIN,
            fragment_shader=FRAG.replace("#version 330", "#version 330\n#define TEXTURED_SKIN"),
        )
        self.hair = ctx.program(vertex_shader=HAIR, fragment_shader=FRAG)
        ids, attr = samples()
        self.cloud = ctx.vertex_array(
            self.skin,
            [
                (ctx.buffer(ids), "3i", "ids"),
                (ctx.buffer(attr), "3f 3f 2f 4f 1f", "bary", "folds", "uv", "uvEdges", "radius"),
            ],
        )
        self.fibers = None
        self.fiber_data = None
        self.rotation, self.shift = np.eye(3, dtype="f"), np.zeros(3, "f")
        self.motion = FacialMotion()

    def set_hair(self, points):
        if self.fibers is not None:
            self.fibers.release()
            self.fiber_data.release()
            self.fibers = None
        if len(points):
            self.fiber_data = self.ctx.buffer(hair_gaussians(points, strand_phase(points)))
            self.fibers = self.ctx.vertex_array(
                self.hair,
                [
                    (
                        self.fiber_data,
                        "3f 3f 1f 1f 3f 1f 1f",
                        "local",
                        "color",
                        "radius",
                        "alpha",
                        "tangent",
                        "fiberWidth",
                        "phase",
                    )
                ],
            )

    def render(self, fb, vertices, normals, view, scale, center, anchors, rest, motion=None):
        ctx = self.ctx
        self.buffer[: len(vertices)] = vertices
        self.buffer[70 * 256 : 70 * 256 + len(vertices)] = normals
        self.surface.write(self.buffer)
        self.surface.use(1)
        self.skin["surface"].value = 1
        self.skin["photo"].value = 0
        self.skin["activity"].value = self.motion.activity(vertices)
        for prog in (self.skin, self.hair):
            bind_history(prog, motion)
            prog["scale"].value = scale[0], scale[1]
            prog["pixels"].value = scale[0] * fb.size[0] * 0.5
            prog["center"].value = tuple(center)
            prog["view"].write(view.T.astype("f").tobytes())
        ctx.enable(gl.PROGRAM_POINT_SIZE | gl.BLEND)
        ctx.blend_func = (
            gl.SRC_ALPHA,
            gl.ONE_MINUS_SRC_ALPHA,
            gl.ONE,
            gl.ONE_MINUS_SRC_ALPHA,
        )
        fb.depth_mask = False
        self.cloud.render(gl.POINTS)
        if self.fibers is not None:
            rot, shift = align(rest, vertices[anchors])
            self.rotation, self.shift = rot, shift
            self.hair["rotation"].write(rot.T.astype("f").tobytes())
            self.hair["translate"].value = tuple(shift)
            self.fibers.render(gl.POINTS)
        fb.depth_mask = True
        ctx.disable(gl.PROGRAM_POINT_SIZE | gl.BLEND)
