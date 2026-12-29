"""Interactive OpenGL mesh inspection. All positions enter in camera space."""

import math

import moderngl as gl
import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from .appearance import align, anchors
from .assets import MODELS
from .dlss_view import DlssPass
from .hair_mesh import HairMesh, ribbons
from .lash_render import LashPass
from .lids import Lids
from .motion import GUIDES, PREVIOUS, bind_history
from .portrait import SKIN_FINISH, AgeShape, strand_colors, strand_phase
from .reflectance import SHADER as RESPONSE_SHADER
from .reflectance import basis
from .splats import PORTRAIT_LIGHT, Splats
from .texture import render_layout

BACKGROUND_VERT = """
#version 330
out vec2 uv;
void main() {
    uv = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2);
    gl_Position = vec4(2. * uv - 1., 0., 1.);
}
"""
BACKGROUND_FRAG = """
#version 330
in vec2 uv;
layout(location=0) out vec4 frag;
layout(location=1) out vec4 guides;
uniform vec2 resolution;
uniform float fadeScale;
uniform bool portrait;
void main() {
    vec2 p = (uv - .5) * resolution;
    vec2 lines = abs(fract(p / 48. + .5) - .5);
    float grid = 1. - smoothstep(.0, .024, min(lines.x,lines.y));
    float halo = exp(-dot(p,p) * 5. / (resolution.y * resolution.y));
    vec3 color = portrait ? mix(vec3(.078,.087,.117),vec3(.24,.256,.29),halo)
                          : mix(vec3(.06,.08,.098), vec3(.17,.23,.263), halo);
    float alpha = 1.;
    if (fadeScale > 0.) {
        // Expand the portrait mask about the frame center without changing the backdrop.
        vec2 mask = p / (resolution.y * fadeScale);
        float edge = .5 + mask.y - .089 * smoothstep(.08, .32, abs(mask.x));
        alpha = 1. - smoothstep(.052, .213, edge);
    }
    frag = vec4(color + (portrait ? 0. : .019) * grid, alpha);
    guides = vec4(0.,0.,1.,frag.a);
}
"""
HEAD_VERT = (
    """
#version 330
"""
    + PREVIOUS
    + """
in int modelIndex;
out vec3 previousClip;
in vec3 vertex, normal, albedo;
in vec2 uv;
out vec2 st;
in vec3 region;
out vec3 feature;
uniform mat3 view;
uniform vec3 center;
uniform vec3 lips, forward;
uniform vec3 eyeOrigins[2];
uniform vec3 upperEdges[2];
uniform vec3 lowerEdges[2];
uniform vec3 lidRight;
uniform vec3 lidUp;
out vec3 cameraPoint;
out float lashGap;
out vec2 lowerMargin;
out float mouthDepth;
uniform vec2 scale;
uniform bool lines;
out vec3 N, color;
void main() {
    vec3 p = view * (vertex-center);
    cameraPoint=p;
    N = view * normal;
    lashGap = 0.;
    lowerMargin=vec2(0.,8.);
    if (region.z > .5) {
        int eye = region.z > 1.5 ? 1 : 0;
        N = view * normalize(vertex-eyeOrigins[eye]);
        lashGap = dot(lidUp,lidUp) > .5 ? dot(upperEdges[eye]-vertex,lidUp)*1000. : 5.;
        if(dot(lidUp,lidUp)>.5){
            vec3 rel=(vertex-lowerEdges[eye])*1000.;
            lowerMargin=vec2(dot(rel,lidRight),dot(rel,lidUp));
        }
    }
    color = albedo;
    st = uv;
    feature = region;
    mouthDepth = 1000.*dot(vertex-lips,forward);
    float perspective = 1. - p.z * 1.05;
    gl_Position = vec4(p.xy * scale, -p.z * 1.7 - (lines ? .0006 : 0.), perspective);
    // Perspective interpolation of the previous homogeneous position tracks
    // the same material point through changing jaw, eye and facial geometry.
    previousClip=vec3(0.);
    if (hasPrevious) {
        vec3 old=previousVertex(modelIndex);
        previousClip=vec3(oldPixels*old.xy,1.-old.z*1.05);
    }
}
"""
)
HEAD_FRAG = (
    """
#version 330
"""
    + PORTRAIT_LIGHT
    + SKIN_FINISH
    + RESPONSE_SHADER
    + GUIDES
    + """
in vec3 previousClip;
uniform vec2 halfResolution;
in vec3 N, color;
in vec2 st;
in vec3 feature;
in float mouthDepth;
in float lashGap;
in vec2 lowerMargin;
in vec3 cameraPoint;
uniform vec3 iris;
uniform vec2 eyeView[2];
uniform sampler2D skin;
uniform sampler2D eyeDetail;
uniform bool splatted;
uniform bool textured;
uniform bool lines;
layout(location=0) out vec4 frag;
#ifdef PHOTO_FIT
// Offline only. Record the material coordinates of the visible surface.
layout(location=2) out vec4 skinSample;
layout(location=3) out vec4 normalSample;
layout(location=4) out vec4 eyeSample;
#endif
void main() {
    vec3 n = normalize(N);
#ifdef PHOTO_FIT
    skinSample = vec4(st, cameraPoint.xy);
    normalSample = vec4(n, feature.z);
    eyeSample = vec4(0.);
#endif
    vec3 l = normalize(vec3(-.62,.83,.74));
    float key = max(0., (dot(n,l) + .22) / 1.22);
    float fill = max(0., dot(n, normalize(vec3(.9,.03,.35))));
    float rim = pow(1.-abs(n.z), 3.) * max(0., n.x+.3*n.y);
    float spec = pow(max(dot(n,normalize(l+vec3(0.,0.,1.))),0.),36.);
    vec3 c = color * (vec3(.33,.31,.34) + vec3(.78,.75,.69)*key
                    + vec3(.24,.34,.43)*fill);
    c += spec * vec3(.12,.12,.11) + rim * vec3(.19,.36,.43);
    if (textured && length(st) > .012) {
        vec4 m=texture(skinMaterial,st);
        vec3 photo = finishTone(texture(skin, st).rgb,m);
        c = photo * (vec3(.56,.555,.59)+vec3(.53,.50,.465)*key+.21*fill)
            + .045*spec + .115*rim;
        if (splatted) {
            vec3 light, reflection;
            portraitLight(n,light,reflection);
            c=photo*light+reflection;
        }
        if(calibrated) c=photo*captureLight(n,cameraPoint)+.005*spec;
        if(measured && !calibrated) c=mix(photo,c,.2);
        c+=directionalTone(st);
        c+=skinLobes(n,cameraPoint)*m.b*vec3(1.,.957,.89)*(calibrated?.48:1.);
    }
    if(textured && feature.z>.5) {
        // The apparent iris sits slightly behind the cornea. Use each
        // animated eye's local view direction for shallow parallax.
        vec2 slope = eyeView[feature.z > 1.5 ? 1 : 0];
        vec2 pupil = feature.xy + slope*vec2(.265,.115);
#ifdef PHOTO_FIT
        eyeSample = vec4(pupil, lashGap, 1.);
#endif
        float r = length(pupil);
        float angle = atan(pupil.y,pupil.x);
        float twist=angle+.032*sin(9.*angle+5.*r)+.014*cos(20.*angle-4.*r);
        float fibers=(.055*sin(33.*twist+3.*r)+.044*cos(51.*twist-2.*r)
                      +.028*sin(81.*twist+6.*r))*smoothstep(.33,.53,r);
        vec3 pigment=mix(iris,vec3(dot(iris,vec3(.27,.55,.18))),.26);
        vec2 irisUV=clamp(.5+.5*pupil,.01,.99);
        irisUV.x=(irisUV.x+feature.z-1.)*.5;
        vec3 variation=texture(eyeDetail,irisUV).rgb-vec3(128./255.);
        pigment*=1.16+fibers+.09*sin(6.*r)-.18*pupil.y;
        pigment=max(vec3(.035),pigment+.71*variation);
        pigment*=1.-.50*smoothstep(.77,.99,r);
        vec3 eye=mix(vec3(.038,.031,.029),pigment,smoothstep(.36,.445,r));
        vec3 white=mix(vec3(.75,.71,.67),vec3(.50,.32,.29),smoothstep(.98,2.29,r));
        eye=mix(eye,white,smoothstep(.92,1.05,r));
        float clearance=lashGap-.019*lowerMargin.x*lowerMargin.x;
        float lid=(.48+.52*smoothstep(-.5,3.95,clearance))*(1.-.24*smoothstep(.97,2.,abs(pupil.x)));
        lid*=1.-.16*smoothstep(.51,1.,-pupil.y);
        vec3 reflected=reflect(vec3(0.,0.,-1.),n);
        float soft=pow(max(0.,dot(reflected,normalize(vec3(-.29,.24,1.)))),44.);
        float glow=pow(max(0.,dot(reflected,normalize(vec3(.54,-.26,1.)))),65.);
        float glint=(pow(soft,7.)+.11*soft+.116*glow)*smoothstep(-.4,1.1,clearance);
        c=eye*lid*(.86+.17*key)+vec3(.92,.95,1.)*glint;
        if(calibrated) {
            // Reflected ambient light softens the limbal boundary and the
            // contrast between the iris, pupil and sclera under the lid.
            float side=clamp(cameraPoint.x*horizontal*10.,-1.,1.);
            vec3 sclera=clamp(room[12]+side*room[13],.13,.85)*vec3(.96,.99,1.02);
            vec3 ambient=sclera*vec3(.27,.32,.43);
            float radius=r*1.012;
            float rolloff=1.-.26*smoothstep(1.,2.3,r);
            vec3 tint=mix(iris*vec3(1.03,1.16,1.15),pigment,.60);
            tint+=.25*variation*smoothstep(.28,.59,radius);
            tint*=1.-.21*smoothstep(.72,1.08,radius);
            vec3 globe=mix(ambient*.62,tint,smoothstep(.26,.48,radius));
            vec3 corner=mix(sclera*rolloff,vec3(.407,.25,.29),smoothstep(1.20,2.25,r)*.82);
            globe=mix(globe,corner,smoothstep(.89,1.32,radius));
            float shade=mix(.56,1.,smoothstep(-.7,5.1,clearance));
            shade*=1.-.15*smoothstep(.58,1.12,-pupil.y);
            vec3 lamp=normalize(vec3(.29*horizontal,.16,1.));
            float flash=pow(max(dot(reflected,lamp),0.),105.);
            // Keep reflected light on the cornea as the iris turns under it.
            vec2 light=(reflected.xy-lamp.xy)*vec2(13.,17.);
            float catchlight=exp(-dot(light,light));
            float bounce=exp(-dot(pupil-vec2(.27,.12),pupil-vec2(.27,.12))*82.);
            vec3 window=vec3(.32,.43,.60)*(.40*flash+.94*catchlight+1.24*bounce)+vec3(.13,.17,.21)*glint;
            c=globe*shade+ambient*.22+window*smoothstep(-.4,1.25,clearance);
            // Fit the diffuse response of the eye separately from the skin.
            // Use continuous surface and iris coordinates, never a frame index.
            float scl=smoothstep(.86,1.27,r);
            float height=clamp(cameraPoint.y*10.,-1.,1.);
            float nx=n.x*horizontal;
            vec3 diffuse=room[14]+room[15]*scl+room[16]*side+room[17]*height+
                room[18]*side*side+room[19]*nx+room[20]*n.y+room[21]*(1.-n.z)+
                room[22]*pupil.x+room[23]*pupil.y+room[24]*smoothstep(0.,5.,lashGap)+
                scl*(room[25]*side+room[26]*height+room[27]*nx+room[28]*n.y);
            c+=clamp(diffuse,vec3(-.14),vec3(.16));
        }
        // Wet lower meniscus, lid contact shadow and a narrow warm transition
        // toward the tear duct. Distance follows the posed lid, not the iris.
        float bottom=lowerMargin.y-.020*lowerMargin.x*lowerMargin.x;
        float border=min(clearance,bottom);
        float contact=1.-smoothstep(-.35,1.45,border);
        float tear=exp(-13.*(bottom-.28)*(bottom-.28))*smoothstep(.4,2.,clearance);
        c=mix(c,c*vec3(.69,.59,.60)+vec3(.071,.043,.052),contact);
        c*=1.-.15*(1.-smoothstep(0.,3.7,clearance));
        c+=vec3(.056,.071,.084)*tear*(.43+.57*max(0.,n.z));
    } else if(textured && feature.z<-1.5) {
        c=color*(.18+.26*key+.09*fill);
    } else if(textured && feature.z<-.5) {
        float exposure=smoothstep(-24.,-6.,mouthDepth);
        float side=1.-.34*smoothstep(9.,24.,abs(feature.x));
        c=color*(.25+.42*key+.14*fill)*(.39+.61*exposure)*side;
        c+=vec3(.075)*spec*exposure;
    }
    if(textured && feature.z < -2.5){
        float tip=smoothstep(-18.,5.,mouthDepth);
        float groove=exp(-abs(feature.x)*.78);
        float noise=fract(sin(dot(floor(feature.xy*3.),vec2(18.214,43.68)))*39123.21);
        float light=(.40+.40*key+.17*fill+.085*noise-.125*groove);
        c=mix(vec3(.135,.046,.05),vec3(.99,.61,.57),tip)*light;
        c+=vec3(.13,.11,.10)*spec*tip;
    }
    frag = vec4(lines ? mix(c, vec3(.025,.075,.10), .67) : c, 1.);
    vec2 delta=previousClip.z>0. ? previousClip.xy/previousClip.z + halfResolution - gl_FragCoord.xy : vec2(0.);
    guides=geometryGuides(delta,1.);
}
"""
)


def material(groups, count):
    colors = np.tile(np.float32([0.94, 0.67, 0.53]), (count, 1))
    for name, rgb in {
        "mouth_sock": (0.17, 0.045, 0.055),
        "upper_lip": (0.72, 0.33, 0.30),
        "lower_lip": (0.85, 0.44, 0.38),
        "gums": (0.59, 0.23, 0.22),
        "tongue": (0.79, 0.30, 0.32),
        "teeth": (0.97, 0.92, 0.85),
        "eyes": (0.92, 0.93, 0.9),
        "irises": (0.135, 0.32, 0.34),
        "pupils": (0.02, 0.04, 0.045),
    }.items():
        colors[groups[name] > 0.5] = rgb
    return colors


class HeadRenderer:
    """Shared OpenGL scene for the live widget and offscreen pose checks."""

    def configure(self):
        with np.load(MODELS / "gnm_head.npz") as data:
            groups = dict(zip(data["vertex_group_names"], data["vertex_groups"]))
            rest = data["template_vertex_positions"]
            joints = data["template_joint_positions"]
            self.source, self.uv, self.faces = render_layout(
                data["triangles"], data["triangle_uvs"], groups
            )
        self.colors = material(groups, len(rest))[self.source]
        self.cranium = anchors(rest)
        region = np.zeros_like(rest)
        for i, part in enumerate(("left_eye", "right_eye"), 2):
            sel = groups[part] > 0.5
            region[sel, :2] = (rest[sel, :2] - joints[i, :2]) / 0.0058
            region[sel, 2] = i - 1
        region[groups["teeth"] > 0.5, 2] = -1
        region[(groups["tongue"] > 0.5) | (groups["gums"] > 0.5), 2] = -2
        region[groups["tongue"] > 0.5, 2] = -3
        oral = region[:, 2] < 0
        region[oral, :2] = rest[oral][:, [0, 2]] * 1000
        self.lip_ids = np.flatnonzero((groups["upper_lip"] + groups["lower_lip"]) > 0.5)
        self.back_ids = np.flatnonzero(
            (rest[:, 2] < -0.044) & (rest[:, 1] > 0.24) & (rest[:, 1] < 0.31)
        )
        self.eye_ids = np.flatnonzero(groups["pupils"] > 0.5)
        eyeballs = np.flatnonzero(groups["eyes"] > 0.5)
        self.eye_balls = eyeballs
        self.eye_weights = np.zeros((2, len(eyeballs)), "f")
        self.eye_axes = np.zeros((4, len(eyeballs)), "f")
        for i, name in enumerate(("left_eye", "right_eye")):
            idx = groups[name][eyeballs] > 0.5
            # Recover each moving eyeball center from its own rigid vertices.
            points = rest[eyeballs[idx]]
            inverse = np.linalg.pinv(np.column_stack((points, np.ones(len(points)))))
            self.eye_weights[i, idx] = np.r_[joints[i + 2], 1.0] @ inverse
            self.eye_axes[2 * i : 2 * i + 2, idx] = inverse[:2]
        self.region = region[self.source]
        self.texture = None
        self.splats = False
        self.avatar = None
        self.lids = self.lash_pass = self.lash_points = None
        self.anchor = np.where((groups["skin"] > 0) & (rest[:, 1] > 0.22) & (rest[:, 2] < 0.075))[0]
        self.vertices = None
        self.age = 0
        self.raw_prediction = None
        self.age_shape = None
        self.pending_timing = self.drawn_timing = None
        self.wire = False
        self.mirror = True
        self.ctx = None
        self.reset()

    def update(self):
        """Qt schedules a repaint. Offscreen callers explicitly draw each pose."""

    def reset(self):
        self.yaw = self.pitch = 0.0
        self.zoom = 1.0
        self.update()

    def initialize_buffers(self, ctx, *, photo_fit=False):
        self.ctx = ctx
        self.bg = ctx.program(vertex_shader=BACKGROUND_VERT, fragment_shader=BACKGROUND_FRAG)
        self.screen = ctx.vertex_array(self.bg, [])
        fragment = HEAD_FRAG
        if photo_fit:
            fragment = fragment.replace("#version 330", "#version 330\n#define PHOTO_FIT", 1)
        self.prog = ctx.program(vertex_shader=HEAD_VERT, fragment_shader=fragment)
        self.pos = ctx.buffer(reserve=self.colors.nbytes, dynamic=True)
        self.norm = ctx.buffer(reserve=self.colors.nbytes, dynamic=True)
        self.mesh = ctx.vertex_array(
            self.prog,
            [
                (self.pos, "3f", "vertex"),
                (self.norm, "3f", "normal"),
                (ctx.buffer(self.source.astype("i")), "1i", "modelIndex"),
                (ctx.buffer(self.colors), "3f", "albedo"),
                (ctx.buffer(self.uv), "2f", "uv"),
                (ctx.buffer(self.region), "3f", "region"),
            ],
            ctx.buffer(self.faces),
        )
        self.gpu_texture = None
        self.gpu_material = None
        self.gpu_response = None
        self.mesh_target = None
        self.hair_mesh = None
        self.gpu_eyes = None
        self.cloud = None
        self.texture_dirty = True
        self.dirty = True

    def set_avatar(self, avatar, splats, rest=None):
        if avatar is not self.avatar:
            self.age_shape = getattr(rest, "age_shape", None)
            self.age = avatar.age if avatar is not None else 0
            self.raw_prediction = None
        self.avatar = avatar
        self.lids = None
        self.lash_points = None
        if avatar is not None:
            self.cranium_rest = rest.vertices[self.cranium] * np.float32([1, -1, -1])
            self.neutral = rest.vertices
            if avatar.refined:
                self.lids = Lids(
                    rest.vertices * np.float32([1, -1, -1]), subtle=avatar.lighting is not None
                )
        self.texture = avatar.surface[0] if avatar else None
        self.splats = splats
        self.texture_dirty = True
        self.update()

    def set_age(self, value):
        if self.avatar is None or value == self.age:
            return
        self.age = int(np.clip(value, -100, 100))
        if self.raw_prediction is not None:
            self.submit(self.raw_prediction, self.pending_timing)

    def submit(self, prediction, timing=None):
        self.raw_prediction = prediction
        self.pending_timing = timing
        self.vertices = None if prediction is None else prediction.vertices
        self.normals = None if prediction is None else prediction.normals
        self.lash_points = None
        if self.vertices is not None and self.lids is not None:
            self.vertices, self.lash_points, self.lash_rotation = self.lids.pose(
                self.vertices, self.age
            )
        if self.vertices is not None and (
            self.age or (self.avatar and self.avatar.response is not None)
        ):
            self.head_rotation = (
                self.lash_rotation
                if self.lids is not None
                else align(self.cranium_rest, self.vertices[self.cranium])[0]
            )
        if self.vertices is not None and self.age:
            if self.age_shape is None:
                self.age_shape = AgeShape(self.neutral * np.float32([1, -1, -1]))
            self.vertices, self.normals = self.age_shape.pose(
                self.vertices, self.normals, self.head_rotation, self.age
            )
        self.dirty = True
        self.update()

    def draw(self, fb, motion=None):
        ctx = self.ctx
        w, h = fb.size
        if not w or not h:
            return
        # Subpixel hair ribbons and lash tips need coverage samples. Keep the
        # Gaussian color and velocity attachments at their native resolution.
        target = fb
        antialias = (
            self.avatar is not None
            and self.vertices is not None
            and not self.splats
            and not self.wire
            and not fb.samples
            and ctx.max_samples >= 4
        )
        if self.mesh_target is not None and (not antialias or self.mesh_target.size != fb.size):
            for attachment in (
                *self.mesh_target.color_attachments,
                self.mesh_target.depth_attachment,
            ):
                attachment.release()
            self.mesh_target.release()
            self.mesh_target = None
        if antialias:
            if self.mesh_target is None:
                self.mesh_target = ctx.simple_framebuffer(fb.size, components=4, samples=4)
            fb = self.mesh_target
        fb.use()
        ctx.viewport = (0, 0, w, h)
        ctx.disable(gl.DEPTH_TEST | gl.CULL_FACE | gl.BLEND)
        ctx.clear()
        self.bg["resolution"].value = w, h
        self.bg["portrait"].value = self.avatar is not None and not self.wire
        self.bg["fadeScale"].value = 0.0
        self.screen.render(gl.TRIANGLES, vertices=3)
        self.drawn_timing = self.pending_timing
        if self.vertices is None:
            return
        if self.dirty:
            self.pos.write(np.take(self.vertices, self.source, axis=0))
            self.norm.write(np.take(self.normals, self.source, axis=0))
            self.center = self.vertices[self.anchor].mean(0) + np.float32([0, 0.024, 0])
            forward = self.vertices[self.eye_ids].mean(0) - self.vertices[self.back_ids].mean(0)
            self.prog["lips"].value = tuple(self.vertices[self.lip_ids].mean(0))
            self.prog["forward"].value = tuple(forward / max(np.linalg.norm(forward), 1e-6))
            eyeballs = self.vertices[self.eye_balls]
            origins = self.eye_weights @ eyeballs
            self.gaze_axes = self.eye_axes @ eyeballs
            self.prog["eyeOrigins"].write(origins.astype("f"))
            if self.lash_points is not None:
                self.prog["lidUp"].value = tuple(self.lash_rotation[:, 1])
                self.prog["lidRight"].value = tuple(self.lash_rotation[:, 0])
                top = self.vertices[self.lids.ids[:, 0, 5:9]].mean(1)
                bottom = self.vertices[self.lids.ids[:, 1, 6:10]].mean(1)
                self.prog["upperEdges"].write(top.astype("f"))
                self.prog["lowerEdges"].write(bottom.astype("f"))
            else:
                self.prog["lidUp"].value = (0, 0, 0)
            self.dirty = False
        if self.texture_dirty:
            if self.lash_pass is not None:
                self.lash_pass.release()
            self.lash_pass = LashPass(ctx, self.lids) if self.lids is not None else None
            if self.hair_mesh is not None:
                self.hair_mesh.release()
                self.hair_mesh = None
            if self.gpu_texture is not None:
                self.gpu_texture.release()
                self.gpu_eyes.release()
                self.gpu_material.release()
                self.gpu_response.release()
            image = self.texture
            if image is None:
                image = np.full((1, 1, 3), 255, dtype="u1")
            self.gpu_texture = ctx.texture((image.shape[1], image.shape[0]), 3, image)
            self.gpu_texture.build_mipmaps()
            self.gpu_texture.repeat_x = self.gpu_texture.repeat_y = False
            material_map = self.avatar.surface[1] if self.avatar else np.zeros((1, 1, 4), "u1")
            self.gpu_material = ctx.texture(material_map.shape[1::-1], 4, material_map)
            self.gpu_material.build_mipmaps()
            self.gpu_material.repeat_x = self.gpu_material.repeat_y = False
            response = self.avatar.response if self.avatar is not None else None
            if response is None:
                response = np.full((3, 1, 1, 4), 128, "u1")
            self.gpu_response = ctx.texture_array(
                (response.shape[2], response.shape[1], 3), 4, response
            )
            self.gpu_response.repeat_x = self.gpu_response.repeat_y = False
            eye_detail = self.avatar.eye_detail if self.avatar else None
            if eye_detail is None:
                eye_detail = np.full((1, 1, 3), 128, "u1")
            self.gpu_eyes = ctx.texture(eye_detail.shape[1::-1], 3, eye_detail)
            self.gpu_eyes.repeat_x = self.gpu_eyes.repeat_y = False
            if self.splats:
                if self.cloud is None:
                    self.cloud = Splats(ctx)
                self.cloud.set_hair(strand_colors(self.avatar.hair, splats=True))
                self.cloud.hair["measuredHair"].value = self.avatar.lighting is not None
                self.cloud.motion.neutral = self.cloud.motion.distances(self.neutral)
            elif self.cloud is not None:
                self.cloud.set_hair([])
            if not self.splats and self.avatar is not None:
                geometry = ribbons(strand_colors(self.avatar.hair), strand_phase(self.avatar.hair))
                if geometry is not None:
                    self.hair_mesh = HairMesh(ctx, geometry)
            self.texture_dirty = False
        self.prog["textured"].value = self.texture is not None
        light = self.avatar.lighting if self.avatar else None
        self.gpu_material.use(4)
        self.gpu_response.use(5)
        if self.splats:
            self.cloud.hair["age"].value = self.age / 100
        for shader in (self.prog, self.cloud.skin) if self.splats else (self.prog,):
            shader["age"].value = self.age / 100
            shader["skinMaterial"].value = 4
            shader["response"].value = 5
            shader["measured"].value = self.avatar is not None and self.avatar.response is not None
            shader["calibrated"].value = light is not None
            if light is not None:
                shader["horizontal"].value = -1.0 if self.mirror else 1.0
                # The skin vertex shader only uses the first twelve light coefficients.
                uniform = shader["room"]
                if len(light) < uniform.array_length:
                    light = np.pad(light, ((0, uniform.array_length - len(light)), (0, 0)))
                uniform.write(np.ascontiguousarray(light[: uniform.array_length]))
        self.prog["splatted"].value = self.splats
        self.prog["eyeDetail"].value = 2
        self.gpu_eyes.use(2)
        self.prog["iris"].value = tuple(self.avatar.iris) if self.avatar else (0.2, 0.27, 0.28)
        self.gpu_texture.use(0)
        sy, cy = math.sin(self.yaw), math.cos(self.yaw)
        sx, cx = math.sin(self.pitch), math.cos(self.pitch)
        view = (
            np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
            @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
            @ np.diag([-1 if self.mirror else 1, -1, -1])
        )
        self.matrix = view.astype("f")
        self.prog["eyeView"].write(self.gaze_axes @ self.matrix[2])
        if self.avatar is not None and self.avatar.response is not None:
            weights = tuple(basis(self.matrix[2] @ self.head_rotation))
            self.prog["angleWeights"].value = weights
            if self.splats:
                self.cloud.skin["angleWeights"].value = weights
        self.prog["view"].write(self.matrix.T.copy())
        self.prog["center"].value = tuple(self.center)
        scale = min(w / 0.30, h / 0.345) * 1.87 * self.zoom
        self.scale = scale / w, scale / h
        self.prog["scale"].value = self.scale
        self.prog["halfResolution"].value = w * 0.5, h * 0.5
        bind_history(self.prog, motion)
        ctx.enable(gl.DEPTH_TEST)
        self.prog["lines"].value = False
        self.mesh.render()
        if self.hair_mesh is not None and not self.wire:
            self.hair_mesh.render(self)
        if self.lash_points is not None and not self.splats and not self.wire:
            self.lash_pass.render(self, fb, motion)
        if self.splats and not self.wire:
            self.cloud.render(
                fb,
                self.vertices,
                self.normals,
                view,
                (scale / w, scale / h),
                self.center,
                self.cranium,
                self.cranium_rest,
                motion,
            )
            if self.lash_points is not None:
                self.lash_pass.render(self, fb, motion)
        if self.avatar is not None and not self.wire:
            # Blend the base of the bust into the same studio backdrop.
            ctx.disable(gl.DEPTH_TEST)
            ctx.enable(gl.BLEND)
            self.bg["fadeScale"].value = 1.10 if self.splats else 1.0
            self.screen.render(gl.TRIANGLES, vertices=3)
            ctx.disable(gl.BLEND)
        if self.wire:
            self.prog["lines"].value = True
            ctx.wireframe = True
            self.mesh.render()
            ctx.wireframe = False
        if fb is not target:
            ctx.copy_framebuffer(target, fb)
            target.use()


class Viewport(QOpenGLWidget, HeadRenderer):
    enhanced = Signal(float)

    def __init__(self):
        super().__init__()
        self.configure()
        self.video = None
        self.dlss = self.native = None
        self.strength = 1.0
        self.inspection = 0
        self.setCursor(Qt.OpenHandCursor)
        self.setToolTip("Drag to orbit · Scroll to zoom · Double-click to reset")

    def initializeGL(self):
        self.initialize_buffers(gl.create_context(require=330))
        self.dlss = self.native = None

    def set_video(self, worker):
        for post in (self.dlss, self.native):
            if post is not None:
                post.reset()
        self.video = worker
        self.update()

    def paintGL(self):
        fb = self.ctx.detect_framebuffer(self.defaultFramebufferObject())
        if self.video is not None and self.splats and not self.wire and self.video.ready:
            if self.video.backend == "dlss5-native":
                if self.native is None:
                    self.native = DlssPass(self.ctx, BACKGROUND_VERT, native=True)
                result = self.native.draw(self, fb, self.video, self.strength, self.inspection)
            else:
                if self.dlss is None:
                    self.dlss = DlssPass(self.ctx, BACKGROUND_VERT)
                result = self.dlss.draw(self, fb, self.video, self.strength)
            if result is not None:
                self.enhanced.emit(result.elapsed_ms)
        else:
            self.draw(fb)

    def mousePressEvent(self, event):
        self.last = event.position()
        self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.LeftButton:
            d = event.position() - self.last
            self.last = event.position()
            self.yaw += 0.009 * d.x()
            self.pitch = max(-1.4, min(1.4, self.pitch + 0.009 * d.y()))
            self.update()

    def mouseReleaseEvent(self, event):
        self.setCursor(Qt.OpenHandCursor)

    def mouseDoubleClickEvent(self, event):
        self.reset()

    def wheelEvent(self, event):
        self.zoom = min(3.0, max(0.55, self.zoom * 1.10 ** (event.angleDelta().y() / 120)))
        self.update()
