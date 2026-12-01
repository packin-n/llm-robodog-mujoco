"""Generate the MiniLab 1.3 object scene (MJCF + meshes + textures).

Owner: Student A — Chen ZiHan (Task 2.iii — scene building)

The scene is a terrain-only MJCF "map" that quadruped_mujoco's compose_scene()
imports next to the robot, exactly like the bundled maps.  Every object is a
static body (no joints), so the map passes MapSpec(strict=True).

Objects are built from procedurally generated, *textured* meshes (a COCO-trained
YOLO does not fire on untextured primitives).  Object poses are written to
objects.yaml, which Task 4 uses ONLY for distance logging / evaluation.

Run:  python robodog/scene/build_scene.py
"""
from pathlib import Path
import math

import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).resolve().parent
ASSETS = HERE / "assets"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"

# ---------------------------------------------------------------- object layout
# Robot spawns at (0, 0) facing +x.  Chairs are in front; ball and stop sign are
# behind/side so that they are NOT initially visible (search behaviour needed).
OBJECTS = [
    # name,            class,         color,    x,     y,    yaw_deg
    ("chair_green",   "chair",       "green",  3.0,   1.1,  200.0),
    ("chair_red",     "chair",       "red",    3.0,  -1.1,  160.0),
    ("chair_blue",    "chair",       "blue",  -0.6,   3.4,  -80.0),
    ("ball_orange",   "sports ball", "orange", -2.6,  1.6,    0.0),
    ("ball_blue",     "sports ball", "blue",   1.2,  -3.2,    0.0),
    ("stop_sign",     "stop sign",   "red",   -2.8,  -1.8,   30.0),
]

PAINT = {
    "green": (40, 150, 55),
    "red": (190, 35, 30),
    "blue": (35, 70, 190),
    "orange": (235, 120, 20),
}


# ---------------------------------------------------------------- OBJ writing
def write_obj(path, verts, uvs, faces):
    """faces: list of triangles, each ((v, vt), (v, vt), (v, vt)), 0-based."""
    with open(path, "w") as f:
        for v in verts:
            f.write("v %.5f %.5f %.5f\n" % tuple(v))
        for t in uvs:
            f.write("vt %.5f %.5f\n" % tuple(t))
        for tri in faces:
            f.write("f " + " ".join("%d/%d" % (a + 1, b + 1) for a, b in tri) + "\n")


def box_mesh(center, half, verts, uvs, faces, uv_scale=1.0):
    """Append an axis-aligned box with per-face UVs to the mesh buffers."""
    cx, cy, cz = center
    hx, hy, hz = half
    # 6 faces: (normal axis, sign)
    for axis in range(3):
        for sign in (-1, 1):
            u_ax, v_ax = [a for a in range(3) if a != axis]
            quad = []
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = [0.0, 0.0, 0.0]
                p[axis] = sign * half[axis]
                p[u_ax] = du * half[u_ax]
                p[v_ax] = dv * half[v_ax]
                quad.append((cx + p[0], cy + p[1], cz + p[2]))
            if sign < 0:
                quad = quad[::-1]
            base_v = len(verts)
            verts.extend(quad)
            su = 2 * half[u_ax] * uv_scale
            sv = 2 * half[v_ax] * uv_scale
            base_t = len(uvs)
            uvs.extend([(0, 0), (su, 0), (su, sv), (0, sv)])
            faces.append(((base_v, base_t), (base_v + 1, base_t + 1), (base_v + 2, base_t + 2)))
            faces.append(((base_v, base_t), (base_v + 2, base_t + 2), (base_v + 3, base_t + 3)))


def chair_parts():
    """Dining-chair geometry in the chair frame (seat front faces +x)."""
    parts = []
    seat_h, seat_w, seat_d, leg = 0.46, 0.46, 0.44, 0.022
    parts.append(((0, 0, seat_h), (seat_d / 2, seat_w / 2, 0.025)))           # seat
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(((sx * (seat_d / 2 - leg), sy * (seat_w / 2 - leg), seat_h / 2),
                          (leg, leg, seat_h / 2)))                             # legs
    back_x = -seat_d / 2 + leg
    for sy in (-1, 1):
        parts.append(((back_x, sy * (seat_w / 2 - leg), seat_h + 0.25), (leg, leg, 0.25)))  # posts
    parts.append(((back_x, 0, seat_h + 0.44), (leg, seat_w / 2, 0.06)))       # top rail
    for sy in (-0.12, 0.0, 0.12):
        parts.append(((back_x, sy, seat_h + 0.2), (0.012, 0.025, 0.18)))       # slats
    parts.append(((0, 0, 0.15), (seat_d / 2 - leg, 0.012, 0.012)))             # stretcher
    return parts


def make_chair_mesh(path):
    verts, uvs, faces = [], [], []
    for c, h in chair_parts():
        box_mesh(c, h, verts, uvs, faces, uv_scale=2.0)
    write_obj(path, verts, uvs, faces)


def make_octagon_mesh(path, radius=0.33, thick=0.02):
    """Octagonal plate in the y-z plane, front face towards +x, UV = sign image."""
    verts, uvs, faces = [], [], []
    ang = [math.pi / 8 + k * math.pi / 4 for k in range(8)]
    ring = [(radius * math.cos(a), radius * math.sin(a)) for a in ang]
    for side, x in ((1, thick / 2), (-1, -thick / 2)):
        base_v = len(verts)
        verts.append((x, 0.0, 0.0))
        verts.extend((x, y, z) for y, z in ring)
        base_t = len(uvs)
        uvs.append((0.5, 0.5))
        # front (+x face): a viewer looking along -x has +y on the right -> u grows with y
        uvs.extend(((0.5 + side * y / (2 * radius)), 0.5 + z / (2 * radius)) for y, z in ring)
        for k in range(8):
            a, b = 1 + k, 1 + (k + 1) % 8
            tri = [(base_v, base_t), (base_v + a, base_t + a), (base_v + b, base_t + b)]
            faces.append(tuple(tri) if side > 0 else (tri[0], tri[2], tri[1]))
    # rim
    for k in range(8):
        a, b = 1 + k, 1 + (k + 1) % 8
        f0, f1, r0, r1 = a, b, 9 + a, 9 + b
        t = len(uvs)
        uvs.extend([(0.02, 0.5), (0.03, 0.5)])
        faces.append(((f0, t), (r0, t), (r1, t + 1)))
        faces.append(((f0, t), (r1, t + 1), (f1, t + 1)))
    write_obj(path, verts, uvs, faces)


def make_uv_sphere(path, radius, n_lat=24, n_lon=48):
    verts, uvs, faces = [], [], []
    for i in range(n_lat + 1):
        th = math.pi * i / n_lat
        for j in range(n_lon + 1):
            ph = 2 * math.pi * j / n_lon
            verts.append((radius * math.sin(th) * math.cos(ph),
                          radius * math.sin(th) * math.sin(ph),
                          radius * math.cos(th)))
            uvs.append((j / n_lon, 1 - i / n_lat))
    w = n_lon + 1
    for i in range(n_lat):
        for j in range(n_lon):
            a, b, c, d = i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j
            if i != 0:
                faces.append(((a, a), (d, d), (b, b)))
            if i != n_lat - 1:
                faces.append(((b, b), (d, d), (c, c)))
    write_obj(path, verts, uvs, faces)


# ---------------------------------------------------------------- textures
def wood_paint_texture(path, rgb, seed):
    """Painted-wood look: base colour + grain streaks + noise (gives YOLO texture)."""
    rng = np.random.default_rng(seed)
    h, w = 256, 256
    y = np.linspace(0, 1, h)[:, None]
    x = np.linspace(0, 1, w)[None, :]
    grain = 0.5 + 0.5 * np.sin(40 * x + 6 * np.sin(8 * y + 3 * x) + rng.uniform(0, 6))
    noise = rng.normal(0, 1, (h, w))
    shade = 0.82 + 0.14 * grain + 0.04 * noise
    img = np.clip(np.array(rgb)[None, None, :] * shade[..., None], 0, 255).astype(np.uint8)
    Image.fromarray(img).save(path)


def stop_texture(path, size=512):
    img = Image.new("RGB", (size, size), (200, 200, 200))
    d = ImageDraw.Draw(img)
    c = size / 2
    def octa(r):
        return [(c + r * math.cos(math.pi / 8 + k * math.pi / 4),
                 c - r * math.sin(math.pi / 8 + k * math.pi / 4)) for k in range(8)]
    d.polygon(octa(size * 0.5), fill=(245, 245, 245))
    d.polygon(octa(size * 0.46), fill=(200, 16, 26))
    font = ImageFont.truetype(FONT, int(size * 0.26))
    bbox = d.textbbox((0, 0), "STOP", font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    d.text((c - tw / 2 - bbox[0], c - th / 2 - bbox[1]), "STOP", font=font, fill=(250, 250, 250))
    img.save(path)


def ball_texture(path, rgb, seed):
    """Basketball-like seams on a coloured leather texture."""
    rng = np.random.default_rng(seed)
    w, h = 1024, 512
    base = np.array(rgb, dtype=np.float32)
    noise = rng.normal(0, 1, (h, w)).astype(np.float32)
    img = np.clip(base[None, None, :] * (0.9 + 0.06 * noise[..., None]), 0, 255).astype(np.uint8)
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    lw = 7
    d.line([(0, h / 2), (w, h / 2)], fill=(20, 20, 20), width=lw)                 # equator
    for xx in (0, w / 4, w / 2, 3 * w / 4, w - 1):
        d.line([(xx, 0), (xx, h)], fill=(20, 20, 20), width=lw)                  # meridians
    pts1 = [(u, h / 2 + 0.33 * h * math.sin(2 * math.pi * u / w * 2)) for u in range(0, w, 4)]
    d.line(pts1, fill=(20, 20, 20), width=lw)
    im = im.filter(ImageFilter.GaussianBlur(0.8))
    im.save(path)


def floor_texture(path):
    rng = np.random.default_rng(7)
    n = 512
    tiles = 8
    img = np.zeros((n, n, 3), np.float32)
    ts = n // tiles
    for i in range(tiles):
        for j in range(tiles):
            v = 150 + rng.uniform(-8, 8)
            img[i * ts:(i + 1) * ts, j * ts:(j + 1) * ts] = (v, v * 0.97, v * 0.92)
    img += rng.normal(0, 4, img.shape)
    img[::ts, :] = 110
    img[:, ::ts] = 110
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)


def wall_texture(path):
    rng = np.random.default_rng(3)
    img = 205 + rng.normal(0, 3, (256, 256, 3))
    img[..., 2] += 8
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(path)


# ---------------------------------------------------------------- MJCF
def quat_z(yaw_deg):
    a = math.radians(yaw_deg) / 2
    return "%.6f 0 0 %.6f" % (math.cos(a), math.sin(a))


def asset_block():
    """Shared <asset> entries for every generated map."""
    asset = [
        '<texture type="skybox" builtin="gradient" rgb1="0.75 0.82 0.9" rgb2="0.35 0.4 0.5" width="512" height="3072"/>',
        '<texture name="floor" type="2d" file="assets/floor.png"/>',
        '<material name="floor" texture="floor" texrepeat="6 6" texuniform="true"/>',
        '<texture name="wall" type="2d" file="assets/wall.png"/>',
        '<material name="wall" texture="wall" texrepeat="4 2" texuniform="true"/>',
        '<mesh name="chair" file="assets/chair.obj"/>',
        '<mesh name="stop_plate" file="assets/stop_plate.obj"/>',
        '<mesh name="ball" file="assets/ball.obj"/>',
        '<texture name="stop" type="2d" file="assets/stop.png"/>',
        '<material name="stop" texture="stop"/>',
        '<material name="pole" rgba="0.55 0.55 0.58 1" specular="0.4"/>',
    ]
    for color in PAINT:
        asset.append(f'<texture name="paint_{color}" type="2d" file="assets/paint_{color}.png"/>')
        asset.append(f'<material name="paint_{color}" texture="paint_{color}" specular="0.15"/>')
        asset.append(f'<texture name="ball_{color}" type="2d" file="assets/ball_{color}.png"/>')
        asset.append(f'<material name="ball_{color}" texture="ball_{color}" specular="0.2"/>')
    return asset


def object_body(name, cls, color, x, y, yaw, z0=0.0):
    """One MJCF <body> for a scene object + its ground-truth record.

    z0 raises the object onto a support surface (a stair landing on the bonus map);
    it is part of the SCENE, never visible to the controller.
    """
    q = quat_z(yaw)
    if cls == "chair":
        geoms = [f'<geom type="mesh" mesh="chair" material="paint_{color}" contype="0" conaffinity="0"/>']
        for c, h in chair_parts():   # collision boxes mirror the visual parts
            geoms.append('<geom type="box" pos="%g %g %g" size="%g %g %g" group="3" rgba="0 0 0 0"/>'
                         % (*c, *h))
        z = 0.0
    elif cls == "sports ball":
        geoms = [f'<geom type="mesh" mesh="ball" material="ball_{color}" contype="0" conaffinity="0"/>',
                 '<geom type="sphere" size="0.14" group="3" rgba="0 0 0 0"/>']
        z = 0.14
    elif cls == "stop sign":
        geoms = ['<geom type="cylinder" pos="0 0 0.36" size="0.025 0.36" material="pole"/>',
                 '<geom type="mesh" mesh="stop_plate" pos="0.03 0 0.74" material="stop" contype="0" conaffinity="0"/>',
                 '<geom type="box" pos="0.03 0 0.74" size="0.01 0.26 0.26" group="3" rgba="0 0 0 0"/>']
        z = 0.0
    else:
        raise ValueError(cls)
    body = (f'<body name="{name}" pos="{x} {y} {z + z0}" quat="{q}">\n      '
            + "\n      ".join(geoms) + "\n    </body>")
    rec = {"name": name, "class": cls, "color": color,
           "position": [x, y], "yaw_deg": yaw, "support_z": round(z0, 3)}
    return body, rec


def build():
    ASSETS.mkdir(parents=True, exist_ok=True)
    make_chair_mesh(ASSETS / "chair.obj")
    make_octagon_mesh(ASSETS / "stop_plate.obj", radius=0.26)
    make_uv_sphere(ASSETS / "ball.obj", 0.14)
    stop_texture(ASSETS / "stop.png")
    floor_texture(ASSETS / "floor.png")
    wall_texture(ASSETS / "wall.png")
    for k, (color, rgb) in enumerate(PAINT.items()):
        wood_paint_texture(ASSETS / f"paint_{color}.png", rgb, seed=k)
        ball_texture(ASSETS / f"ball_{color}.png", rgb, seed=10 + k)

    asset = asset_block()

    world = [
        '<light pos="0 0 6" dir="0 0 -1" directional="true" diffuse="0.55 0.55 0.55" ambient="0.35 0.35 0.35"/>',
        '<light pos="3 3 4" dir="-0.5 -0.5 -1" diffuse="0.3 0.3 0.3"/>',
        '<geom name="floor" type="plane" size="6 6 0.05" material="floor"/>',
    ]
    # low perimeter walls (6 m half-extent room)
    for x, y, sx, sy in ((6, 0, 0.05, 6), (-6, 0, 0.05, 6), (0, 6, 6, 0.05), (0, -6, 6, 0.05)):
        world.append(f'<geom type="box" pos="{x} {y} 0.6" size="{sx} {sy} 0.6" material="wall"/>')

    records = []
    for name, cls, color, x, y, yaw in OBJECTS:
        body, rec = object_body(name, cls, color, x, y, yaw)
        world.append(body)
        records.append(rec)

    xml = ("<mujoco model=\"minilab_lab_scene\">\n"
           "  <!-- Generated by build_scene.py (Student A). Terrain-only map for compose_scene. -->\n"
           "  <compiler meshdir=\".\" texturedir=\".\"/>\n"
           "  <visual><headlight diffuse=\"0.5 0.5 0.5\" ambient=\"0.35 0.35 0.35\"/></visual>\n"
           "  <asset>\n    " + "\n    ".join(asset) + "\n  </asset>\n"
           "  <worldbody>\n    " + "\n    ".join(world) + "\n  </worldbody>\n</mujoco>\n")
    (HERE / "lab_scene.xml").write_text(xml)
    cfg = {
        "scene_file": "robodog/scene/lab_scene.xml",
        "robot_spawn": {"position": [0.0, 0.0, 0.42], "yaw_deg": 0.0},
        "note": "Ground-truth poses: used ONLY for distance logging/evaluation, never for control.",
        "objects": records,
    }
    (HERE / "objects.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("wrote", HERE / "lab_scene.xml", "and objects.yaml with", len(records), "objects")


# ---------------------------------------------------------------- bonus: stairs map
# A rough-terrain map that also carries objects, so Task 4 search-and-approach can be
# run on non-flat ground (bonus).  Geometry is generated here (rather than reusing the
# bundled stairs.xml) so the landing heights are known exactly and the objects can be
# placed ON the landing.
STAIR_X0 = 1.5          # first riser
STAIR_RISE = 0.06       # per step
STAIR_TREAD = 0.32
STAIR_N = 6
STAIR_HALF_W = 0.85
LANDING_LEN = 1.30
LANDING_Z = STAIR_RISE * STAIR_N                       # 0.36 m
LANDING_X0 = STAIR_X0 + STAIR_TREAD * STAIR_N          # 3.42
LANDING_CX = LANDING_X0 + LANDING_LEN / 2              # 4.07
DOWN_X0 = LANDING_X0 + LANDING_LEN                     # 4.72

# name, class, colour, x, y, yaw, support height (0 = floor, LANDING_Z = on the landing)
STAIRS_OBJECTS = [
    # ON the landing (reaching it requires the climb). The stop sign is used here
    # rather than a chair: tools/verify_detection.py --map lab_stairs showed that a
    # chair 0.36 m above the camera, seen from below at close range, is outside
    # YOLO's viewpoint distribution (2/9 views; at 1.2 m it reported "airplane"),
    # while the stop sign scored 7/9 - and its range model is already the pinhole
    # size model, which never assumed a ground plane.
    ("stop_sign",   "stop sign",   "red",    LANDING_CX,  0.00, 180.0, LANDING_Z),
    # On the flat ground past the descending flight: the dog must go up and over.
    ("chair_green", "chair",       "green",  6.90,       -0.70, 150.0, 0.0),
    ("ball_orange", "sports ball", "orange", 6.90,        0.60,   0.0, 0.0),
    ("chair_red",   "chair",       "red",    8.40,       -0.20, 180.0, 0.0),
]


def stair_geoms():
    """Solid box steps: up STAIR_N, a landing, then down STAIR_N."""
    g = []
    for i in range(STAIR_N):                       # up
        top = STAIR_RISE * (i + 1)
        cx = STAIR_X0 + STAIR_TREAD * i + STAIR_TREAD / 2
        g.append('<geom type="box" pos="%.3f 0 %.3f" size="%.3f %.2f %.3f" material="wall"/>'
                 % (cx, top / 2, STAIR_TREAD / 2, STAIR_HALF_W, top / 2))
    g.append('<geom type="box" pos="%.3f 0 %.3f" size="%.3f %.2f %.3f" material="wall"/>'
             % (LANDING_CX, LANDING_Z / 2, LANDING_LEN / 2, STAIR_HALF_W, LANDING_Z / 2))
    for j in range(STAIR_N - 1):                   # down (the last tread IS the floor,
        top = LANDING_Z - STAIR_RISE * (j + 1)     # so a zero-height box is never emitted)
        cx = DOWN_X0 + STAIR_TREAD * j + STAIR_TREAD / 2
        g.append('<geom type="box" pos="%.3f 0 %.3f" size="%.3f %.2f %.3f" material="wall"/>'
                 % (cx, top / 2, STAIR_TREAD / 2, STAIR_HALF_W, top / 2))
    return g


def build_stairs():
    """Write stairs_scene.xml + objects_stairs.yaml (assets must already exist)."""
    world = [
        '<light pos="0 0 6" dir="0 0 -1" directional="true" diffuse="0.55 0.55 0.55" ambient="0.35 0.35 0.35"/>',
        '<light pos="3 3 4" dir="-0.5 -0.5 -1" diffuse="0.3 0.3 0.3"/>',
        '<geom name="floor" type="plane" size="12 8 0.05" material="floor"/>',
    ]
    for x, y, sx, sy in ((12, 0, 0.05, 8), (-3, 0, 0.05, 8), (0, 8, 12, 0.05), (0, -8, 12, 0.05)):
        world.append(f'<geom type="box" pos="{x} {y} 0.6" size="{sx} {sy} 0.6" material="wall"/>')
    world += stair_geoms()

    records = []
    for name, cls, color, x, y, yaw, z0 in STAIRS_OBJECTS:
        body, rec = object_body(name, cls, color, x, y, yaw, z0=z0)
        world.append(body)
        records.append(rec)

    xml = ("<mujoco model=\"minilab_stairs_scene\">\n"
           "  <!-- Generated by build_scene.py (Student A, bonus). Stairs + objects, terrain-only. -->\n"
           "  <compiler meshdir=\".\" texturedir=\".\"/>\n"
           "  <visual><headlight diffuse=\"0.5 0.5 0.5\" ambient=\"0.35 0.35 0.35\"/></visual>\n"
           "  <asset>\n    " + "\n    ".join(asset_block()) + "\n  </asset>\n"
           "  <worldbody>\n    " + "\n    ".join(world) + "\n  </worldbody>\n</mujoco>\n")
    (HERE / "stairs_scene.xml").write_text(xml)
    cfg = {
        "scene_file": "robodog/scene/stairs_scene.xml",
        "robot_spawn": {"position": [0.0, 0.0, 0.42], "yaw_deg": 0.0},
        "note": ("Bonus rough-terrain map. Ground-truth poses (and support_z) are used ONLY for "
                 "distance logging/evaluation, never for control."),
        "stairs": {"rise": STAIR_RISE, "tread": STAIR_TREAD, "n_up": STAIR_N,
                   "landing_z": LANDING_Z, "landing_x": [LANDING_X0, LANDING_X0 + LANDING_LEN]},
        "objects": records,
    }
    (HERE / "objects_stairs.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    print("wrote", HERE / "stairs_scene.xml", "and objects_stairs.yaml with",
          len(records), "objects (landing z = %.2f m)" % LANDING_Z)


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "lab"):
        build()
    if which in ("all", "stairs"):
        build_stairs()
