"""Interactive MuJoCo 4.0 physics simulator for the AI Barista station.

Connects to `rua serve --profile configs/sim_soft_gripper.toml` over `PlantConnection`
(`arm.plant.sock`), models physical grasping of:
  1) Upright Lipton yellow tea bag in Slot 1,
  2) Upright folded & stapled Kopi coffee bag in Slot 2,
  3) 70ml dark-grey flat-handled milk scoop on a white 5.5 cm riser box,
and renders the horizontal `side_level_cam` (with Royal-Blue backdrop behind the clear cup)
directly into `LiquidAnalyzer` (`vision.py`) + optional 3D MuJoCo viewer & Web HUD!
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import mujoco
import numpy as np

from hebbian_rua.simulator import PlantConnection, PlantDisconnected, SimState
from hackathon.vision import CupROI, LiquidAnalyzer, LiquidReading

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
URDF_DIR = (
    PROJECT_ROOT
    / ".venv"
    / "share"
    / "hebbian-rua"
    / "robots"
    / "so101"
)
URDF_PATH = URDF_DIR / "robot-soft-gripper-camera.urdf"
SOFT_GRIPPER_PROFILE = PROJECT_ROOT / "configs" / "sim_soft_gripper.toml"

ARM_JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
]
ALL_JOINT_NAMES = [*ARM_JOINT_NAMES, "gripper"]
# Stay strictly inside stock URDF joint limits (shoulder_lift >= -1.745 rad)!
INITIAL_ARM_JOINTS = [0.0, -1.50, 1.50, 1.20, -1.55]

CUP_POS = (0.295, 0.095, 0.0)
CUP_HEIGHT = 0.075
CUP_RADIUS_TOP = 0.0345
CUP_RADIUS_BOT = 0.0250
CUP_RADIUS = 0.0310


def _add_showcase_environment(spec: mujoco.MjSpec) -> None:
    """Skybox, studio floor, table material and render quality (visual only, no physics contacts).

    Colours are kept away from the neon-green / magenta sticker hues and the royal-blue backdrop
    so wrist-camera sticker detection and the side-camera liquid analyzer are unaffected.
    """
    # URDF import defaults to discardvisual=True, which silently drops contype=0 decor geoms and
    # their materials/textures. All arm meshes already use contype=4, so this only keeps the decor.
    spec.compiler.discardvisual = False
    spec.visual.quality.shadowsize = 8192
    spec.visual.quality.offsamples = 8
    spec.visual.headlight.ambient = [0.28, 0.28, 0.28]
    spec.visual.headlight.diffuse = [0.35, 0.35, 0.35]
    spec.visual.headlight.specular = [0.05, 0.05, 0.05]
    spec.visual.rgba.haze = [0.62, 0.66, 0.72, 1.0]
    spec.visual.map.haze = 0.4
    spec.stat.extent = 1.0

    spec.add_texture(
        name="studio_sky",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.70, 0.74, 0.80],
        rgb2=[0.10, 0.11, 0.14],
        width=512,
        height=3072,
    )
    spec.add_texture(
        name="studio_floor_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
        rgb1=[0.30, 0.31, 0.33],
        rgb2=[0.25, 0.26, 0.28],
        width=512,
        height=512,
    )
    spec.add_texture(
        name="table_tex",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
        mark=mujoco.mjtMark.mjMARK_RANDOM,
        random=0.02,
        rgb1=[0.86, 0.84, 0.80],
        rgb2=[0.80, 0.78, 0.74],
        markrgb=[0.78, 0.76, 0.72],
        width=512,
        height=512,
    )
    floor_mat = spec.add_material(name="studio_floor_mat", texrepeat=[6.0, 6.0], reflectance=0.15)
    floor_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "studio_floor_tex"
    table_mat = spec.add_material(name="table_mat", texrepeat=[3.0, 3.0], specular=0.25, shininess=0.3)
    table_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "table_tex"

    floor = spec.worldbody.add_geom(
        name="studio_floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[3.0, 3.0, 0.05],
        pos=[0.25, 0.0, -0.75],
        material="studio_floor_mat",
    )
    floor.contype = 0
    floor.conaffinity = 0
    # Table legs so the tabletop doesn't float above the studio floor.
    for i, (lx, ly) in enumerate([(-0.17, -0.42), (-0.17, 0.42), (0.67, -0.42), (0.67, 0.42)]):
        leg = spec.worldbody.add_geom(
            name=f"table_leg_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.02, 0.02, 0.355],
            pos=[lx, ly, -0.395],
            rgba=[0.20, 0.20, 0.22, 1.0],
        )
        leg.contype = 0
        leg.conaffinity = 0


def build_barista_mjspec() -> mujoco.MjSpec:
    """Compose SO-101 soft-gripper URDF + tray, riser, 70ml grey scoop, tea/coffee bags, clear cup & cameras."""
    spec = mujoco.MjSpec.from_file(str(URDF_PATH))
    spec.compiler.meshdir = str(URDF_DIR)
    spec.option.timestep = 0.002
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 5.0

    # Visual quality & lighting for clear cup + blue backdrop rendering
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720

    # Put internal CAD arm meshes on collision bit 4 (conaffinity=0 -> zero physics contacts,
    # while remaining visible in MuJoCo's URDF renderer which culls contype=0 geoms!).
    for geom in spec.geoms:
        geom.contype = 4
        geom.conaffinity = 0
        geom.group = 0

    gripper_body = spec.body("gripper_link")
    moving_jaw_body = spec.body("moving_jaw_so101_v1_link")

    # Invisible distal finger collision & proximity sensors tucked strictly INSIDE the real STL
    # soft-gripper fingers (`fixed_finger.stl` & `moving_finger.stl`) so no extra debug blocks protrude!
    fixed_pad = gripper_body.add_geom(
        name="tpu_fixed_pad",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.0080, 0.0105, 0.0120],
        pos=[-0.0120, 0.0009, -0.0920],
        rgba=[0.18, 0.18, 0.20, 0.0],
    )
    fixed_pad.contype = 8
    fixed_pad.conaffinity = 0
    fixed_pad.group = 3

    moving_pad = moving_jaw_body.add_geom(
        name="tpu_moving_pad",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.0080, 0.0120, 0.0105],
        pos=[-0.0080, -0.0560, 0.0180],
        rgba=[0.18, 0.18, 0.20, 0.0],
    )
    moving_pad.contype = 8
    moving_pad.conaffinity = 0
    moving_pad.group = 3

    # Wrist camera mounted at `wrist_camera_board_joint` on `gripper_link`!
    # At `wrist_roll = -87°` (vertical jaws), this sits at Z~190mm on TOP of the wrist looking straight
    # down between the two fingers (+X right, +Y forward-up along radial axis).
    gripper_body.add_camera(
        name="wrist_cam",
        pos=[0.0027, 0.0714, 0.0022],
        xyaxes=[0.99972, -0.01067, -0.02095, 0.0, 0.8911, -0.45381],
        fovy=58.0,
    )

    # Add position servos for all 6 joints
    for jname in ALL_JOINT_NAMES:
        act = spec.add_actuator(name=f"act_{jname}", target=jname)
        act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        act.dyntype = mujoco.mjtDyn.mjDYN_NONE
        act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        kp = 180.0 if jname != "gripper" else 32.0
        kv = 14.0 if jname != "gripper" else 3.0
        act.gainprm[0] = kp
        act.biasprm[1] = -kp
        act.biasprm[2] = -kv

    wb = spec.worldbody
    _add_showcase_environment(spec)
    key = wb.add_light(pos=[0.35, 0.0, 0.85], dir=[0.0, 0.0, -1.0], diffuse=[0.80, 0.80, 0.80])
    key.castshadow = True
    fill = wb.add_light(pos=[0.70, 0.065, 0.25], dir=[-1.0, 0.0, -0.2], diffuse=[0.85, 0.85, 0.85])
    fill.castshadow = False  # low grazing light: its long hard shadows dominated the whole table

    # Tabletop (Z = 0)
    table = wb.add_geom(
        name="tabletop",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.45, 0.45, 0.02],
        pos=[0.25, 0.0, -0.02],
        rgba=[0.86, 0.84, 0.80, 1.0],
        material="table_mat",
    )
    table.contype = 1
    table.conaffinity = 1

    # 1. Riser box (62mm tall) under the 70ml grey scoop at (X=0.376, Y=-0.050)
    #    Modeled as a mocap body so tests (or Ctrl-drag in MuJoCo viewer!) can perturb its position!
    riser_body = wb.add_body(
        name="scoop_riser_body", pos=[0.376, -0.050, 0.0], mocap=True
    )
    riser = riser_body.add_geom(
        name="scoop_riser",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.036, 0.036, 0.031],
        pos=[0.0, 0.0, 0.031],
        rgba=[0.95, 0.95, 0.94, 1.0],  # white, like the on-site riser
    )
    riser.contype = 1
    riser.conaffinity = 1

    # 2. 70ml Dark-Grey Flat-Handled Scoop (exact measured dims: top Ø56mm, bot Ø40mm, H=44mm; handle 48x18x4mm)
    scoop_yaw = math.atan2(-0.050, 0.376 - 0.0388)
    scoop = wb.add_body(
        name="grey_70ml_scoop",
        pos=[0.376, -0.050, 0.063],
        quat=[math.cos(scoop_yaw * 0.5), 0.0, 0.0, math.sin(scoop_yaw * 0.5)],
    )
    scoop.add_freejoint(name="scoop_free")
    bowl_bot = scoop.add_geom(
        name="scoop_bottom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.020, 0.0025, 0.0],
        pos=[0.0, 0.0, 0.0025],
        rgba=[0.26, 0.28, 0.30, 1.0],
        mass=0.020,
    )
    bowl_bot.contype = 1
    bowl_bot.conaffinity = 1
    for idx, (dx, dy, sx, sy) in enumerate(
        [
            (0.025, 0.0, 0.002, 0.022),
            (-0.025, 0.0, 0.002, 0.022),
            (0.0, 0.025, 0.022, 0.002),
            (0.0, -0.025, 0.022, 0.002),
        ]
    ):
        w = scoop.add_geom(
            name=f"scoop_wall_{idx}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[sx, sy, 0.022],
            pos=[dx, dy, 0.022],
            rgba=[0.28, 0.30, 0.32, 1.0],
            mass=0.004,
        )
        w.contype = 1
        w.conaffinity = 1
    milk_in_scoop = scoop.add_geom(
        name="scoop_milk_vis",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.022, 0.014, 0.0],
        pos=[0.0, 0.0, 0.018],
        rgba=[0.97, 0.97, 0.95, 1.0],
        mass=0.025,
    )
    milk_in_scoop.contype = 4
    milk_in_scoop.conaffinity = 0
    # Flat handle: 48mm long (-0.026 to -0.074 from bowl center -> midpoint -0.050), 18mm wide, 4mm (+foam -> 6mm) thick, near top rim (Z=+0.039 -> world Z=0.098m)
    handle = scoop.add_geom(
        name="scoop_flat_handle",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.024, 0.009, 0.003],
        pos=[-0.050, 0.0, 0.039],
        rgba=[0.22, 0.24, 0.26, 1.0],
        mass=0.008,
    )
    handle.contype = 1
    handle.conaffinity = 3
    handle.condim = 4
    handle.friction = [2.6, 0.10, 0.03]
    # Orange sticky-tab strip on top of the flat scoop handle for wrist-camera Eye-in-Hand centering.
    # Orange, not green: the coffee bag is green and both are in view on the wide bag scan.
    # The on-hand tab is OpenCV hue ~20 (photo, white-balanced). The sim's two lights over-expose bright
    # colors and clip orange to yellow, so this RGBA is darker: it renders at hue ~19 in the wrist camera.
    handle_sticker = scoop.add_geom(
        name="scoop_handle_sticker",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.013, 0.0055, 0.0005],
        pos=[-0.0535, 0.0, 0.0424],
        rgba=[0.62, 0.46, 0.18, 1.0],
        mass=1e-5,
    )
    handle_sticker.contype = 4
    handle_sticker.conaffinity = 0

    # 3. White Slotted Display Boxes (Middle = Coffee 35x75x18mm [GREEN sticker], Right = Tea 40x60x8mm [MAGENTA sticker])
    slot_specs = [
        # (name, x_slot, y_slot, half_w, half_thick, total_h, pouch_rgba, tab_rgba, sticker_rgba, sticker_local_xy)
        (
            "coffee_bag",
            0.305,
            -0.125,
            0.0175,
            0.0090,
            0.075,
            [0.46, 0.35, 0.26, 1.0],
            [0.38, 0.28, 0.20, 1.0],
            [0.10, 0.94, 0.18, 1.0],
            (-0.0038, 0.0044),
        ),
        (
            "tea_bag",
            0.285,
            -0.180,
            0.0200,
            0.0040,
            0.068,
            [0.92, 0.88, 0.80, 1.0],
            [0.82, 0.12, 0.14, 1.0],
            [0.94, 0.14, 0.78, 1.0],
            (-0.0040, 0.0014),
        ),
    ]
    for (
        bname,
        x_slot,
        y_slot,
        half_w,
        half_t,
        bag_h,
        pouch_rgba,
        tab_rgba,
        sticker_rgba,
        st_xy,
    ) in slot_specs:
        yaw_rad = math.atan2(y_slot, x_slot - 0.0388)
        qw = math.cos(yaw_rad * 0.5)
        qz = math.sin(yaw_rad * 0.5)
        slot_holder = wb.add_body(
            name=f"{bname}_holder",
            pos=[x_slot, y_slot, 0.0],
            quat=[qw, 0.0, 0.0, qz],
            mocap=True,
        )
        # White low-wall slotted box base (32mm tall inner support so bag top sits at Z=95..105mm)
        ped = slot_holder.add_geom(
            name=f"{bname}_pedestal",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.032, 0.026, 0.018],
            pos=[0.0, 0.0, 0.018],
            rgba=[0.95, 0.95, 0.96, 1.0],
        )
        ped.contype = 1
        ped.conaffinity = 1
        rail_gap = half_t + 0.003
        for side_i, dy_rail in enumerate((-rail_gap, rail_gap)):
            rail = slot_holder.add_geom(
                name=f"{bname}_rail_{side_i}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.028, 0.002, 0.009],
                pos=[0.0, dy_rail, 0.045],
                rgba=[0.90, 0.90, 0.92, 1.0],
            )
            rail.contype = 1
            rail.conaffinity = 1

        bag = wb.add_body(
            name=bname, pos=[x_slot, y_slot, 0.037], quat=[qw, 0.0, 0.0, qz]
        )
        bag.add_freejoint(name=f"{bname}_free")
        lower_h = bag_h * 0.60
        upper_h = bag_h * 0.40
        pouch = bag.add_geom(
            name=f"{bname}_pouch",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[half_w, half_t, lower_h * 0.5],
            pos=[0.0, 0.0, lower_h * 0.5],
            rgba=pouch_rgba,
            mass=0.006,
        )
        pouch.contype = 1
        pouch.conaffinity = 1
        tab = bag.add_geom(
            name=f"{bname}_grip_tab",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[half_w * 0.9, half_t, upper_h * 0.5],
            pos=[0.0, 0.0, lower_h + upper_h * 0.5],
            rgba=tab_rgba,
            mass=0.003,
        )
        tab.contype = 1
        tab.conaffinity = 3
        tab.condim = 4
        tab.friction = [2.6, 0.10, 0.03]
        bag_sticker = bag.add_geom(
            name=f"{bname}_sticker",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.0075, 0.0006, 0.0],
            pos=[st_xy[0], st_xy[1], bag_h + 0.0006],
            rgba=sticker_rgba,
            mass=1e-5,
        )
        bag_sticker.contype = 4
        bag_sticker.conaffinity = 0

    # 4. Clear Disposable Cup (exact measured dims: top Ø69mm, bot Ø50mm, H=75mm) at (X=0.295, Y=+0.095)
    #    Modeled as a movable free body (105g with water) with 16 physical perimeter wall staves
    #    so any finger/bag collision with the cup rim physically bumps or tips the cup!
    cx, cy, _ = CUP_POS
    ray_angle = math.radians(30.0)
    card_yaw = -ray_angle
    blue_card_body = wb.add_body(
        name="royal_blue_card_body",
        pos=[cx - 0.062 * math.cos(ray_angle), cy + 0.062 * math.sin(ray_angle), 0.0],
        quat=[math.cos(card_yaw * 0.5), 0.0, 0.0, math.sin(card_yaw * 0.5)],
    )
    blue_card = blue_card_body.add_geom(
        name="royal_blue_backdrop",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.002, 0.058, 0.062],
        pos=[0.0, 0.0, 0.062],
        rgba=[0.04, 0.28, 0.88, 1.0],
    )
    blue_card.contype = 1
    blue_card.conaffinity = 9

    cup_body = wb.add_body(name="clear_cup_body", pos=[cx, cy, 0.001])
    cup_body.add_freejoint(name="clear_cup_free")
    # Coaster zone guide tape on tray (Ø11cm ring showing the valid camera sightline zone)
    coaster_ring = wb.add_geom(
        name="cup_coaster_zone",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.055, 0.0004, 0.0],
        pos=[cx, cy, 0.0004],
        rgba=[0.15, 0.72, 0.85, 0.35],
    )
    coaster_ring.contype = 4
    coaster_ring.conaffinity = 0
    # Neon-green base strip sticker on the camera-facing lower rim of the cup for automatic CupROI tracking!
    cup_sticker_yaw = -ray_angle
    cup_sticker = cup_body.add_geom(
        name="cup_base_sticker",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.0018, 0.014, 0.0030],
        pos=[0.028 * math.cos(ray_angle), -0.028 * math.sin(ray_angle), 0.011],
        quat=[math.cos(cup_sticker_yaw * 0.5), 0.0, 0.0, math.sin(cup_sticker_yaw * 0.5)],
        rgba=[0.10, 0.94, 0.18, 1.0],
        mass=1e-5,
    )
    cup_sticker.contype = 4
    cup_sticker.conaffinity = 0
    cup_base = cup_body.add_geom(
        name="clear_cup_base",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[CUP_RADIUS_BOT, 0.003, 0.0],
        pos=[0.0, 0.0, 0.003],
        rgba=[0.85, 0.90, 0.95, 1.0],
        mass=0.095,
    )
    cup_base.contype = 1
    cup_base.conaffinity = 1
    cup_base.friction = [0.9, 0.05, 0.02]

    # 16 physical wall staves around the Ø69mm rim (invisible to side_level_cam color scan via alpha=0 / group,
    # except the two side outline posts, while 100% active for physical collision contype=1!)
    n_staves = 16
    r_mid = 0.5 * (CUP_RADIUS_BOT + CUP_RADIUS_TOP)
    tilt_wall = math.atan2(CUP_RADIUS_TOP - CUP_RADIUS_BOT, CUP_HEIGHT)
    stave_half_w = math.pi * r_mid / n_staves
    for k in range(n_staves):
        ang = 2.0 * math.pi * k / n_staves
        # Compose yaw `ang` then outward flare `-tilt_wall` around tangential Y
        q_yaw = np.array([math.cos(ang * 0.5), 0.0, 0.0, math.sin(ang * 0.5)])
        q_flare = np.array([math.cos(tilt_wall * 0.5), 0.0, math.sin(tilt_wall * 0.5), 0.0])
        q_stave = np.zeros(4)
        mujoco.mju_mulQuat(q_stave, q_yaw, q_flare)
        stave = cup_body.add_geom(
            name=f"cup_wall_stave_{k}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.0012, stave_half_w, CUP_HEIGHT * 0.5],
            pos=[r_mid * math.cos(ang), r_mid * math.sin(ang), CUP_HEIGHT * 0.5],
            quat=q_stave.tolist(),
            rgba=[0.9, 0.95, 1.0, 0.0],
            mass=0.0006,
        )
        stave.contype = 1
        stave.conaffinity = 9
        stave.group = 3  # hidden visually so blue backdrop stays pure, active in collision!

    diag_perp = (math.sin(ray_angle), math.cos(ray_angle))
    for side_idx, sgn in enumerate((-1.0, 1.0)):
        post = cup_body.add_geom(
            name=f"clear_cup_edge_vis_{side_idx}",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.0014, CUP_HEIGHT * 0.5, 0.0],
            pos=[
                sgn * CUP_RADIUS_TOP * diag_perp[0],
                sgn * CUP_RADIUS_TOP * diag_perp[1],
                CUP_HEIGHT * 0.5,
            ],
            rgba=[0.88, 0.92, 0.96, 0.85],
            mass=1e-5,
        )
        post.contype = 4
        post.conaffinity = 0

    # Used-bag Discard Dish (wide open shallow dish at X=0.235, Y=-0.105 so wet bags never jam re-entering narrow slots!)
    discard_dish = wb.add_geom(
        name="used_bag_dish",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.042, 0.004, 0.0],
        pos=[0.225, -0.115, 0.004],
        rgba=[0.75, 0.78, 0.82, 1.0],
    )
    discard_dish.contype = 1
    discard_dish.conaffinity = 1

    # Start water at 50% height (37.5mm in the 75mm cup = ~90ml water) so dipped bags submerge deeply while fingers stay safely above 75mm rim!
    init_h = CUP_HEIGHT * 0.50
    liq = cup_body.add_geom(
        name="cup_liquid_geom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[CUP_RADIUS - 0.003, init_h * 0.5, 0.0],
        pos=[0.0, 0.0, 0.004 + init_h * 0.5],
        rgba=[0.62, 0.42, 0.24, 1.0],
        mass=1e-5,
    )
    liq.contype = 4
    liq.conaffinity = 0

    stream = wb.add_geom(
        name="milk_stream_vis",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[0.003, 0.038, 0.0],
        pos=[cx, cy - 0.015, 0.085],
        rgba=[0.98, 0.98, 0.96, 0.0],
    )
    stream.contype = 4
    stream.conaffinity = 0

    cup_light = wb.add_light(
        pos=[cx + 0.25 * math.cos(ray_angle), cy - 0.25 * math.sin(ray_angle), 0.22],
        dir=[-math.cos(ray_angle), math.sin(ray_angle), -0.25],
        diffuse=[0.75, 0.75, 0.75],
    )
    cup_light.castshadow = False  # its long shadow of the blue card streaked across the table

    # 5. `side_level_cam` at 21.5cm along +30° front-right ray looking straight through cup to blue card!
    c30, s30 = math.cos(ray_angle), math.sin(ray_angle)
    side_quat = np.zeros(4)
    side_mat = np.array(
        [
            [s30, 0.0, c30],
            [c30, 0.0, -s30],
            [0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    ).flatten()
    mujoco.mju_mat2Quat(side_quat, side_mat)
    wb.add_camera(
        name="side_level_cam",
        pos=[cx + 0.215 * c30, cy - 0.215 * s30, 0.040],
        quat=side_quat.tolist(),
        fovy=24.0,
    )

    ov_quat = np.zeros(4)
    ov_mat = np.array(
        [
            [0.42, -0.45, 0.79],
            [0.91, 0.21, -0.36],
            [0.0, 0.87, 0.50],
        ],
        dtype=np.float64,
    ).flatten()
    mujoco.mju_mat2Quat(ov_quat, ov_mat)
    wb.add_camera(
        name="overview_cam",
        pos=[0.58, -0.28, 0.36],
        quat=ov_quat.tolist(),
        fovy=45.0,
    )

    return spec


class BaristaSimRuntime:
    """Steps MuJoCo in lockstep with RUA's PlantConnection and updates brew/pour fluid state."""

    def __init__(self, *, enable_vision_render: bool = True) -> None:
        self.spec = build_barista_mjspec()
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)

        for i, val in enumerate(INITIAL_ARM_JOINTS):
            self.data.qpos[i] = val
            self.data.ctrl[i] = val
        self.data.qpos[5] = 0.0
        self.data.ctrl[5] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.scoop_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "grey_70ml_scoop"
        )
        self.tea_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "tea_bag"
        )
        self.coffee_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "coffee_bag"
        )
        self.liq_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "cup_liquid_geom"
        )
        self.stream_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "milk_stream_vis"
        )
        self.gripper_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "gripper_link"
        )
        self.fixed_pad_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "tpu_fixed_pad"
        )
        self.grasp_targets = [
            (
                self.scoop_body_id,
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "scoop_flat_handle"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "scoop_free"),
                -0.042,  # flush 6mm clamp angle on flat scoop handle (no mesh pass-through!)
            ),
            (
                self.tea_body_id,
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "tea_bag_grip_tab"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "tea_bag_free"),
                0.005,   # flush 8mm clamp angle on Lipton tea bag
            ),
            (
                self.coffee_body_id,
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "coffee_bag_grip_tab"),
                mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "coffee_bag_free"),
                0.165,   # flush 18mm clamp angle on folded coffee bag
            ),
        ]
        self._held_grasp: tuple[int, int, np.ndarray, np.ndarray, float] | None = None

        self.scoop_handle_geom_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_GEOM, "scoop_flat_handle"
        )
        self.scoop_wall_geom_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"scoop_wall_{i}")
            for i in range(4)
        ]
        self.gripper_mesh_geoms: list[tuple[int, np.ndarray]] = []
        for gid in range(self.model.ngeom):
            mid = int(self.model.geom_dataid[gid])
            if mid >= 0:
                mname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_MESH, mid)
                if mname in ("body", "fixed_finger", "moving_finger", "moving_carrier"):
                    adr = int(self.model.mesh_vertadr[mid])
                    num = int(self.model.mesh_vertnum[mid])
                    # Subsample vertices by 4x for fast (<0.05ms) exact OBB clearance checks
                    self.gripper_mesh_geoms.append(
                        (gid, self.model.mesh_vert[adr : adr + num : 4].copy())
                    )

        self.cup_body_id = mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_BODY, "clear_cup_body"
        )
        self.true_fill_ratio = 0.50
        self.tea_brew_strength = 0.0
        self.coffee_brew_strength = 0.0
        self.milk_added_ratio = 0.0
        self.min_bag_z_in_cup = {"tea": 9.9, "coffee": 9.9}
        self.cup_wall_hit_count = 0
        self.blue_card_hit_count = 0
        self.scoop_collision_count = 0
        self.min_scoop_approach_clearance_mm = 999.0

        self.enable_vision_render = enable_vision_render
        # Projected pixel bounds of the 75mm tall cup in 640x480 `side_level_cam` (fovy=24°, dist=21.5cm)
        self.roi = CupROI(
            x_left=225, y_rim=66, x_right=415, y_bottom=402, center_width_ratio=0.50
        )
        self.analyzer = LiquidAnalyzer(
            self.roi, mode="blue_bg", initial_baseline_ratio=0.50
        )
        self._lock = threading.Lock()
        self._latest_reading = LiquidReading(
            timestamp=time.monotonic(),
            raw_ratio=0.35,
            filtered_ratio=0.35,
            meniscus_y=300,
            valid=True,
            consecutive_invalid=0,
            active_mode="blue_bg",
            fps=30.0,
        )
        self._latest_bgr: np.ndarray | None = None
        self._latest_wrist_bgr: np.ndarray | None = None
        self._wrist_req_event = threading.Event()
        self._wrist_done_event = threading.Event()
        self._latest_overview_bgr: np.ndarray | None = None
        self._target_overlay: float | None = None

    def request_wrist_frame(self, timeout_s: float = 1.0) -> np.ndarray | None:
        """Thread-safe on-demand wrist-camera capture rendered on the main OpenGL thread."""
        if not self.enable_vision_render:
            return None
        self._wrist_done_event.clear()
        self._wrist_req_event.set()
        if not self._wrist_done_event.wait(timeout=timeout_s):
            return None
        with self._lock:
            return None if self._latest_wrist_bgr is None else self._latest_wrist_bgr.copy()

    def perturb_props(
        self,
        *,
        scoop_dxy_mm: tuple[float, float] = (0.0, 0.0),
        coffee_dxy_mm: tuple[float, float] = (0.0, 0.0),
        tea_dxy_mm: tuple[float, float] = (0.0, 0.0),
        cup_cross_mm: float = 0.0,
        swap_bags: bool = False,
    ) -> None:
        """Simulate a judge moving/nudging the riser+scoop, bag boxes, or clear cup on the tray."""
        def _move_mocap_and_free(mocap_body_name: str, free_jnt_name: str, dx_m: float, dy_m: float) -> None:
            mbid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, mocap_body_name)
            mid = int(self.model.body_mocapid[mbid])
            self.data.mocap_pos[mid, 0] += dx_m
            self.data.mocap_pos[mid, 1] += dy_m
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, free_jnt_name)
            qadr = int(self.model.jnt_qposadr[jid])
            self.data.qpos[qadr + 0] += dx_m
            self.data.qpos[qadr + 1] += dy_m

        if scoop_dxy_mm != (0.0, 0.0):
            _move_mocap_and_free(
                "scoop_riser_body", "scoop_free", scoop_dxy_mm[0] * 1e-3, scoop_dxy_mm[1] * 1e-3
            )

        if swap_bags:
            # Physically swap the two white slotted boxes (and their standing bags) on the tray!
            cb_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "coffee_bag_holder")
            tb_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "tea_bag_holder")
            cm = int(self.model.body_mocapid[cb_id])
            tm = int(self.model.body_mocapid[tb_id])
            c_pos, t_pos = self.data.mocap_pos[cm].copy(), self.data.mocap_pos[tm].copy()
            c_quat, t_quat = self.data.mocap_quat[cm].copy(), self.data.mocap_quat[tm].copy()
            self.data.mocap_pos[cm], self.data.mocap_pos[tm] = t_pos, c_pos
            self.data.mocap_quat[cm], self.data.mocap_quat[tm] = t_quat, c_quat
            cj = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "coffee_bag_free")])
            tj = int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "tea_bag_free")])
            self.data.qpos[cj : cj + 2] = t_pos[:2]
            self.data.qpos[cj + 3 : cj + 7] = t_quat
            self.data.qpos[tj : tj + 2] = c_pos[:2]
            self.data.qpos[tj + 3 : tj + 7] = c_quat

        if coffee_dxy_mm != (0.0, 0.0):
            _move_mocap_and_free(
                "coffee_bag_holder", "coffee_bag_free", coffee_dxy_mm[0] * 1e-3, coffee_dxy_mm[1] * 1e-3
            )
        if tea_dxy_mm != (0.0, 0.0):
            _move_mocap_and_free(
                "tea_bag_holder", "tea_bag_free", tea_dxy_mm[0] * 1e-3, tea_dxy_mm[1] * 1e-3
            )
        if cup_cross_mm != 0.0:
            # Shift clear cup along cross-sightline vector (sin 30°, cos 30°) inside coaster zone!
            jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "clear_cup_free")
            qadr = int(self.model.jnt_qposadr[jid])
            self.data.qpos[qadr + 0] += (cup_cross_mm * 0.500) * 1e-3
            self.data.qpos[qadr + 1] += (cup_cross_mm * 0.866025) * 1e-3

        mujoco.mj_forward(self.model, self.data)

    def apply_step_ctrl(self, step: Any) -> None:
        """Apply RUA step commands while clamping closed jaw angle to held object thickness."""
        if step.powered:
            for i in range(5):
                self.data.ctrl[i] = step.positions[i]
            if step.gripper_angle is not None:
                g_cmd = float(step.gripper_angle)
                if self._held_grasp is not None:
                    g_cmd = max(g_cmd, self._held_grasp[4])
                self.data.ctrl[5] = g_cmd

    def update_grasp_attachment(self, gripper_cmd: float | None) -> None:
        """Compliant TPU grasp attachment when jaws close within 28mm of a handle/tab."""
        is_closed = gripper_cmd is not None and gripper_cmd <= 0.25
        if not is_closed:
            self._held_grasp = None
            return

        g_pos = self.data.xpos[self.gripper_body_id].copy()
        g_mat = self.data.xmat[self.gripper_body_id].reshape(3, 3).copy()

        if self._held_grasp is None:
            pad_pos = self.data.geom_xpos[self.fixed_pad_geom_id]
            best = min(
                self.grasp_targets,
                key=lambda item: float(np.linalg.norm(pad_pos - self.data.geom_xpos[item[1]])),
            )
            body_id, target_geom_id, jnt_id, min_grip_rad = best
            dist = float(np.linalg.norm(pad_pos - self.data.geom_xpos[target_geom_id]))
            if dist <= 0.028:
                b_pos = self.data.xpos[body_id]
                b_mat = self.data.xmat[body_id].reshape(3, 3)
                rel_pos = g_mat.T @ (b_pos - g_pos)
                rel_mat = g_mat.T @ b_mat
                self._held_grasp = (body_id, jnt_id, rel_pos, rel_mat, min_grip_rad)
                self.data.ctrl[5] = max(float(self.data.ctrl[5]), min_grip_rad)
                bname = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_BODY, body_id)
                print(f"  [MuJoCo] Grasped '{bname}' (dist={dist*1000:.1f}mm)")

        if self._held_grasp is not None:
            _, jnt_id, rel_pos, rel_mat, _ = self._held_grasp
            qadr = int(self.model.jnt_qposadr[jnt_id])
            dadr = int(self.model.jnt_dofadr[jnt_id])
            world_pos = g_pos + g_mat @ rel_pos
            world_mat = g_mat @ rel_mat
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, world_mat.flatten())
            self.data.qpos[qadr : qadr + 3] = world_pos
            self.data.qpos[qadr + 3 : qadr + 7] = quat
            self.data.qvel[dadr : dadr + 6] = 0.0
            mujoco.mj_forward(self.model, self.data)

    def _check_stl_scoop_clearance_mm(self) -> float:
        """Signed distance (mm) from real STL gripper meshes to scoop handle & bowl walls."""
        min_clear = 999.0
        check_gids = [self.scoop_handle_geom_id, *self.scoop_wall_geom_ids]
        for gid_mesh, verts_local in self.gripper_mesh_geoms:
            vw = (
                verts_local @ self.data.geom_xmat[gid_mesh].reshape(3, 3).T
                + self.data.geom_xpos[gid_mesh]
            )
            for obb_gid in check_gids:
                gpos = self.data.geom_xpos[obb_gid]
                gmat = self.data.geom_xmat[obb_gid].reshape(3, 3)
                sz = self.model.geom_size[obb_gid]
                loc = (vw - gpos) @ gmat
                q = np.abs(loc) - sz
                outside = np.linalg.norm(np.maximum(q, 0.0), axis=1)
                inside = np.minimum(np.max(q, axis=1), 0.0)
                min_clear = min(min_clear, float((outside + inside).min() * 1000.0))
        return min_clear

    def update_fluid_visuals(self, dt: float) -> None:
        cx, cy, _ = self.data.xpos[self.cup_body_id]
        # Audit STL gripper-to-scoop collisions whenever the gripper is NOT actively clamping the handle!
        if self._held_grasp is None and float(self.data.qpos[5]) > 0.35:
            g_scoop_dist = float(
                np.linalg.norm(
                    self.data.xpos[self.gripper_body_id]
                    - self.data.xpos[self.scoop_body_id]
                )
            )
            if g_scoop_dist < 0.22:
                clear_mm = self._check_stl_scoop_clearance_mm()
                self.min_scoop_approach_clearance_mm = min(
                    self.min_scoop_approach_clearance_mm, clear_mm
                )
                if clear_mm < -0.5:
                    self.scoop_collision_count += 1
        # Count any physical contact with cup wall staves or blue backdrop card!
        for c_idx in range(self.data.ncon):
            c = self.data.contact[c_idx]
            n1 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom1) or ""
            n2 = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, c.geom2) or ""
            pair = f"{n1}|{n2}"
            if "cup_wall_stave" in pair and "tabletop" not in pair and "clear_cup" not in pair.replace("cup_wall_stave", ""):
                self.cup_wall_hit_count += 1
            if "royal_blue_backdrop" in pair and "tabletop" not in pair:
                self.blue_card_hit_count += 1

        # Check if coffee/tea bag pouch dips into the liquid inside the cup!
        liq_top_z = 0.004 + CUP_HEIGHT * self.true_fill_ratio
        for bid, kind in ((self.tea_body_id, "tea"), (self.coffee_body_id, "coffee")):
            bx, by, bz = self.data.xpos[bid]
            r_xy = math.hypot(bx - cx, by - cy)
            if r_xy < 0.032:
                self.min_bag_z_in_cup[kind] = min(self.min_bag_z_in_cup[kind], float(bz))
            if r_xy < 0.030 and 0.001 < bz < liq_top_z:
                if kind == "tea":
                    self.tea_brew_strength = min(1.0, self.tea_brew_strength + 0.85 * dt)
                else:
                    self.coffee_brew_strength = min(
                        1.0, self.coffee_brew_strength + 0.95 * dt
                    )

        # 2. Check if 70ml grey scoop is poised near cup and tilted to pour (+Y side)
        sx, sy, sz = self.data.xpos[self.scoop_body_id]
        s_mat = self.data.xmat[self.scoop_body_id].reshape(3, 3)
        # Local +Z of scoop is up when level; when tilted toward +Y, local +Z has positive world Y component!
        scoop_up_world = s_mat[:, 2]
        tilt_rad = math.acos(max(-1.0, min(1.0, float(scoop_up_world[2]))))
        tilt_deg = math.degrees(tilt_rad)

        pouring = (
            abs(sx - cx) < 0.12
            and -0.08 < (cy - sy) < 0.16
            and sz > CUP_HEIGHT * 0.65
            and scoop_up_world[1] > 0.22
            and tilt_deg > 18.0
        )
        if pouring and self.true_fill_ratio < 0.96:
            # Flow rate increases nonlinearly above 18 deg onset (~5-7s pour to 70%)
            rate = 0.0042 * ((tilt_deg - 18.0) ** 1.12)
            d_fill = rate * dt
            self.true_fill_ratio = min(0.96, self.true_fill_ratio + d_fill)
            self.milk_added_ratio += d_fill
            self.model.geom_rgba[self.stream_geom_id, 3] = 0.92
            self.model.geom_pos[self.stream_geom_id] = [
                cx,
                cy - 0.018,
                CUP_HEIGHT * self.true_fill_ratio + 0.035,
            ]
        else:
            self.model.geom_rgba[self.stream_geom_id, 3] = 0.0

        # Update dynamic liquid cylinder height & brewed/milk-mixed color!
        h = max(0.004, CUP_HEIGHT * self.true_fill_ratio)
        self.model.geom_size[self.liq_geom_id, 1] = h * 0.5
        self.model.geom_pos[self.liq_geom_id, 2] = 0.003 + h * 0.5

        base_rgb = np.array([0.62, 0.42, 0.24])
        if self.coffee_brew_strength > 0.01:
            brew_rgb = np.array([0.16, 0.09, 0.05])
            base_rgb = (1.0 - self.coffee_brew_strength) * base_rgb + self.coffee_brew_strength * brew_rgb
        elif self.tea_brew_strength > 0.01:
            brew_rgb = np.array([0.58, 0.22, 0.06])
            base_rgb = (1.0 - self.tea_brew_strength) * base_rgb + self.tea_brew_strength * brew_rgb

        milk_frac = min(0.82, self.milk_added_ratio / max(0.20, self.true_fill_ratio))
        milk_rgb = np.array([0.93, 0.88, 0.80])
        final_rgb = (1.0 - milk_frac) * base_rgb + milk_frac * milk_rgb
        self.model.geom_rgba[self.liq_geom_id] = [
            float(final_rgb[0]),
            float(final_rgb[1]),
            float(final_rgb[2]),
            1.0,
        ]
        mujoco.mj_forward(self.model, self.data)

    def current_sim_state(self) -> SimState:
        return SimState(
            positions=[float(self.data.qpos[i]) for i in range(5)],
            velocities=[float(self.data.qvel[i]) for i in range(5)],
            efforts=[float(min(75.0, abs(self.data.actuator_force[i]) * 2.0)) for i in range(5)],
            gripper_angle=float(self.data.qpos[5]),
        )

    def latest_reading(self) -> LiquidReading:
        with self._lock:
            return self._latest_reading

    def run_plant_loop(
        self, socket_dir: Path, arm_name: str = "arm", stop_event: threading.Event | None = None
    ) -> None:
        renderer = (
            mujoco.Renderer(self.model, height=480, width=640)
            if self.enable_vision_render
            else None
        )
        last_render_t = 0.0

        with PlantConnection.connect(socket_dir, arm_name, timeout_seconds=30.0) as conn:
            conn.send_hello(ALL_JOINT_NAMES, self.current_sim_state())
            try:
                while stop_event is None or not stop_event.is_set():
                    step = conn.read_step()
                    self.apply_step_ctrl(step)

                    n_sub = max(1, int(round(step.seconds / self.model.opt.timestep)))
                    for _ in range(n_sub):
                        mujoco.mj_step(self.model, self.data)
                        self.update_grasp_attachment(step.gripper_angle)
                    self.update_fluid_visuals(step.seconds)

                    now = time.monotonic()
                    if renderer is not None and self._wrist_req_event.is_set():
                        self._wrist_req_event.clear()
                        renderer.update_scene(self.data, camera="wrist_cam")
                        w_bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                        with self._lock:
                            self._latest_wrist_bgr = w_bgr
                        self._wrist_done_event.set()

                    if renderer is not None and (now - last_render_t) >= 0.055:
                        renderer.update_scene(self.data, camera="side_level_cam")
                        rgb = renderer.render()
                        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                        reading = self.analyzer.process_frame(bgr, fps=18.0)
                        with self._lock:
                            self._latest_bgr = bgr
                            self._latest_reading = reading
                        last_render_t = now

                    conn.send_state(self.current_sim_state())
            except PlantDisconnected:
                pass
            finally:
                if renderer is not None:
                    renderer.update_scene(self.data, camera="overview_cam")
                    ov_bgr = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                    with self._lock:
                        self._latest_overview_bgr = ov_bgr
                    renderer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--socket-dir",
        type=Path,
        required=True,
        help="RUA serve --work-directory containing arm.plant.sock.",
    )
    parser.add_argument("--arm", default="arm")
    args = parser.parse_args()

    sim = BaristaSimRuntime(enable_vision_render=True)
    sim.run_plant_loop(args.socket_dir, args.arm)


if __name__ == "__main__":
    main()
