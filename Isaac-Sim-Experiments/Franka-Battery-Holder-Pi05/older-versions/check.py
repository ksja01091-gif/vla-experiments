# 사진이 늦는 문제를 고칠 방법 5개를 비교하는 시험 코드 (결과: demos/check.npz)
# ===== 0. 내가 바꿔볼 숫자 (단위: 미터) =====
STARTS = [                       # 홀더를 놓을 곳 10개 [앞뒤, 좌우, 각도]
    [0.110, 0.340, 0],           # 네 모서리 쪽
    [0.375, 0.280, 0],
    [0.115, 0.405, 45],
    [0.415, 0.405, 90],
    [0.240, 0.305, 10],          # 네 변의 가운데 쪽
    [0.240, 0.435, 20],
    [0.070, 0.380, 90],
    [0.365, 0.350, 60],
    [0.200, 0.350, 75],          # 한가운데 근처
    [0.290, 0.360, 30],
]
DROP_SPOT = [0.24, -0.354]       # 홀더를 내려놓을 곳 [앞뒤, 좌우]
LOOK_AT = [0.40, 0, 0.90]        # 카메라 4대가 바라볼 곳
CAMERA_SPOTS = {                 # 카메라를 세울 곳 [앞뒤, 좌우, 높이]
    'CAM1': [0.10, -1.15, 1.55],
    'CAM2': [1.95, -1.15, 1.55],
    'CAM3': [1.95, 1.15, 1.55],
    'CAM4': [0.10, 1.15, 1.55],
}

# ===== 1. Isaac Sim 켜고 도구 꺼내기 =====
from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
import os
from math import atan2, cos, degrees, pi, radians, sin, sqrt, tan
import numpy as np
import omni.replicator.core as rep
import omni.usd
from PIL import Image, ImageDraw
from pxr import Gf, UsdGeom, UsdLux, UsdPhysics, UsdShade
from isaacsim.core.api import World
from isaacsim.core.api.objects import FixedCuboid
from isaacsim.core.prims import SingleRigidPrim
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.manipulators.examples.franka import Franka

# ===== 2. 작업장: 조명, 바닥, 받침대, 테이블 =====
world = World(stage_units_in_meters=1.0)
world.set_simulation_dt(physics_dt=1 / 120, rendering_dt=1 / 60)
stage = omni.usd.get_context().get_stage()
light = UsdLux.DomeLight.Define(stage, '/World/Light')
light.CreateIntensityAttr(400)

def block(name, pos, size, color):
    FixedCuboid('/World/' + name, name=name,
        position=np.array(pos), scale=np.array(size),
        color=np.array(color))

block('Floor', [0, 0, -0.05], [6, 6, 0.1], [0.5, 0.5, 0.5])
block('Stand', [0.24, 0, 0.45], [0.2, 0.2, 0.9], [0.1, 0.1, 0.1])
top = [0.452, 0.294, 0.04]
block('Source', [0.24, 0.354, 0.8], top, [0.8, 0.6, 0.4])
block('Target', [0.24, -0.354, 0.8], top, [0.15, 0.1, 0.08])

# ===== 3. 홀더: 작은 조각을 이어 구멍 18개 만들기 =====
def part(shape, pos, size, angle=0):
    shape.AddTranslateOp().Set(Gf.Vec3d(*pos))
    shape.AddOrientOp().Set(
        Gf.Quatf(cos(angle / 2), 0, 0, sin(angle / 2)))
    shape.AddScaleOp().Set(Gf.Vec3f(*size))
    shape.CreateDisplayColorAttr([Gf.Vec3f(0.05, 0.05, 0.06)])
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())

def make_holder(path, pos):
    body = UsdGeom.Xform.Define(stage, path)
    body.AddTranslateOp().Set(Gf.Vec3d(*pos))
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdPhysics.MassAPI.Apply(body.GetPrim()).CreateMassAttr(0.05)
    pitch, wall, inner = 0.024, 0.0018, 0.011
    outer, middle = inner + wall, inner + wall / 2
    row_gap = pitch * sqrt(3) / 2
    piece = [wall, 2 * outer * tan(pi / 12), 0.009]
    for row in range(3):
        for col in range(6):
            x = (col - 2.75 + 0.5 * (row % 2)) * pitch
            y = (row - 1) * row_gap
            for k in range(12):
                a = 2 * pi * k / 12
                cube = UsdGeom.Cube.Define(
                    stage, f'{path}/r{row}c{col}k{k}')
                cube.CreateSizeAttr(1.0)
                part(cube, [x + middle * cos(a),
                    y + middle * sin(a), -0.0035], piece, a)
            if row in (0, 2) and col in (0, 5):
                post = UsdGeom.Cylinder.Define(
                    stage, f'{path}/post{row}{col}')
                post.CreateRadiusAttr(0.0022)
                post.CreateHeightAttr(0.007)
                part(post, [x, y + (row - 1) * middle, 0.0045],
                    [1, 1, 1])

make_holder('/World/Holder', [0.24, 0.354, 0.829])
rubber = UsdShade.Material.Define(stage, '/World/Grip')
friction = UsdPhysics.MaterialAPI.Apply(rubber.GetPrim())
friction.CreateStaticFrictionAttr(1.0)
friction.CreateDynamicFrictionAttr(1.0)
UsdShade.MaterialBindingAPI.Apply(
    stage.GetPrimAtPath('/World/Holder')).Bind(
    rubber, UsdShade.Tokens.weakerThanDescendants, 'physics')
holder = world.scene.add(SingleRigidPrim(
    prim_path='/World/Holder', name='holder'))

# ===== 4. 로봇 =====
robot = world.scene.add(Franka(prim_path='/World/Franka',
    name='franka', position=np.array([0.24, 0, 0.913])))

# ===== 5. 카메라 5대: 네 모서리 + 로봇 손 =====
def look(eye, target):
    back = np.array(eye, float) - np.array(target, float)
    back /= np.linalg.norm(back)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    m = Gf.Matrix3d(*right, *up, *back)
    q = m.ExtractRotation().GetQuat()
    return [q.GetReal(), *q.GetImaginary()]

def add_camera(path, pos, quat, view_angle):
    cam = UsdGeom.Camera.Define(stage, path)
    cam.AddTranslateOp().Set(Gf.Vec3d(*pos))
    cam.AddOrientOp().Set(Gf.Quatf(*quat))
    cam.CreateHorizontalApertureAttr(20.0)
    cam.CreateVerticalApertureAttr(20.0)
    cam.CreateFocalLengthAttr(10.0 / tan(np.radians(view_angle / 2)))
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100))
    product = rep.create.render_product(path, (512, 512))
    reader = rep.AnnotatorRegistry.get_annotator('rgb')
    reader.attach([product])
    return reader

cameras = {}
for name, spot in CAMERA_SPOTS.items():
    cameras[name] = add_camera(
        '/World/' + name, spot, look(spot, LOOK_AT), 50)
cameras['HAND'] = add_camera('/World/Franka/panda_hand/WristCam',
    [0.05, 0, 0], [0, 0.707107, 0.707107, 0], 75)

def take_photos():
    draw()
    photos = {}
    for name, camera in cameras.items():
        img = np.asarray(camera.get_data())
        if img.ndim != 3:
            return None
        img = Image.fromarray(img[:, :, :3].astype(np.uint8))
        photos[name] = np.asarray(img.resize((256, 256)))
    return photos

# ===== 6. 손을 원하는 곳으로 보내는 계산 (역기구학, IK) =====
world.reset()
home = np.array([0, 0.196, 0, -2.618, 0, 2.942, 0.785])
robot.set_joint_positions(np.r_[home, 0.04, 0.04])
motor = robot.get_articulation_controller()
view = robot._articulation_view
hand = list(view.body_names).index('panda_hand')
goal_q, count = home.copy(), 0
hand_angle, record = 0.0, None
LOW = np.array([-2.8, -1.7, -2.8, -3.0, -2.8, 0.05, -2.8])
HIGH = np.array([2.8, 1.7, 2.8, -0.15, 2.8, 3.7, 2.8])

def hand_state():
    row = np.asarray(
        view._physics_view.get_link_transforms())[0, hand]
    x, y, z, w = row[3:7]
    R = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
    return row[:3] + R @ [0, 0, 0.1034], R

def hand_down(angle):
    c, s = cos(angle), sin(angle)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return turn @ np.diag([1.0, -1.0, -1.0])

def one_step(target, grip):
    global goal_q, count
    if record is not None and count % 3 == 0:
        save_before()
    DOWN = hand_down(hand_angle)
    tip, R = hand_state()
    turn = 0.5 * sum(np.cross(R[:, i], DOWN[:, i]) for i in range(3))
    J = np.asarray(view.get_jacobians())[0, hand - 1][:, :7].copy()
    r = R @ [0, 0, 0.1034]
    for i in range(7):
        J[:3, i] += np.cross(J[3:, i], r)
    error = np.r_[target - tip, turn]
    inverse = J.T @ np.linalg.inv(J @ J.T + 0.0004 * np.eye(6))
    now = np.asarray(robot.get_joint_positions())[:7]
    change = inverse @ (0.3 * error)
    rest = np.eye(7) - inverse @ J
    change += rest @ (0.02 * (home - now))
    goal_q = goal_q + np.clip(change, -0.04, 0.04)
    goal_q = np.clip(goal_q, now - 0.12, now + 0.12)
    goal_q = np.clip(goal_q, LOW, HIGH)
    motor.apply_action(ArticulationAction(
        joint_positions=np.r_[goal_q, grip, grip]))
    physics()
    if record is not None and count % 3 == 2:
        record['command'].append(np.r_[goal_q, grip])
        record['hand_goal'].append(pose(target, DOWN))
    count += 1

def move(target, grip, speed=0.25, wait=20, angle=None):
    global hand_angle
    start, start_angle = hand_state()[0], hand_angle
    turn = 0 if angle is None else angle - start_angle
    seconds = max(np.linalg.norm(target - start) / speed, abs(turn))
    n = int(seconds * 60) + 1
    for i in range(1, n + 1):
        hand_angle = start_angle + turn * i / n
        one_step(start + (target - start) * i / n, grip)
    for _ in range(wait):
        one_step(target, grip)
    miss = np.linalg.norm(target - hand_state()[0]) * 1000
    if miss > 5:
        print(f'  주의: 손이 {miss:.1f} mm 빗나감', flush=True)

def holder_pos():
    return np.asarray(holder.get_world_pose()[0], dtype=float)

def holder_angle():
    w, x, y, z = np.asarray(holder.get_world_pose()[1], dtype=float)
    return atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

# ===== 7. 매 순간 저장할 것 (1초에 20번) =====
def pose(position, rotation):
    box = np.eye(4)
    box[:3, 3], box[:3, :3] = position, rotation
    return box

def save_before():
    photos = take_photos()
    if photos is None:
        raise RuntimeError('카메라 사진이 아직 안 나옴')
    for name, photo in photos.items():
        record[name].append(photo)
    record['joints'].append(np.array(robot.get_joint_positions()))
    record['hand'].append(pose(*hand_state()))
    w, x, y, z = np.asarray(holder.get_world_pose()[1], dtype=float)
    R = np.array(Gf.Matrix3d(Gf.Quatd(w, x, y, z))).T
    record['holder'].append(pose(holder_pos(), R))

# ===== 8. 시범 한 번: 놓고, 집어서, 옮기기 (가장 중요!) =====
OPEN, CLOSE = 0.04, 0.0
up = np.array([0, 0, 0.125])

def one_demo(x, y, angle):
    global goal_q, count, hand_angle, record
    # 로봇은 처음 자세로, 홀더는 새 위치와 각도로
    record, count, hand_angle, goal_q = None, 0, 0.0, home.copy()
    robot.set_joint_positions(np.r_[home, 0.04, 0.04])
    robot.set_joint_velocities(np.zeros(9))
    half = radians(angle) / 2
    holder.set_world_pose(np.array([x, y, 0.829]),
        np.array([cos(half), 0, 0, sin(half)]))
    holder.set_linear_velocity(np.zeros(3))
    holder.set_angular_velocity(np.zeros(3))
    rest_spot = hand_state()[0]
    for _ in range(60):
        one_step(rest_spot, OPEN)
    for _ in range(20):
        take_photos()

    first, turned = holder_pos(), holder_angle()
    along = np.array([cos(turned), sin(turned)])     # 홀더의 긴 방향
    pickup = np.array([*(first[:2] + 0.006 * along), 0.831])

    count = 0
    record = {name: [] for name in [*cameras, 'joints', 'hand',
        'holder', 'command', 'hand_goal']}
    move(pickup + up, OPEN, angle=turned)   # 홀더 위로 가며 손목 돌리기
    move(pickup, OPEN, speed=0.1)           # 내려가기
    move(pickup, CLOSE, wait=45)            # 집게 닫기
    move(pickup + up, CLOSE, speed=0.12)    # 들어 올리기
    lifted = holder_pos()[2] - first[2] > 0.04
    if lifted:
        gap = hand_state()[0] - holder_pos()
        drop = np.array([*DROP_SPOT, 0.835]) + gap
        move(np.array([0.62, 0, 1.0]), CLOSE)   # 가운데로
        move(drop + up, CLOSE)                  # 반대 테이블 위로
        move(drop, CLOSE, speed=0.1)            # 내려놓기
        move(drop, OPEN, wait=30)               # 집게 벌리기
        move(drop + up, OPEN, speed=0.12)       # 손 치우기

    last = holder_pos()
    placed = (lifted and abs(last[0] - 0.24) < 0.226
        and abs(last[1] + 0.354) < 0.147
        and abs(last[2] - 0.828) < 0.01)
    done, record = record, None
    n = len(done['command'])                # 짝이 맞는 순간만 남기기
    return placed, {k: np.array(v[:n]) for k, v in done.items()}

# ===== 9. 방법 5개 비교 =====
import time
import carb
import omni.physx
settings = carb.settings.get_settings()
smooth = '/rtx/post/aa/op'
usual = settings.get(smooth)
live, draws, sync = False, 2, False

def physics():
    if live:
        world.step(render=True)
    else:
        world.step(render=False)
        world.step(render=False)

def draw():
    if sync:
        omni.physx.get_physx_interface().update_transformations(
            False, True, True, False)
    for _ in range(draws):
        world.render()

def try_way(x, y, angle):
    global goal_q, count, hand_angle, record
    record, count, hand_angle, goal_q = None, 0, 0.0, home.copy()
    robot.set_joint_positions(np.r_[home, 0.04, 0.04])
    robot.set_joint_velocities(np.zeros(9))
    half = radians(angle) / 2
    holder.set_world_pose(np.array([x, y, 0.829]),
        np.array([cos(half), 0, 0, sin(half)]))
    holder.set_linear_velocity(np.zeros(3))
    holder.set_angular_velocity(np.zeros(3))
    spot = hand_state()[0]
    for _ in range(60):
        one_step(spot, OPEN)
    for _ in range(20):
        take_photos()
    pickup = np.array([x, y, 0.831])
    count = 0
    record = {name: [] for name in [*cameras, 'joints', 'hand',
        'holder', 'command', 'hand_goal']}
    move(pickup + up, OPEN, angle=radians(angle), wait=0)
    # 움직이는 도중에 시간을 멈추고 그림만 여러 번 그려보기
    frozen = [take_photos()['HAND'] for _ in range(8)]
    pose_then = pose(*hand_state())
    move(pickup, OPEN, speed=0.1)
    move(pickup, CLOSE, wait=30)
    move(pickup, OPEN, wait=30)
    done, record = record, None
    n = len(done['command'])
    out = {k: np.array(done[k][:n]) for k in
        ['HAND', 'CAM4', 'joints', 'hand', 'holder', 'command']}
    return {**out, 'frozen': np.array(frozen), 'pose_then': pose_then}

ways = {    # 이름: (움직이며 그리기, 그리는 횟수, 위치 맞추기, 화면 다듬기)
    'A': (False, 2, False, usual),
    'B': (True, 1, False, usual),
    'C': (False, 2, True, usual),
    'D': (False, 2, False, 0),
    'E': (True, 1, False, 0),
}
saved = {}
for way, (live, draws, sync, look_mode) in ways.items():
    try:
        settings.set(smooth, look_mode)
        began = time.time()
        data = try_way(0.30, 0.36, 30)
        for k, v in data.items():
            saved[f'{way}_{k}'] = v
        print(f'방법 {way} 끝  {time.time() - began:.0f}초', flush=True)
    except Exception as e:
        record = None
        print(f'방법 {way} 안 됨: {e}', flush=True)
folder = os.path.expanduser('~/jungwon/battery_isaac/demos')
np.savez_compressed(f'{folder}/check.npz', **saved)
print('시험 끝!', flush=True)
app.close()
