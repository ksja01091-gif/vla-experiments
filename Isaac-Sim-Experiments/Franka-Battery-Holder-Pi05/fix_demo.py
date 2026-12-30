# 실수를 고치는 시범: 일부러 실수한 자리에서 시작해서, 고치고 끝까지 옮기는 것만 찍기
# 쓰는 법:  python fix_demo.py 3       (먼저 3개만: 실수 종류마다 하나씩)
#           python fix_demo.py 48      (48개가 될 때까지, 하던 곳부터 이어서)
# 실수하는 동안은 찍지 않음! 찍으면 로봇이 실수까지 따라 배움
# ===== 0. 내가 정한 숫자 =====
import subprocess
import sys
if len(sys.argv) != 2 or not sys.argv[1].isdigit():
    sys.exit('python fix_demo.py 3')
HOW_MANY = int(sys.argv[1])      # 성공한 시범을 몇 개 모을까
sys.argv = sys.argv[:1]          # Isaac Sim이 이 숫자를 읽지 않게
FOLDER = 'fix_demo'              # 결과를 넣을 폴더 (아래 숫자를 바꾸면 이름도 바꾸기)
KINDS = ['above', 'wrong', 'empty']     # 실수 종류를 이 순서로 돌아가며 만들기
#   above: 홀더 위에서 옆으로 빗나가 멈춤   → 옆으로 옮겨서 잡기
#   wrong: 홀더의 엉뚱한 곳에서 집게를 닫음 → 벌리고, 올라가서, 다시 잡기
#   empty: 빈손인데 옮기러 떠남            → 벌리고 돌아와서 잡기
MISS = [0.02, 0.05]              # 얼마나 빗나갈까 (m, 2~5cm)
TWIST = 20                       # above에서 손을 얼마나 비틀까 (도, 왼쪽 오른쪽 모두)
HEIGHT = [0.87, 1.00]            # above에서 손이 멈출 높이 (m, 홀더 윗면은 약 0.84)
LEAVE = 0.4                      # empty에서 옮기는 길의 어디까지 갈까 (0.4 = 최대 40%)
UP = 0.90                        # wrong에서 다시 잡기 전에 올라갈 높이 (m)
MAX_GAP = 0.005                  # 고쳐 잡은 곳이 이보다 많이 빗나가면 버리기 (m)
GRIP = -0.004                    # 홀더의 어디를 잡을까 (m)
FORCE = 30                       # 쥐는 힘 (N, 진짜 Franka Hand의 가장 약한 힘)
FINGER = 0.0258                  # 손끝 폭 (m)
MAX_TILT = 10                    # 손 안에서 이보다 많이 돌면 버리기 (도)
OLD_GRIP = 0.006                 # 원본이 잡던 곳 (옮길 거리를 잴 때 기준)
SPEED = 0.20                     # 옮길 때 손의 평균 빠르기 (1초에 몇 미터)
TURN = 0.5                       # 손을 돌리는 평균 빠르기 (라디안/초, 약 29도)
RELAX = 0.05                     # 팔을 반듯하게 펴려는 정도
BULGE = 0.10                     # 옮길 때 몸에서 얼마나 더 멀리 돌아갈까
START_SPOT = [0.25, 0.31, 1.16]  # 시작할 때 손이 있을 곳 (밝은 테이블 위 34cm)
START_TURN = 90                  # 시작할 때 손을 돌려둘 각도
LOOK_AT = [0.40, 0, 0.90]        # 카메라 4대가 바라볼 곳
CAMERA_SPOTS = {                 # 카메라를 세울 곳 [앞뒤, 좌우, 높이]
    'CAM1': [0.10, -1.15, 1.55],
    'CAM2': [1.95, -1.15, 1.55],
    'CAM3': [1.95, 1.15, 1.55],
    'CAM4': [0.10, 1.15, 1.55],
}

# ===== 1. Isaac Sim 켜고 도구 꺼내기 =====
busy = subprocess.run(['pgrep', '-af', r'^(\S*python\S*( -u)? (train6?|eval6?|recover|augment)\.py|bash night3\.sh)'],
    capture_output=True, text=True).stdout
if busy:                                # 밤새 하는 학습을 방해하지 않기
    sys.exit(f'아직 다른 일이 도는 중이라 시작하지 않음:\n{busy}')
from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
import glob
import os
import time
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

def widen(name):                        # 손가락 안쪽에 넓은 판 붙이기
    path = f'/World/Franka/{name}'
    box = UsdGeom.BBoxCache(0, ['default', 'render', 'proxy', 'guide'],
        useExtentsHint=False).ComputeUntransformedBound(
        stage.GetPrimAtPath(path)).ComputeAlignedRange()
    low, high = np.array(box.GetMin()), np.array(box.GetMax())
    out = 1 if low[1] + high[1] > 0 else -1     # 손가락의 바깥쪽 방향
    print(f'{name} 원래 폭 {(high[0] - low[0]) * 1000:.1f} mm,'
        f' 길이 {(high[2] - low[2]) * 1000:.1f} mm', flush=True)
    plate = UsdGeom.Cube.Define(stage, path + '/WidePlate')
    plate.CreateSizeAttr(1.0)           # 원래 면보다 0.5mm 안쪽으로 나오게
    plate.AddTranslateOp().Set(Gf.Vec3d(0, out * 0.0025, high[2] - 0.0089))
    plate.AddScaleOp().Set(Gf.Vec3f(FINGER, 0.006, 0.0177))
    plate.CreateDisplayColorAttr([Gf.Vec3f(0.05, 0.05, 0.05)])
    UsdPhysics.CollisionAPI.Apply(plate.GetPrim())

for name in ('panda_leftfinger', 'panda_rightfinger'):
    widen(name)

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
    for _ in range(8):      # 새 모습이 화면에 나올 때까지 여러 번 그리기
        world.render()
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
start_pose = np.array([ 1.539, -0.66 ,  0.   , -2.907,  0.   ,  2.247,  0.753])    # 위 자세의 관절 각도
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
    relax = home.copy()                 # 팔이 비틀리지 않게 반듯한 자세 쪽으로
    relax[0] = atan2(tip[1], tip[0] - 0.24)     # 몸통은 손이 있는 쪽을 보기
    relax[6] = now[6]
    change += rest @ (RELAX * (relax - now))
    goal_q = goal_q + np.clip(change, -0.04, 0.04)
    goal_q = np.clip(goal_q, now - 0.12, now + 0.12)
    goal_q = np.clip(goal_q, LOW, HIGH)
    motor.apply_action(ArticulationAction(
        joint_positions=np.r_[goal_q, grip, grip]))
    world.step(render=False)
    world.step(render=False)
    if record is not None and count % 3 == 2:
        record['command'].append(np.r_[goal_q, grip])
        record['hand_goal'].append(pose(target, DOWN))
    count += 1

def swing(target, grip, angle, stop=1.0):   # 로봇 둘레를 둥글게 돌아서 가기 (stop=0.4면 40%만)
    global hand_angle
    start, start_angle = hand_state()[0], hand_angle
    base_x = 0.24                       # 로봇이 서 있는 곳
    far1, far2 = [np.hypot(p[0] - base_x, p[1]) for p in (start, target)]
    way1, way2 = [atan2(p[1], p[0] - base_x) for p in (start, target)]
    length = (abs(way2 - way1) * (far1 + far2) / 2 + abs(far2 - far1)
        + abs(target[2] - start[2]))    # 위아래로 가는 거리도 넣기
    # 손을 많이 돌려야 하면 그만큼 더 천천히
    n = int(max(length / SPEED, abs(angle - start_angle) / TURN, 0.5) * 60) + 1
    for i in range(1, max(1, int(n * stop)) + 1):
        t = i / n
        t = t * t * (3 - 2 * t)         # 부드럽게 출발하고 부드럽게 멈추기
        # 많이 돌아갈수록 더 바깥으로 (반 바퀴면 BULGE만큼)
        far = far1 + (far2 - far1) * t \
            + BULGE * abs(way2 - way1) / pi * sin(pi * t)
        way = way1 + (way2 - way1) * t
        height = start[2] + (target[2] - start[2]) * t
        hand_angle = start_angle + (angle - start_angle) * t
        spot = np.array([base_x + far * cos(way), far * sin(way), height])
        one_step(spot, grip)
    for _ in range(20):                 # 도착한 곳에서 잠깐 멈추기
        one_step(target if stop == 1.0 else spot, grip)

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

# ===== 8. 원본 10개에서 손동작 꺼내기 =====
OPEN, CLOSE = 0.04, 0.0
base = os.path.expanduser('~/jungwon/battery_isaac')

def turn_of(box):                       # 위에서 본 각도
    return atan2(box[1, 0], box[0, 0])

def load_source(file):
    data = np.load(file)
    goal, grip = data['hand_goal'], data['command'][:, 7]
    height = goal[:, 2, 3]
    close = np.where(grip < 0.02)[0][0]         # 집게를 닫는 순간
    release = np.where(grip < 0.02)[0][-1]      # 집게를 벌리기 직전
    high = height > 0.95                        # 손이 높이 있는 순간
    a = np.where(high[:close])[0][-1]           # 내려가기 시작
    b = close + np.where(high[close:])[0][0]    # 다 들어 올림
    c = np.where(high[:release])[0][-1]         # 내려놓기 시작
    path = [(g[:3, 3], turn_of(g), k) for g, k in zip(goal, grip)]
    return {'holder': data['holder'][0], 'pick': path[a:b + 1],
        'place': path[c:]}

files = sorted(glob.glob(f'{base}/demos/demo_*.npz'))
sources = [load_source(f) for f in files]
# 4, 7, 9번(75~90도)은 놓은 뒤 손목이 끝까지 꺾여서, 8번(60도)의 내려놓기를 씀
for n in (4, 7, 9):
    sources[n - 1]['place'] = sources[8 - 1]['place']
print(f'원본 {len(sources)}개를 읽음', flush=True)

def set_force(newton):                  # 집게의 가장 큰 힘만 바꾸고, 잘 바뀌었는지 읽기
    finger = list(robot.dof_names).index('panda_finger_joint1')
    want = np.asarray(view.get_max_efforts()).copy()    # 관절 9개의 힘을 모두 읽고
    want[0][finger] = newton                            # 집게 것만 바꿔서
    view.set_max_efforts(want)                          # 다시 넣기
    now = np.asarray(view.get_max_efforts())
    if np.abs(now - want).max() > 0.5:
        raise SystemExit(f'[정리] 힘이 안 바뀜! 넣은 값 {want[0]}, 읽은 값 {now[0]}')

set_force(FORCE)
print(f'잡는 곳 {GRIP * 1000:.0f} mm, 쥐는 힘 {FORCE} N', flush=True)

# ===== 9. 시범을 새 자리에 맞추기 (augment.py와 같음) =====
def new_spot(dice):
    while True:
        x, y = dice.uniform(0.05, 0.43), dice.uniform(0.30, 0.47)
        angle = dice.uniform(0, 90)
        c, s = cos(radians(angle)), sin(radians(angle))
        # 홀더의 구멍 18개가 모두 테이블 안에 들어가야 함
        inside = all(
            abs(x + u * c - v * s - 0.24) < 0.226 - 0.021
            and abs(y + u * s + v * c - 0.354) < 0.147 - 0.021
            for u in (-0.066, 0.066) for v in (-0.021, 0.021))
        # 로봇 받침 바로 앞은 손이 잘 안 닿아서 뺌
        reachable = y > 0.305 + max(0, 0.16 - x) * 0.6
        if inside and reachable:
            return x, y, angle

def fit_to(path, old, x, y, angle):
    # 원본의 손동작을 홀더와 함께 통째로 옮기고 돌리기
    turn = angle - turn_of(old)
    c, s = cos(turn), sin(turn)
    fitted = []
    for spot, hand_turn, grip in path:
        dx, dy = spot[:2] - old[:2, 3]
        fitted.append((np.array([x + c * dx - s * dy,
            y + s * dx + c * dy, spot[2]]), hand_turn + turn, grip))
    return fitted

def move_grip(path, grip_spot):         # 잡는 곳을 홀더의 긴 방향으로 옮기기
    moved = []
    for spot, turn, grip in path:
        along = np.array([cos(turn), sin(turn), 0])
        moved.append((spot + (grip_spot - OLD_GRIP) * along, turn, grip))
    return moved

def play(path):                         # 옮긴 손동작을 그대로 따라 하기
    global hand_angle
    old_spot, old_turn, _ = path[0]
    for spot, turn, grip in path[1:]:
        for i in (1, 2, 3):
            hand_angle = old_turn + (turn - old_turn) * i / 3
            one_step(old_spot + (spot - old_spot) * i / 3, grip)
        old_spot, old_turn = spot, turn

def reset_room(x, y, angle):            # 로봇과 홀더를 처음 상태로
    global goal_q, count, hand_angle, record
    record, count = None, 0
    hand_angle, goal_q = radians(START_TURN), start_pose.copy()
    robot.set_joint_positions(np.r_[start_pose, 0.04, 0.04])
    robot.set_joint_velocities(np.zeros(9))
    half = radians(angle) / 2
    holder.set_world_pose(np.array([x, y, 0.829]),
        np.array([cos(half), 0, 0, sin(half)]))
    holder.set_linear_velocity(np.zeros(3))
    holder.set_angular_velocity(np.zeros(3))
    for _ in range(60):
        one_step(np.array(START_SPOT), OPEN)

def success(highest):                   # 4cm 넘게 들었고, 반대 테이블에 있나
    last = holder_pos()
    return (highest > 0.04 and abs(last[0] - 0.24) < 0.226
        and abs(last[1] + 0.354) < 0.147
        and abs(last[2] - 0.828) < 0.01)

# ===== 10. 실수하기, 그리고 고치기 (가장 중요!) =====
def closing(path):                      # 집게를 닫기 시작하는 순간이 몇 번째인지
    return next(i for i, line in enumerate(path) if line[2] < 0.02)

def wait(grip, times):                  # 그 자리에서 집게만 움직이기
    spot = hand_state()[0]
    for _ in range(times):
        one_step(spot, grip)

def make_mistake(kind, pick, place, dice):      # 일부러 실수하기 (안 찍음)
    k = closing(pick)
    grab, turn, _ = pick[k]             # 원래 잡아야 하는 곳
    miss = dice.uniform(*MISS)          # 이번에 빗나갈 거리
    if kind == 'above':                 # 아무 방향으로나 빗나가서 멈추기
        way = dice.uniform(0, 2 * pi)
        spot = grab + [miss * cos(way), miss * sin(way), 0]
        spot[2] = dice.uniform(*HEIGHT)
        swing(spot, OPEN, turn + radians(dice.uniform(-TWIST, TWIST)))
    elif kind == 'wrong':               # 홀더의 긴 방향으로 빗나간 곳에서 닫기
        away = miss * dice.choice([-1, 1]) * np.array([cos(turn), sin(turn), 0])
        path = [(p + away, t, g) for p, t, g in pick[:k]]
        swing(path[0][0], OPEN, path[0][1])
        play(path)
        wait(CLOSE, 30)
    elif kind == 'empty':               # 못 잡은 채로 집게를 닫고 떠나기
        swing(pick[0][0], CLOSE, pick[0][1])
        swing(place[0][0], CLOSE, place[0][1], dice.uniform(0.05, LEAVE))

def fix_mistake(kind, source):          # 실수를 고쳐서 홀더를 잡기 (여기부터 찍음)
    if kind == 'wrong':
        wait(OPEN, 30)                  # 벌리고
        spot = hand_state()[0]
        spot[2] = UP
        swing(spot, OPEN, hand_angle)   # 곧게 올라가기
    # 실수하다 홀더를 밀었을 수 있으니, 홀더가 지금 있는 곳을 다시 보기
    now = holder_pos()
    pick = fit_to(source['pick'], source['holder'], now[0], now[1], holder_angle())
    pick = move_grip(pick, GRIP)
    # 원본의 내려가는 길 중에서, 지금 손 높이와 같은 곳부터 이어서 하기
    height = hand_state()[0][2]
    higher = [i for i in range(closing(pick)) if pick[i][0][2] >= height]
    i = higher[-1] if higher else 0
    swing(pick[i][0], OPEN, pick[i][1])
    play(pick[i:])

def practice(source, kind, x, y, angle, dice):  # 연습: 사진 없이 움직이며 명령만 적기
    global count, record
    reset_room(x, y, angle)
    first = holder_pos()
    pick = move_grip(fit_to(source['pick'], source['holder'],
        first[0], first[1], holder_angle()), GRIP)
    place = move_grip(source['place'], GRIP)
    count = 0
    record = {'command': [], 'hand_goal': []}
    make_mistake(kind, pick, place, dice)
    while count % 3:                    # 명령 하나(3걸음)가 딱 끝나는 곳까지 맞추기
        wait(CLOSE if kind != 'above' else OPEN, 1)
    skip = len(record['command'])       # 여기까지가 실수: 나중에 찍지 않을 부분
    fix_mistake(kind, source)
    lift = holder_pos()[2] - first[2]
    if lift > 0.04:
        swing(place[0][0], CLOSE, place[0][1])  # 둥글게 반대 테이블 위로
        play(place)                             # 원본처럼 내려놓기
    plan, record = record, None
    return success(lift), plan, skip

def record_it(plan, skip, x, y, angle): # 본 촬영: 적어둔 명령만 따라 하기
    global record
    reset_room(x, y, angle)
    record = {name: [] for name in [*cameras, 'joints', 'hand', 'holder']}
    first, highest = holder_pos()[2], 0.0
    before = goal_q.copy()              # 바로 전 명령
    for k, line in enumerate(plan['command']):
        if k == skip:                   # 이제 막 실수가 끝남
            for _ in range(5):          # 전 모습이 사진에 남지 않게 여러 번 그리기
                take_photos()
        if k >= skip:                   # 고치는 부분만 사진과 상태를 저장하고
            save_before()
        for i in (1, 2, 3):             # 전 명령에서 새 명령까지 3번에 나눠 가기
            middle = before + (line[:7] - before) * i / 3
            motor.apply_action(ArticulationAction(
                joint_positions=np.r_[middle, line[7], line[7]]))
            world.step(render=False)
            world.step(render=False)
        before = line[:7]
        highest = max(highest, holder_pos()[2] - first)
    done, record = record, None
    plan = {k: v[skip:] for k, v in plan.items()}       # 실수한 명령은 빼기
    data = {k: np.array(v) for k, v in {**done, **plan}.items()}
    return success(highest), data

def slipped(data):                      # 옮기는 동안 손에서 미끄러진 거리 (mm)
    held = np.where(data['command'][:, 7] < 0.02)[0]
    spots = [data['hand'][k][:3, :3].T
        @ (data['holder'][k][:3, 3] - data['hand'][k][:3, 3])
        for k in (held[15], held[-1])]
    return np.linalg.norm(spots[1] - spots[0]) * 1000

def tilted(data):                       # 손 안에서 홀더가 가장 많이 돌아간 각도 (도)
    held = np.where(data['command'][:, 7] < 0.02)[0]
    seen = [data['hand'][k][:3, :3].T @ data['holder'][k][:3, :3] for k in held]
    return max(degrees(np.arccos(np.clip((np.trace(seen[0].T @ b) - 1) / 2,
        -1, 1))) for b in seen)

def missed(data):                       # 고쳐 잡은 곳이 목표(GRIP)에서 빗나간 거리 (m)
    k = np.where(data['command'][:, 7] < 0.02)[0][15]
    away = data['hand'][k][:3, 3] - data['holder'][k][:3, 3]
    return abs(away @ data['holder'][k][:3, 0] - GRIP)  # 홀더의 긴 방향으로 재기

# ===== 11. 성공한 것이 HOW_MANY개가 될 때까지 반복 =====
folder = f'{base}/{FOLDER}'
os.makedirs(folder, exist_ok=True)
note = f'{folder}/list.csv'             # 시도한 것을 모두 적는 표
if not os.path.exists(note):
    open(note, 'w').write('name,kind,source,x,y,angle,result,slip_mm,tilt_deg,gap_mm\n')
rows = [r.split(',') for r in open(note).read().split()[1:]]
tried = {r[0] for r in rows}            # 전에 하다 멈췄으면 이어서 하기
good = sum(r[6] == 'OK' for r in rows)
tries = len(rows)

def save_gif(clips):                    # 처음 10개를 한 화면에 모으기
    clips = clips + [[np.zeros_like(clips[0][0])]] * (-len(clips) % 5)
    frames = []
    for i in range(max(len(c) for c in clips)):
        now = [c[min(i, len(c) - 1)] for c in clips]
        frames.append(Image.fromarray(np.concatenate([
            np.concatenate(now[k:k + 5], axis=1)
            for k in range(0, len(now), 5)])))
    frames[0].save(f'{folder}/fix_demo.gif', save_all=True, loop=0,
        append_images=frames[1:], duration=150)

def job(number):                        # 이 번호는 어떤 실수를, 어디서, 어느 원본으로 할까
    dice = np.random.default_rng(3000 + number)     # 증강(1000~)과 시험(5000~)에 안 쓴 자리
    x, y, angle = new_spot(dice)
    # 새 위치와 비슷한 원본 3개 중에서 하나 고르기
    far = [np.hypot(*(s['holder'][:2, 3] - [x, y])) / 0.1
        + abs(turn_of(s['holder']) - radians(angle)) for s in sources]
    source = int(dice.choice(np.argsort(far)[:3]))
    return KINDS[(number - 1) % len(KINDS)], source, x, y, angle, dice

clips = []
for number in range(1, 1000):
    name = f'fix_{number:03d}'
    if good >= HOW_MANY:
        break
    if name in tried:
        continue
    if tries >= 6 and good < tries * 0.5:
        print('실패가 너무 많아서 멈춤', flush=True)
        break
    began = time.time()
    kind, source, x, y, angle, dice = job(number)
    ok, plan, skip = practice(sources[source], kind, x, y, angle, dice)
    data, slip, tilt, gap = None, 0.0, 0.0, 0.0
    if ok:                              # 연습에 성공한 것만 찍기
        ok, data = record_it(plan, skip, x, y, angle)
        slip, tilt, gap = slipped(data), tilted(data), missed(data)
        ok = ok and tilt <= MAX_TILT and gap <= MAX_GAP     # 어설프게 고친 판은 버리기
    result = 'OK' if ok else 'FAIL'
    tries, good = tries + 1, good + ok
    if ok:
        np.savez_compressed(f'{folder}/{name}.npz', kind=kind,
            start=[x, y, angle], source=source + 1,
            grip=GRIP, force=FORCE, finger=FINGER, **data)
    with open(note, 'a') as f:
        f.write(f'{name},{kind},{source + 1},{x:.3f},{y:.3f},{angle:.1f},'
            f'{result},{slip:.1f},{tilt:.1f},{gap * 1000:.1f}\n')
    print(f'{name}  {kind}  원본 {source + 1}번으로  위치 [{x:.3f}, {y:.3f}]'
        f'  각도 {angle:.0f}도  {result}  (성공 {good}/{HOW_MANY})  미끄러짐 {slip:.1f} mm'
        f'  돌아감 {tilt:.0f}도  잡은 곳 차이 {gap * 1000:.1f} mm  {time.time() - began:.0f}초', flush=True)
    if len(clips) < 10 and data is not None:
        clip = []
        for a, b, c in zip(data['CAM4'][::6], data['HAND'][::6],
                data['CAM1'][::6]):
            img = Image.fromarray(np.concatenate([a, b, c]))
            img = img.resize((200, 600))
            ImageDraw.Draw(img).text((6, 6), f'{name} {kind} {result}',
                fill=(255, 0, 0))
            clip.append(np.asarray(img))
        clips.append(clip)
        if len(clips) in (1, 3, 10):
            save_gif(clips)

print(f'끝! {tries}번 시도, 실수를 고치는 시범 {good}개 성공', flush=True)
app.close()
