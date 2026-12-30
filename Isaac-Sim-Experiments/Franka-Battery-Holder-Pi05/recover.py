# 회복 시험: 일부러 실수시켜 놓은 자리에서 시작하면, 로봇이 스스로 고치고 끝까지 옮길까?
# 쓰는 법:  python recover.py A 24000 2      (먼저 맛보기: 자리 2곳 × 5가지 = 10번)
#           python recover.py A 24000 20     (진짜 시험: 자리 20곳 × 5가지 = 100번, 하던 곳부터 이어서)
# 실수는 우리가 시키고, 그 뒤부터는 π0.5 혼자 함. 학습은 하지 않음!
# ===== 0. 내가 정한 숫자 =====
import subprocess
import sys
if len(sys.argv) != 4 or not all(a.isdigit() for a in sys.argv[2:]):
    sys.exit('python recover.py A 24000 2')
MODEL, STEP, SPOTS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sys.argv = sys.argv[:1]                 # Isaac Sim이 이 숫자들을 읽지 않게
KINDS = ['none', 'above', 'wrong', 'empty', 'far']      # 같은 자리에서 5가지를 모두 해 보기
#   none : 실수 없음 (비교 기준)
#   above: 홀더 위에서 옆으로 빗나가 멈춤
#   wrong: 홀더의 엉뚱한 곳에서 집게를 닫음
#   empty: 빈손인데 옮기러 떠남 (가는 길의 40%까지)
#   far  : 빈손으로 반대 테이블까지 가서 집게를 벌림 (A가 실제로 한 실패)
MISS = [0.02, 0.05]              # 얼마나 빗나갈까 (m, fix_demo.py와 같음)
TWIST = 20                       # above에서 손을 얼마나 비틀까 (도)
HEIGHT = [0.87, 1.00]            # above에서 손이 멈출 높이 (m)
LEAVE = 0.4                      # empty에서 옮기는 길의 어디까지 갈까
GRIP = -0.004                    # 시범이 홀더를 잡은 곳 (m)
OLD_GRIP = 0.006                 # 원본이 잡던 곳 (m)
SPEED = 0.20                     # 실수를 만들 때 손의 평균 빠르기 (1초에 몇 미터)
TURN = 0.5                       # 손을 돌리는 평균 빠르기 (라디안/초)
BULGE = 0.10                     # 옮길 때 몸에서 얼마나 더 멀리 돌아갈까
OLD_LIMIT = 500                  # 원래 시험의 제한 시간 (25초)
USE = 10                         # 명령을 몇 개 쓰고 다시 생각할까 (10 = 0.5초)
LIMIT = 800                      # 고칠 시간이 필요하니 40초까지 기다리기
FORCE = 30                       # 쥐는 힘 (N, 진짜 Franka Hand의 가장 약한 힘)
FINGER = 0.0258                  # 손끝 폭 (m)
RELAX = 0.05                     # 팔을 반듯하게 펴려는 정도
START_SPOT = [0.25, 0.31, 1.16]  # 시작할 때 손이 있을 곳 (밝은 테이블 위 34cm)
START_TURN = 90                  # 시작할 때 손을 돌려둘 각도
LOOK_AT = [0.40, 0, 0.90]        # 카메라 4대가 바라볼 곳
CAMERA_SPOTS = {                 # 카메라를 세울 곳 [앞뒤, 좌우, 높이]
    'CAM1': [0.10, -1.15, 1.55],
    'CAM2': [1.95, -1.15, 1.55],
    'CAM3': [1.95, 1.15, 1.55],
    'CAM4': [0.10, 1.15, 1.55],
}

# ===== 1. 생각하는 쪽(pi05 방)을 따로 켜기 =====
# 시뮬은 isaac 방, π0.5는 pi05 방에 있어서 서로 사진과 명령을 주고받음
import os
busy = subprocess.run(['pgrep', '-af', r'^(\S*python\S*( -u)? (train6?|eval6?|augment|fix_demo)\.py|bash night3\.sh)'],
    capture_output=True, text=True).stdout
if busy:                                # 도는 중인 학습과 시험을 방해하지 않기
    sys.exit(f'아직 다른 일이 도는 중이라 시작하지 않음:\n{busy}')
base = os.path.expanduser('~/jungwon/battery_isaac')
memo = f'{base}/models/{MODEL}/memo_{STEP}.pt'
if not os.path.exists(memo):
    sys.exit(f'배운 파일이 없음: {memo}')
clean = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'LD_LIBRARY_PATH')}
os.makedirs(f'{base}/log', exist_ok=True)
brain = subprocess.Popen(
    [os.path.expanduser('~/jungwon/miniconda3/envs/pi05/bin/python'),
    f'{base}/think.py', MODEL, str(STEP)], env=clean,
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f'{base}/log/think.txt', 'w'))

# ===== 1-2. Isaac Sim 켜고 도구 꺼내기 =====
from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
import glob
import time
from math import atan2, cos, pi, radians, sin, sqrt, tan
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
goal_q, hand_angle = home.copy(), 0.0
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
    global goal_q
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

def set_force(newton):                  # 집게의 가장 큰 힘만 바꾸고, 잘 바뀌었는지 읽기
    finger = list(robot.dof_names).index('panda_finger_joint1')
    want = np.asarray(view.get_max_efforts()).copy()    # 관절 9개의 힘을 모두 읽고
    want[0][finger] = newton                            # 집게 것만 바꿔서
    view.set_max_efforts(want)                          # 다시 넣기
    now = np.asarray(view.get_max_efforts())
    if np.abs(now - want).max() > 0.5:
        raise SystemExit(f'[정리] 힘이 안 바뀜! 넣은 값 {want[0]}, 읽은 값 {now[0]}')

set_force(FORCE)

# ===== 6-2. 원본 10개에서 손동작 꺼내기 (실수를 만들 때만 씀) =====
OPEN, CLOSE = 0.04, 0.0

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

# ===== 7. 시험 볼 자리와 처음 상태 =====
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

def reset_room(x, y, angle):            # 로봇과 홀더를 처음 상태로
    global goal_q, hand_angle
    hand_angle, goal_q = radians(START_TURN), start_pose.copy()
    robot.set_joint_positions(np.r_[start_pose, 0.04, 0.04])
    robot.set_joint_velocities(np.zeros(9))
    half = radians(angle) / 2
    holder.set_world_pose(np.array([x, y, 0.829]),
        np.array([cos(half), 0, 0, sin(half)]))
    holder.set_linear_velocity(np.zeros(3))
    holder.set_angular_velocity(np.zeros(3))
    for _ in range(60):
        one_step(np.array(START_SPOT), 0.04)

def success(highest):                   # 4cm 넘게 들었고, 반대 테이블에 있나
    last = holder_pos()
    return (highest > 0.04 and abs(last[0] - 0.24) < 0.226
        and abs(last[1] + 0.354) < 0.147
        and abs(last[2] - 0.828) < 0.01)

# ===== 7-2. 일부러 실수하기 =====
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

def closing(path):                      # 집게를 닫기 시작하는 순간이 몇 번째인지
    return next(i for i, line in enumerate(path) if line[2] < 0.02)

def wait(grip, times):                  # 그 자리에서 집게만 움직이기
    spot = hand_state()[0]
    for _ in range(times):
        one_step(spot, grip)

def make_mistake(kind, pick, place, dice):      # 일부러 실수하기 (fix_demo.py와 같음 + far)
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
    elif kind == 'far':                 # 빈손으로 반대 테이블까지 가서, 내려가 집게까지 벌리기
        swing(pick[0][0], CLOSE, pick[0][1])
        swing(place[0][0], CLOSE, place[0][1])
        play(place[:next(i for i, line in enumerate(place) if line[2] > 0.02) + 1])
        wait(OPEN, 30)

# ===== 8. π0.5에게 물어보기 =====
def read(size):                         # 답이 다 올 때까지 읽기
    data = b''
    while len(data) < size:
        more = brain.stdout.read(size - len(data))
        if not more:
            print('멈춤: π0.5 쪽이 꺼짐. log/think.txt를 보기', flush=True)
            os._exit(1)
        data += more
    return data

def ask(photos, number):                # 사진 3장 + 자세 → 다음 명령 10개
    for name in ('CAM4', 'HAND', 'CAM1'):       # 배울 때와 같은 크기로
        small = Image.fromarray(photos[name]).resize((224, 224))
        brain.stdin.write(np.asarray(small).tobytes())
    state = np.array(robot.get_joint_positions(), dtype='f4')
    brain.stdin.write(state.tobytes() + np.int64(number).tobytes())
    brain.stdin.flush()
    return np.frombuffer(read(USE * 8 * 4), dtype='f4').reshape(USE, 8).astype(float)

# ===== 9. 실수시켜 놓고, 그다음은 π0.5에게 맡기기 (가장 중요!) =====
def one_test(kind, number, x, y, angle, dice):
    reset_room(x, y, angle)
    table = holder_pos()[2]             # 홀더가 테이블에 놓여 있을 때 높이
    source = min(sources, key=lambda s: np.hypot(*(s['holder'][:2, 3] - [x, y])) / 0.1
        + abs(turn_of(s['holder']) - radians(angle)))       # 가장 비슷한 원본
    pick = move_grip(fit_to(source['pick'], source['holder'],
        *holder_pos()[:2], holder_angle()), GRIP)
    make_mistake(kind, pick, move_grip(source['place'], GRIP), dice)
    # 실수하다 홀더가 넘어지거나 테이블 밖으로 나갔으면, 이 판은 점수에서 빼기
    now = holder_pos()
    if abs(now[2] - table) > 0.01 or abs(now[0] - 0.24) > 0.226 or abs(now[1] - 0.354) > 0.147:
        return '뺌', LIMIT, False, [], {}
    for _ in range(5):                  # 실수하던 모습이 사진에 남지 않게
        take_photos()
    highest, calm, back = 0.0, 0, False
    before, clip = goal_q.copy(), []
    log = {'hand': [], 'holder': [], 'grip': [], 'fingers': []}
    for k in range(LIMIT):              # 여기부터는 eval.py와 똑같음
        photos = take_photos()
        if k % USE == 0:
            plan = ask(photos, number * 1000 + k)
            clip.append(np.concatenate([photos[c] for c in ('CAM4', 'HAND', 'CAM1')]))
        line = plan[k % USE]
        arm = np.clip(line[:7], LOW, HIGH)
        grip = 0.04 if line[7] > 0.02 else 0.0
        for i in (1, 2, 3):
            middle = before + (arm - before) * i / 3
            motor.apply_action(ArticulationAction(
                joint_positions=np.r_[middle, grip, grip]))
            world.step(render=False)
            world.step(render=False)
        before = arm
        tip, spot = hand_state()[0], holder_pos()
        fingers = np.asarray(robot.get_joint_positions())[7:].min()
        for name, value in zip(log, (tip, spot, grip, fingers)):
            log[name].append(np.array(value))
        highest = max(highest, spot[2] - table)
        if grip == 0.04 and spot[1] > 0 and np.linalg.norm(tip - spot) < 0.06:
            back = True                 # 집게를 벌리고 홀더 6cm 안까지 왔나 (다시 잡으려 했나)
        calm = calm + 1 if success(highest) and fingers > 0.037 else 0
        if calm >= 20:
            return '성공', k + 1, back, clip, log
    return ('못 집음' if highest <= 0.04 else '들었지만 못 놓음'), LIMIT, back, clip, log

# ===== 10. 자리마다 5가지를 모두 해 보기 =====
folder = f'{base}/recover/{MODEL}_{STEP}'
os.makedirs(folder, exist_ok=True)
note = f'{folder}/result.csv'
if not os.path.exists(note):
    open(note, 'w').write('kind,number,x,y,angle,result,seconds,back\n')
rows = [r.split(',') for r in open(note).read().splitlines()[1:]]
done = {(r[0], int(r[1])) for r in rows}        # 전에 하다 멈췄으면 이어서 하기
if read(5) != b'ready':
    sys.exit('멈춤: π0.5 쪽 답이 이상함')
print(f'로봇 {MODEL}, {STEP}번 배움, 자리 {SPOTS}곳 × {len(KINDS)}가지 회복 시험 시작', flush=True)

for number in range(1, SPOTS + 1):
    for kind in KINDS:
        if (kind, number) in done:
            continue
        began = time.time()
        x, y, angle = new_spot(np.random.default_rng(7000 + number))    # 아무 데서도 안 쓴 자리
        dice = np.random.default_rng([7000 + number, KINDS.index(kind)])    # 어느 로봇이든 같은 실수
        result, used, back, clip, log = one_test(kind, number, x, y, angle, dice)
        row = [kind, str(number), f'{x:.3f}', f'{y:.3f}', f'{angle:.1f}', result,
            f'{used / 20:.1f}', str(int(back))]
        if clip:                        # 영상과 기록은 한 판에 하나씩
            name = f'{folder}/{kind}_{number:02d}_' + ('OK' if result == '성공' else 'FAIL')
            np.savez_compressed(name + '.npz', **log)
            frames = []
            for k, photo in enumerate(clip):
                img = Image.fromarray(photo).resize((200, 600))
                ImageDraw.Draw(img).text((6, 6), f'{kind} {number}  {k * USE / 20:.1f}s',
                    fill=(0, 150, 0) if result == '성공' else (255, 0, 0))
                frames.append(img)
            frames[0].save(name + '.gif', save_all=True, loop=0,
                append_images=frames[1:], duration=250)
        rows.append(row)
        with open(note, 'a') as f:      # 영상까지 저장한 뒤에 점수를 적기
            f.write(','.join(row) + '\n')
        print(f'{number}/{SPOTS}  {kind:5s}  {result}  {used / 20:.1f}초'
            f'  다시 잡으러 {"감" if back else "안 감"}  ({time.time() - began:.0f}초 걸림)', flush=True)

# ===== 11. 점수표 =====
for kind in KINDS:
    mine = [r for r in rows if r[0] == kind and r[5] != '뺌']
    wins = [float(r[6]) for r in mine if r[5] == '성공']
    print(f'[점수] {kind:5s}  40초 안 {len(wins)}/{len(mine)}'
        f'   25초 안 {sum(s <= OLD_LIMIT / 20 for s in wins)}/{len(mine)}'
        f'   다시 잡으러 감 {sum(r[7] == "1" for r in mine)}/{len(mine)}'
        f'   뺀 판 {sum(r[0] == kind and r[5] == "뺌" for r in rows)}')
print('회복 시험 끝!', flush=True)
brain.stdin.close()
app.close()
