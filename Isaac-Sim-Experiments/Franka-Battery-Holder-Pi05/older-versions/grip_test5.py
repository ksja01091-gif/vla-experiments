# 집게 힘 시험: -4mm를 잡되, 쥐는 힘만 바꿔서 비교함 (진짜 Franka Hand는 계속 70N까지)
# 집게를 닫을 때 돌아간 각도와, 들고 가면서 돌아간 각도를 따로 잼
# ===== 0. 내가 바꿔볼 숫자 (단위: 미터) =====
FORCES = [7, 30, 70]             # ← 쥐는 힘 (N): 지금 값, 중간, 진짜 집게의 한계
GRIP = -0.004                    # 잡는 곳 (20곳 시험에서 이긴 자리)
OLD_GRIP = 0.006                 # 원본이 잡던 곳 (옮길 거리를 잴 때 기준)
FINGER = 0.0258                  # 손가락 폭 (UMI 도면을 잰 값)
TESTS = [f'aug_{n:03d}' for n in range(1, 11)]      # 고르지 않은 자리 10곳
SPEED = 0.20                     # 옮길 때 손의 평균 빠르기 (1초에 몇 미터)
TURN = 0.5                       # 손을 돌리는 평균 빠르기 (라디안/초, 약 29도)
RELAX = 0.05                     # 팔을 반듯하게 펴려는 정도
BULGE = 0.10                     # 옮길 때 몸에서 얼마나 더 멀리 돌아갈까
START_SPOT = [0.25, 0.31, 1.16]  # 시작할 때 손이 있을 곳 (밝은 테이블 위 34cm)
START_TURN = 90                  # 시작할 때 손을 돌려둘 각도

# ===== 1. Isaac Sim 켜고 도구 꺼내기 =====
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

# ===== 5. 카메라: 이번에는 로봇 손 1대만 =====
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

def swing(target, grip, angle):         # 로봇 둘레를 둥글게 돌아서 가기
    global hand_angle
    start, start_angle = hand_state()[0], hand_angle
    base_x = 0.24                       # 로봇이 서 있는 곳
    far1, far2 = [np.hypot(p[0] - base_x, p[1]) for p in (start, target)]
    way1, way2 = [atan2(p[1], p[0] - base_x) for p in (start, target)]
    length = (abs(way2 - way1) * (far1 + far2) / 2 + abs(far2 - far1)
        + abs(target[2] - start[2]))    # 위아래로 가는 거리도 넣기
    # 손을 많이 돌려야 하면 그만큼 더 천천히
    n = int(max(length / SPEED, abs(angle - start_angle) / TURN, 0.5) * 60) + 1
    for i in range(1, n + 1):
        t = i / n
        t = t * t * (3 - 2 * t)         # 부드럽게 출발하고 부드럽게 멈추기
        # 많이 돌아갈수록 더 바깥으로 (반 바퀴면 BULGE만큼)
        far = far1 + (far2 - far1) * t \
            + BULGE * abs(way2 - way1) / pi * sin(pi * t)
        way = way1 + (way2 - way1) * t
        height = start[2] + (target[2] - start[2]) * t
        hand_angle = start_angle + (angle - start_angle) * t
        one_step(np.array([base_x + far * cos(way), far * sin(way),
            height]), grip)
    for _ in range(20):
        one_step(target, grip)

def holder_pos():
    return np.asarray(holder.get_world_pose()[0], dtype=float)

def holder_angle():
    w, x, y, z = np.asarray(holder.get_world_pose()[1], dtype=float)
    return atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

# ===== 7. 위치와 방향을 한 상자에 담기 =====
def pose(position, rotation):
    box = np.eye(4)
    box[:3, 3], box[:3, :3] = position, rotation
    return box

def holder_pose():
    w, x, y, z = np.asarray(holder.get_world_pose()[1], dtype=float)
    return pose(holder_pos(), np.array(Gf.Matrix3d(Gf.Quatd(w, x, y, z))).T)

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

# ===== 9. 한 번 해보기 (가장 중요!) =====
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

def practice(source, x, y, angle, grip_spot):      # 연습: 사진 없이 움직이며 명령만 적기
    global count, record
    reset_room(x, y, angle)
    first = holder_pos()
    pick = fit_to(source['pick'], source['holder'],
        first[0], first[1], holder_angle())
    pick = move_grip(pick, grip_spot)           # 잡을 때도
    place = move_grip(source['place'], grip_spot)       # 놓을 때도 똑같이
    count = 0
    record = {'command': [], 'hand_goal': []}
    swing(pick[0][0], OPEN, pick[0][1])         # 새 위치의 홀더 위로
    play(pick)                                  # 원본처럼 집어 들기
    lift = holder_pos()[2] - first[2]
    if lift > 0.04:
        swing(place[0][0], CLOSE, place[0][1])  # 둥글게 반대 테이블 위로
        play(place)                             # 원본처럼 내려놓기
    plan, record = record, None
    return success(lift), plan

def turned(a, b):                       # 두 방향이 몇 도 다른가
    return degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1) / 2, -1, 1)))

def measure(plan, x, y, angle):         # 적어둔 명령을 따라 하며 기울기 재기
    reset_room(x, y, angle)
    for _ in range(5):
        take_photos()
    first, highest = holder_pos()[2], 0.0
    before = goal_q.copy()
    seen, clip = [], []
    for k, line in enumerate(plan['command']):
        if k % 6 == 0:                  # 사진은 가끔만 (빨리 끝내려고)
            clip.append(take_photos()['HAND'])
        if line[7] < 0.02:              # 잡고 있을 때: 손에서 본 홀더의 방향
            seen.append(hand_state()[1].T @ holder_pose()[:3, :3])
        for i in (1, 2, 3):
            middle = before + (line[:7] - before) * i / 3
            motor.apply_action(ArticulationAction(
                joint_positions=np.r_[middle, line[7], line[7]]))
            world.step(render=False)
            world.step(render=False)
        before = line[:7]
        highest = max(highest, holder_pos()[2] - first)
    closing = turned(seen[0], seen[15])         # 집게를 닫는 동안 돌아간 각도
    seen = seen[15:]                            # 집게가 다 닫힌 뒤부터
    carrying = max(turned(seen[0], s) for s in seen)    # 들고 가며 돌아간 각도
    return success(highest), closing, carrying, clip

def job(name):                          # 이 번호는 어느 원본으로 어디에 할까
    number = int(name[4:])
    if name.startswith('demo'):
        return number - 1, *np.load(files[number - 1])['start']
    dice = np.random.default_rng(1000 + number)     # 4판과 같은 자리가 나옴
    x, y, angle = new_spot(dice)
    far = [np.hypot(*(s['holder'][:2, 3] - [x, y])) / 0.1
        + abs(turn_of(s['holder']) - radians(angle)) for s in sources]
    return int(dice.choice(np.argsort(far)[:3])), x, y, angle

# ===== 10. 자리마다 두 가지로 해보고 비교하기 =====
folder = f'{base}/grip_test5'
os.makedirs(folder, exist_ok=True)
rows, clips = [], []
for name in TESTS:
    source, x, y, angle = job(name)
    line_of_clips = []
    for force in FORCES:
        began = time.time()
        set_force(force)
        lifted, plan = practice(sources[source], x, y, angle, GRIP)
        ok, closing, carrying, clip = measure(plan, x, y, angle)
        rows.append((name, force, closing, carrying, ok))
        result = 'OK' if ok else 'FAIL'
        print(f'[자리] {name} {force:3.0f} N: 닫을 때 {closing:3.0f}도,'
            f' 옮길 때 {carrying:3.0f}도 {result} ({time.time() - began:.0f}초)',
            flush=True)
        small = []
        for img in clip:
            img = Image.fromarray(img).resize((200, 200))
            ImageDraw.Draw(img).text((6, 6),
                f'{name} {force:.0f}N {result}', fill=(255, 0, 0))
            small.append(np.asarray(img))
        line_of_clips.append(small)
    clips.append(line_of_clips)

with open(f'{folder}/grip5.csv', 'w') as f:
    f.write('name,force_n,closing_deg,carrying_deg,result\n')
    for name, force, closing, carrying, ok in rows:
        f.write(f'{name},{force:.0f},{closing:.1f},{carrying:.1f},'
            f'{"OK" if ok else "FAIL"}\n')

frames = []                             # 가로: 쥐는 힘, 세로: 자리 번호
for i in range(max(len(c) for row in clips for c in row)):
    frames.append(Image.fromarray(np.concatenate([
        np.concatenate([c[min(i, len(c) - 1)] for c in row], axis=1)
        for row in clips])))
frames[0].save(f'{folder}/grip5.gif', save_all=True, loop=0,
    append_images=frames[1:], duration=150)

for force in FORCES:
    mine = [r for r in rows if r[1] == force]
    print(f'[정리] {force:3.0f} N: 성공 {sum(r[4] for r in mine)}/{len(mine)},'
        f' 닫을 때 최대 {max(r[2] for r in mine):.0f}도,'
        f' 옮길 때 최대 {max(r[3] for r in mine):.0f}도,'
        f' 5도 넘게 돌아간 판 {sum(max(r[2], r[3]) > 5 for r in mine)}개', flush=True)
print('[정리] 시험 끝!', flush=True)
app.close()
