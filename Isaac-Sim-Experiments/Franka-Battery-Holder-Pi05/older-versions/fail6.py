# 2판 로봇이 실패한 자리만 다시 시켜 보고, 왜 실패했는지 재기 (eval6의 점수는 안 바꿈)
# 쓰는 법:  python fail6.py 24000     (24000번 배운 로봇이 실패한 자리들)
# ===== 0. 내가 정한 숫자 =====
import sys
if len(sys.argv) != 2:
    sys.exit('python fail6.py 24000')
MODEL, STEP = 2, int(sys.argv[1])
sys.argv = sys.argv[:1]                 # Isaac Sim이 이 숫자를 읽지 않게
GRIP = -0.004                    # 시범이 홀더를 잡은 곳 (m, 빗나간 거리를 잴 때 기준)
STILL = 0.015                    # 손이 이 거리 안에서만 맴돌면 멈춘 것 (m)
OLD_LIMIT = 500                  # 원래 시험의 제한 시간 (25초)
USE = 10                         # 명령을 몇 개 쓰고 다시 생각할까 (10 = 0.5초)
LIMIT = 800                      # 이번에는 40초까지 기다려 보기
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
import subprocess
base = os.path.expanduser('~/jungwon/battery_isaac')
memo = f'{base}/' + {1: 'pi05_110', 2: 'pi05b_110'}[MODEL] + f'/memo_{STEP}.pt'
if not os.path.exists(memo):
    sys.exit(f'배운 파일이 없음: {memo}')
old = f'{base}/eval6/{MODEL}_{STEP}/result.csv'         # 원래 시험의 점수표 (읽기만 함)
if not os.path.exists(old):
    sys.exit(f'점수표가 없음: {old}')
rows = [r.split(',') for r in open(old).read().splitlines()[1:]]
FAILED = {int(r[0]): r[4] for r in rows if r[4] != '성공'}   # 실패한 번호와 그때 결과
clean = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'LD_LIBRARY_PATH')}
brain = subprocess.Popen(
    [os.path.expanduser('~/jungwon/miniconda3/envs/pi05/bin/python'),
    f'{base}/think6.py', str(MODEL), str(STEP)], env=clean,
    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(f'{base}/fail6_think.txt', 'w'))

# ===== 1-2. Isaac Sim 켜고 도구 꺼내기 =====
from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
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

def holder_pos():
    return np.asarray(holder.get_world_pose()[0], dtype=float)

def set_force(newton):                  # 집게의 가장 큰 힘만 바꾸고, 잘 바뀌었는지 읽기
    finger = list(robot.dof_names).index('panda_finger_joint1')
    want = np.asarray(view.get_max_efforts()).copy()    # 관절 9개의 힘을 모두 읽고
    want[0][finger] = newton                            # 집게 것만 바꿔서
    view.set_max_efforts(want)                          # 다시 넣기
    now = np.asarray(view.get_max_efforts())
    if np.abs(now - want).max() > 0.5:
        raise SystemExit(f'[정리] 힘이 안 바뀜! 넣은 값 {want[0]}, 읽은 값 {now[0]}')

set_force(FORCE)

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

# ===== 8. π0.5에게 물어보기 =====
def read(size):                         # 답이 다 올 때까지 읽기
    data = b''
    while len(data) < size:
        more = brain.stdout.read(size - len(data))
        if not more:
            print('멈춤: π0.5 쪽이 꺼짐. fail6_think.txt를 보기', flush=True)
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

# ===== 9. 한 곳에서 다시 해 보며 매 순간 적기 =====
def holder_way():                       # 홀더의 긴 방향 (위에서 본 것)
    w, x, y, z = np.asarray(holder.get_world_pose()[1], dtype=float)
    return np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z)])

def one_test(number, x, y, angle):
    reset_room(x, y, angle)
    for _ in range(5):
        take_photos()
    first, highest, calm = holder_pos()[2], 0.0, 0
    before, clip = goal_q.copy(), []
    log = {'hand': [], 'hand_way': [], 'holder': [], 'holder_way': [], 'grip': [], 'fingers': []}
    for k in range(LIMIT):
        photos = take_photos()          # 시범 때처럼 매번 찍어야 잔상이 안 남음
        if k % USE == 0:                # 0.5초마다 다시 보고 다시 생각하기
            plan = ask(photos, number * 1000 + k)
            clip.append(np.concatenate([photos[c] for c in ('CAM4', 'HAND', 'CAM1')]))
        line = plan[k % USE]
        arm = np.clip(line[:7], LOW, HIGH)
        grip = 0.04 if line[7] > 0.02 else 0.0  # 집게는 벌리기 아니면 오므리기
        tip, R = hand_state()
        fingers = np.asarray(robot.get_joint_positions())[7:].min()
        for name, value in zip(log, (tip, R[:2, 0], holder_pos(), holder_way(), grip, fingers)):
            log[name].append(np.array(value))
        for i in (1, 2, 3):             # 시범을 찍을 때와 똑같이 3번에 나눠 가기
            middle = before + (arm - before) * i / 3
            motor.apply_action(ArticulationAction(
                joint_positions=np.r_[middle, grip, grip]))
            world.step(render=False)
            world.step(render=False)
        before = arm
        highest = max(highest, holder_pos()[2] - first)
        fingers = np.asarray(robot.get_joint_positions())[7:].min()
        calm = calm + 1 if success(highest) and fingers > 0.037 else 0
        if calm >= 20:
            break
    return calm >= 20, highest, k + 1, clip, {n: np.array(v) for n, v in log.items()}

# ===== 9-2. 왜 실패했는지 재기 (가장 중요!) =====
def longest(hand):                      # 손이 한곳에 가장 오래 머문 때 (시작, 길이)
    best = (0, 0)
    for i in range(len(hand)):
        far = np.linalg.norm(hand[i:] - hand[i], axis=1) > STILL
        stay = int(np.argmax(far)) if far.any() else len(far)
        best = max(best, (stay, -i))    # 같으면 먼저 멈춘 쪽
    return -best[1], best[0]

def why(done, highest, used, log):
    closed = np.where(log['grip'] < 0.02)[0]
    along = side = turn = close_at = float('nan')
    if len(closed):                     # 집게를 처음 닫는 순간, 얼마나 빗나갔나
        c = closed[0]
        close_at, way = c / 20, log['holder_way'][c]
        way = way / np.linalg.norm(way)
        gap = log['hand'][c][:2] - log['holder'][c][:2]
        along = (gap @ way - GRIP) * 100                    # 긴 방향 (cm)
        side = (gap @ [-way[1], way[0]]) * 100              # 짧은 방향 (cm)
        h = log['hand_way'][c]
        turn = degrees(atan2(way[0] * h[1] - way[1] * h[0], way @ h))
        turn = (turn + 90) % 180 - 90                       # 홀더는 반 바퀴 돌아도 같은 방향
    start, still = longest(log['hand'])                     # 가장 오래 멈춘 때
    if done and used <= OLD_LIMIT:
        result = '이번엔 성공'
    elif done:
        result = '늦었지만 성공'
    elif highest <= 0.04:
        result = '못 집음'
    else:                               # 들었는데, 끝날 때 아직 손에 있나
        near = np.linalg.norm(log['hand'][-1] - log['holder'][-1]) < 0.06
        result = '아직 들고 있음' if near else '떨어뜨림'
    return [result, used / 20, close_at, along, side, turn, start / 20, still / 20]

# ===== 10. 실패한 자리를 모두 다시 해 보기 =====
folder = f'{base}/fail6/{MODEL}_{STEP}'
os.makedirs(folder, exist_ok=True)
note = f'{folder}/why.csv'
open(note, 'w').write('number,x,y,angle,before,now,seconds,close_at,'
    'along_cm,side_cm,turn_deg,still_from,still_seconds\n')
if read(5) != b'ready':
    sys.exit('멈춤: π0.5 쪽 답이 이상함')
print(f'{STEP}번 배운 로봇이 실패한 {len(FAILED)}곳을 다시 하기', flush=True)

def save_gif(clips):                    # 모두 한 화면에 모으기
    clips = clips + [[np.zeros_like(clips[0][0])]] * (-len(clips) % 4)
    frames = [Image.fromarray(np.concatenate([np.concatenate(
        [c[min(i, len(c) - 1)] for c in clips[k:k + 4]], axis=1)
        for k in range(0, len(clips), 4)])) for i in range(max(map(len, clips)))]
    frames[0].save(f'{folder}/fail.gif', save_all=True, loop=0,
        append_images=frames[1:], duration=300)

clips = []
for number, last in FAILED.items():
    began = time.time()
    x, y, angle = new_spot(np.random.default_rng(5000 + number))    # 원래 시험과 같은 자리
    done, highest, used, clip, log = one_test(number, x, y, angle)
    row = why(done, highest, used, log)
    np.savez_compressed(f'{folder}/spot_{number:02d}.npz', **log)
    with open(note, 'a') as f:
        f.write(f'{number},{x:.3f},{y:.3f},{angle:.1f},{last},{row[0]},'
            + ','.join(f'{v:.1f}' for v in row[1:]) + '\n')
    print(f'{number}번 자리  [{last}] → [{row[0]}] {row[1]:.1f}초'
        f'  | 닫을 때 빗나감: 길게 {row[3]:.1f} cm, 옆으로 {row[4]:.1f} cm, {row[5]:.0f}도'
        f'  | 가장 오래 멈춤: {row[6]:.1f}초부터 {row[7]:.1f}초 동안'
        f'  ({time.time() - began:.0f}초 걸림)', flush=True)
    small = []
    for k, photo in enumerate(clip):
        img = Image.fromarray(photo).resize((200, 600))
        ImageDraw.Draw(img).text((6, 6), f'{number}  {k * USE / 20:.1f}s', fill=(255, 0, 0))
        small.append(np.asarray(img))
    clips.append(small)
    save_gif(clips)
print('다시 보기 끝!', flush=True)
brain.stdin.close()
app.close()
