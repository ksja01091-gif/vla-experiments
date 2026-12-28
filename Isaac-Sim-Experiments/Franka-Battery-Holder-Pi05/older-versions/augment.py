# 증강: 원본 시범 10개의 손동작을 새 위치와 각도에 맞게 옮겨 다시 실행하기
# ===== 0. 내가 바꿔볼 숫자 (단위: 미터) =====
HOW_MANY = 100                   # 성공한 증강 시범을 몇 개 모을까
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
    world.step(render=False)
    world.step(render=False)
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
print(f'원본 {len(sources)}개를 읽음', flush=True)

# ===== 9. 증강 한 번 (가장 중요!) =====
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

def play(path):                         # 옮긴 손동작을 그대로 따라 하기
    global hand_angle
    old_spot, old_turn, _ = path[0]
    for spot, turn, grip in path[1:]:
        for i in (1, 2, 3):
            hand_angle = old_turn + (turn - old_turn) * i / 3
            one_step(old_spot + (spot - old_spot) * i / 3, grip)
        old_spot, old_turn = spot, turn

def one_augment(source, x, y, angle):
    global goal_q, count, hand_angle, record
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
    for _ in range(5):
        take_photos()

    first = holder_pos()
    pick = fit_to(source['pick'], source['holder'],
        first[0], first[1], holder_angle())
    place = source['place']

    count = 0
    record = {name: [] for name in [*cameras, 'joints', 'hand',
        'holder', 'command', 'hand_goal']}
    move(pick[0][0], OPEN, angle=pick[0][1])    # 새 위치의 홀더 위로
    play(pick)                                  # 원본처럼 집어 들기
    lifted = holder_pos()[2] - first[2] > 0.04
    if lifted:
        move(np.array([0.62, 0, 1.0]), CLOSE)   # 가운데로
        move(place[0][0], CLOSE, angle=place[0][1])  # 반대 테이블 위로
        play(place)                             # 원본처럼 내려놓기

    last = holder_pos()
    placed = (lifted and abs(last[0] - 0.24) < 0.226
        and abs(last[1] + 0.354) < 0.147
        and abs(last[2] - 0.828) < 0.01)
    done, record = record, None
    n = len(done['command'])
    return placed, {k: np.array(v[:n]) for k, v in done.items()}

# ===== 10. 성공한 것이 HOW_MANY개가 될 때까지 반복 =====
folder = f'{base}/augmented'
os.makedirs(folder, exist_ok=True)
note = f'{folder}/list.csv'             # 시도한 것을 모두 적는 표
rows = []
if os.path.exists(note):                # 전에 하다 멈췄으면 이어서 하기
    rows = open(note).read().split()[1:]
else:
    open(note, 'w').write('try,source,x,y,angle,result\n')
tries = len(rows)
good = sum(r.endswith('OK') for r in rows)
limit = tries + 3 * (HOW_MANY - good) + 5

def save_gif(clips):                    # 처음 10개까지 한 화면에 모으기
    clips = clips + [[np.zeros_like(clips[0][0])]] * (-len(clips) % 5)
    frames = []
    for i in range(max(len(c) for c in clips)):
        now = [c[min(i, len(c) - 1)] for c in clips]
        frames.append(Image.fromarray(np.concatenate([
            np.concatenate(now[k:k + 5], axis=1)
            for k in range(0, len(now), 5)])))
    frames[0].save(f'{folder}/augmented.gif', save_all=True, loop=0,
        append_images=frames[1:], duration=150)

clips = []
while good < HOW_MANY and tries < limit:
    if tries >= 10 and good < tries * 0.3:
        print('실패가 너무 많아서 멈춤', flush=True)
        break
    tries += 1
    dice = np.random.default_rng(1000 + tries)
    x, y, angle = new_spot(dice)
    # 새 위치와 비슷한 원본 3개 중에서 하나 고르기
    far = [np.hypot(*(s['holder'][:2, 3] - [x, y])) / 0.1
        + abs(turn_of(s['holder']) - radians(angle)) for s in sources]
    pick_one = int(dice.choice(np.argsort(far)[:3]))
    began = time.time()
    placed, data = one_augment(sources[pick_one], x, y, angle)
    result = 'OK' if placed else 'FAIL'
    if placed:
        good += 1
        np.savez_compressed(f'{folder}/aug_{good:03d}.npz',
            start=[x, y, angle], source=pick_one + 1, **data)
    with open(note, 'a') as f:
        f.write(f'{tries},{pick_one + 1},{x:.3f},{y:.3f},'
            f'{angle:.1f},{result}\n')
    print(f'시도 {tries}  원본 {pick_one + 1}번으로  위치 [{x:.3f}, {y:.3f}]'
        f'  각도 {angle:.0f}도  {result}  (성공 {good}/{HOW_MANY})'
        f'  {time.time() - began:.0f}초', flush=True)
    if len(clips) < 10:
        clip = []
        for a, b in zip(data['CAM4'][::6], data['CAM1'][::6]):
            img = Image.fromarray(np.concatenate([a, b]))
            img = img.resize((200, 400))
            ImageDraw.Draw(img).text((6, 6), f'{tries} {result}',
                fill=(255, 0, 0))
            clip.append(np.asarray(img))
        clips.append(clip)
        if len(clips) == 10:
            save_gif(clips)

if clips:
    save_gif(clips)
print(f'증강 끝! {tries}번 시도해서 {good}개 성공', flush=True)
app.close()
