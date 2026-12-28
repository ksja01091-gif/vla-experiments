# 다시 틀어보기: 저장된 명령(command)만 로봇에게 그대로 주고, 또 성공하는지 보기
# (증강 데이터는 읽기만 함. 결과는 replay 폴더에 새로 저장)
# ===== 0. 내가 바꿔볼 숫자 (단위: 미터) =====
NUMBERS = range(5, 101, 5)       # 틀어볼 증강 번호: 5, 10, 15, ... 100
LOOK_AT = [0.40, 0, 0.90]        # 카메라가 바라볼 곳
CAMERA_SPOTS = {                 # 카메라를 세울 곳 [앞뒤, 좌우, 높이]
    'CAM1': [0.10, -1.15, 1.55],
    'CAM4': [0.10, 1.15, 1.55],
}

# ===== 1. Isaac Sim 켜고 도구 꺼내기 =====
from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
import os
import time
from math import cos, pi, radians, sin, sqrt, tan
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

# ===== 5. 카메라 2대: 집는 쪽과 놓는 쪽 =====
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
    change += rest @ (0.02 * (home - now))
    goal_q = goal_q + np.clip(change, -0.04, 0.04)
    goal_q = np.clip(goal_q, now - 0.12, now + 0.12)
    goal_q = np.clip(goal_q, LOW, HIGH)
    motor.apply_action(ArticulationAction(
        joint_positions=np.r_[goal_q, grip, grip]))
    world.step(render=False)
    world.step(render=False)

def holder_pos():
    return np.asarray(holder.get_world_pose()[0], dtype=float)

# ===== 7. 저장된 명령을 그대로 따라 하기 (가장 중요!) =====
base = os.path.expanduser('~/jungwon/battery_isaac')

def reset_room(x, y, angle):            # 증강할 때와 똑같이 처음 상태 만들기
    global goal_q, hand_angle
    hand_angle, goal_q = 0.0, home.copy()
    robot.set_joint_positions(np.r_[home, 0.04, 0.04])
    robot.set_joint_velocities(np.zeros(9))
    half = radians(angle) / 2
    holder.set_world_pose(np.array([x, y, 0.829]),
        np.array([cos(half), 0, 0, sin(half)]))
    holder.set_linear_velocity(np.zeros(3))
    holder.set_angular_velocity(np.zeros(3))
    rest_spot = hand_state()[0]
    for _ in range(60):
        one_step(rest_spot, 0.04)

def replay(number, shift=0.0, film=False):
    data = np.load(f'{base}/augmented/aug_{number:03d}.npz')
    command, old_hand = data['command'], data['hand']
    x, y, angle = data['start']
    # shift: 홀더를 일부러 옆으로 옮겨두기 (로봇에게는 안 알려줌)
    x += shift * sin(radians(angle))
    y -= shift * cos(radians(angle))
    reset_room(x, y, angle)
    first, highest, far, clip = holder_pos()[2], 0.0, 0.0, []
    for i, line in enumerate(command):
        far = max(far, np.linalg.norm(hand_state()[0] - old_hand[i][:3, 3]))
        if film and i % 12 == 0:
            clip.append(take_photos())
        # 여기에는 손 위치 계산도, 홀더 위치도 없음. 적힌 관절 각도만 줌
        motor.apply_action(ArticulationAction(
            joint_positions=np.r_[line[:7], line[7], line[7]]))
        for _ in range(6):              # 1/20초 동안 같은 명령 유지
            world.step(render=False)
        highest = max(highest, holder_pos()[2] - first)
    last = holder_pos()
    ok = (highest > 0.04 and abs(last[0] - 0.24) < 0.226
        and abs(last[1] + 0.354) < 0.147 and abs(last[2] - 0.828) < 0.01)
    moved = np.linalg.norm(last - data['holder'][-1][:3, 3])
    return ok, far * 1000, moved * 1000, clip

# ===== 8. 하나씩 틀어보고 결과 적기 =====
folder = f'{base}/replay'
os.makedirs(folder, exist_ok=True)
rows, clips = ['aug,result,hand_diff_mm,holder_end_diff_mm'], []

def add_clip(shots, text):
    clip = []
    for shot in shots:
        img = Image.fromarray(np.concatenate([shot['CAM4'], shot['CAM1']]))
        img = img.resize((200, 400))
        ImageDraw.Draw(img).text((6, 6), text, fill=(255, 0, 0))
        clip.append(np.asarray(img))
    clips.append(clip)

take_photos()
good = 0
for number in NUMBERS:
    began = time.time()
    ok, far, moved, shots = replay(number, film=len(clips) < 9)
    result = 'OK' if ok else 'FAIL'
    good += ok
    rows.append(f'{number},{result},{far:.1f},{moved:.1f}')
    print(f'증강 {number}번  {result}  손 차이 최대 {far:.1f} mm'
        f'  홀더 마지막 자리 차이 {moved:.1f} mm'
        f'  {time.time() - began:.0f}초', flush=True)
    if shots:
        add_clip(shots, f'{number} {result}')

# 일부러 홀더를 10cm 옮기기: 두뇌가 없으니 허공을 잡고 FAIL이 나와야 정상
ok, _, _, shots = replay(5, shift=0.10, film=True)
result = 'OK' if ok else 'FAIL'
rows.append(f'5_moved_10cm,{result},,')
add_clip(shots, f'5 moved {result}')
open(f'{folder}/replay.csv', 'w').write('\n'.join(rows) + '\n')

clips += [[np.zeros_like(clips[0][0])]] * (-len(clips) % 5)
frames = []
for i in range(max(len(c) for c in clips)):
    now = [c[min(i, len(c) - 1)] for c in clips]
    frames.append(Image.fromarray(np.concatenate([
        np.concatenate(now[k:k + 5], axis=1)
        for k in range(0, len(now), 5)])))
frames[0].save(f'{folder}/replay.gif', save_all=True, loop=0,
    append_images=frames[1:], duration=300)

print(f'다시 틀어보기 끝! {len(NUMBERS)}개 중 {good}개 성공')
print(f'홀더를 10cm 옮긴 시험: {result} (FAIL이 정상)')
app.close()
