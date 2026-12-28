# 그리퍼가 지금 얼마나 세게 쥐는지 읽어보기 (읽기만 함, 아무것도 바꾸지 않음)
from isaacsim import SimulationApp
app = SimulationApp({'headless': True})
import numpy as np
from isaacsim.core.api import World
from isaacsim.robot.manipulators.examples.franka import Franka

world = World(stage_units_in_meters=1.0)
robot = world.scene.add(Franka(prim_path='/World/Franka', name='franka'))
world.reset()
view = robot._articulation_view

names = list(robot.dof_names)
spring = np.asarray(view.get_gains()[0])[0]     # 용수철처럼 당기는 세기 (N/m)
limit = np.asarray(view.get_max_efforts())[0]   # 낼 수 있는 가장 큰 힘 (N)
half = 0.0336                                   # 홀더 폭의 절반 (m)
for name, k, top in zip(names, spring, limit):
    if 'finger' in name:
        print(f'[세기] {name}: 당기는 세기 {k:.0f} N/m, 한계 {top:.0f} N,'
            f' 홀더를 쥘 때 약 {min(k * half, top):.0f} N', flush=True)
print('[세기] 다 읽음', flush=True)
app.close()
