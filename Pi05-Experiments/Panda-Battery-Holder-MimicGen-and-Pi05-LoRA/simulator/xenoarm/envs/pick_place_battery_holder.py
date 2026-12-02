"""One empty, 18-opening battery holder on the original right-table arena."""

from math import cos, pi, sin, sqrt, tan
from xml.etree.ElementTree import Element

from robosuite.models.objects import CompositeObject
from robosuite.models.tasks import ManipulationTask

from .pick_place_right_table import PickPlaceRightTable


HOLDER_MASS_KG = 0.050
CELL_PITCH_M = 0.024
OPENING_DIAMETER_M = 0.022
RING_WALL_M = 0.0018
RING_HEIGHT_M = 0.009
POST_HEIGHT_M = 0.007
RING_SEGMENTS = 12


def battery_holder():
    # Three staggered rows of six openings. Each hole has real collision clearance.
    inner = OPENING_DIAMETER_M / 2
    outer = inner + RING_WALL_M
    ring_center = (inner + outer) / 2
    row_pitch = CELL_PITCH_M * sqrt(3) / 2
    half_height = (RING_HEIGHT_M + POST_HEIGHT_M) / 2
    ring_z = RING_HEIGHT_M / 2 - half_height
    segment_half_length = outer * tan(pi / RING_SEGMENTS)
    types, sizes, locations, quaternions = [], [], [], []

    for row in range(3):
        for col in range(6):
            x = (col - 2.75 + 0.5 * (row % 2)) * CELL_PITCH_M
            y = (row - 1) * row_pitch
            for segment in range(RING_SEGMENTS):
                angle = 2 * pi * segment / RING_SEGMENTS
                types.append("box")
                sizes.append((RING_WALL_M / 2, segment_half_length, RING_HEIGHT_M / 2))
                locations.append((x + ring_center * cos(angle), y + ring_center * sin(angle), ring_z))
                quaternions.append((cos(angle / 2), 0, 0, sin(angle / 2)))
            if row in (0, 2) and col in (0, 5):
                types.append("cylinder")
                sizes.append((0.0022, POST_HEIGHT_M / 2))
                locations.append((x, y + (row - 1) * ring_center, half_height - POST_HEIGHT_M / 2))
                quaternions.append(None)

    half_size = (2.75 * CELL_PITCH_M + outer + 0.001, row_pitch + outer + 0.002, half_height)
    holder = CompositeObject(
        name="BatteryHolder", total_size=half_size,
        geom_types=types, geom_sizes=sizes, geom_locations=locations, geom_quats=quaternions,
        rgba=(0.12, 0.13, 0.14, 1), locations_relative_to_center=True,
    )
    x, y, z = half_size
    inertia = tuple(HOLDER_MASS_KG * squared_sum / 3 for squared_sum in (
        y*y + z*z, x*x + z*z, x*x + y*y,
    ))
    holder.get_obj().insert(0, Element("inertial", {
        "pos": f"{-CELL_PITCH_M / 12} 0 {ring_z}",
        "mass": str(HOLDER_MASS_KG),
        "diaginertia": " ".join(map(str, inertia)),
    }))
    return holder


class PickPlaceBatteryHolderRightTable(PickPlaceRightTable):
    def _prepare_objects(self):
        arena = self.model.mujoco_arena
        self.objects = [battery_holder()]
        self.visual_objects = []
        self.obj_names = [self.objects[0].name]
        self.object_to_id = {"batteryholder": 0}
        self.model = ManipulationTask(
            mujoco_arena=arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.objects,
        )
        self._get_placement_initializer()
