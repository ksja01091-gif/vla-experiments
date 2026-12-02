"""Panda-scale loading station with two supply totes and two conveyor lanes."""

from xml.etree.ElementTree import SubElement

import numpy as np
from robosuite.utils.placement_samplers import UniformRandomSampler

from .pick_place_battery_holder import PickPlaceBatteryHolderRightTable


ROBOT_BASE = (0.24, 0.0, 0.0)
SUPPLY_CENTER = (0.22, 0.488, 0.80)
TARGET_CENTER = (0.24, 0.260, 0.80)
SOURCE_HALF = (0.157, 0.109, 0.020)
BELT_HALF = (0.225, 0.088, 0.020)
TOTE_GREEN = "0.21 0.44 0.31 1"
FRAME_DARK = "0.11 0.14 0.15 1"


def vector(values):
    return " ".join(str(value) for value in values)


def box(body, name, position, half_size, color, *, collision=True):
    shape = {"type": "box", "pos": vector(position), "size": vector(half_size)}
    SubElement(body, "geom", {
        **shape, "name": f"{name}_visual", "rgba": color,
        "group": "1", "contype": "0", "conaffinity": "0",
    })
    if collision:
        SubElement(body, "geom", {
            **shape, "name": f"{name}_collision", "group": "0",
            "friction": "1 0.005 0.0001",
        })


def supply_tote(body, prefix):
    length, width, depth = SOURCE_HALF
    box(body, f"{prefix}_floor", (0, 0, 0), SOURCE_HALF, "0.31 0.55 0.42 1")
    for sign, side in ((-1, "minus"), (1, "plus")):
        box(body, f"{prefix}_{side}_long", (0, sign * width, 0.042),
            (length, 0.008, 0.025), TOTE_GREEN)
        box(body, f"{prefix}_{side}_end", (sign * length, 0, 0.042),
            (0.008, width, 0.025), TOTE_GREEN)
    box(body, f"{prefix}_pedestal", (0, 0, -0.41), (0.11, 0.08, 0.38), FRAME_DARK, collision=False)


def conveyor(body, prefix, accent, surface):
    length, width, _ = BELT_HALF
    box(body, f"{prefix}_belt", (0, 0, 0), BELT_HALF, surface)
    box(body, f"{prefix}_frame", (0, 0, -0.046), (length + 0.014, width + 0.012, 0.024),
        FRAME_DARK, collision=False)
    for sign, side in ((-1, "minus"), (1, "plus")):
        box(body, f"{prefix}_{side}_trim", (0, sign * (width + 0.008), -0.003),
            (length, 0.006, 0.016), accent, collision=False)
        box(body, f"{prefix}_{side}_support", (sign * 0.17, 0, -0.42),
            (0.025, 0.070, 0.37), FRAME_DARK, collision=False)
    for index in range(1, 9):
        x = -length + index * 2 * length / 9
        box(body, f"{prefix}_tread{index}", (x, 0, 0.0202),
            (0.001, width - 0.002, 0.0002), "0.20 0.37 0.19 1", collision=False)


class PickPlaceBatteryHolderConveyor(PickPlaceBatteryHolderRightTable):
    table_collision_geom = "p_belt_collision"
    other_belt_geom = "n_belt_collision"

    def _load_model(self):
        self.bin1_pos = np.asarray(SUPPLY_CENTER)
        self.bin2_pos = np.asarray(TARGET_CENTER)
        super()._load_model()
        world = self.model.worldbody
        p_supply, p_belt = (world.find(f"./body[@name='{name}']") for name in ("bin1", "bin2"))
        for body in (p_supply, p_belt):
            for geom in body.findall("geom"):
                body.remove(geom)
        n_supply_pos = (SUPPLY_CENTER[0], -SUPPLY_CENTER[1], SUPPLY_CENTER[2])
        n_belt_pos = (TARGET_CENTER[0], -TARGET_CENTER[1], TARGET_CENTER[2])
        n_supply = SubElement(world, "body", {"name": "n_supply", "pos": vector(n_supply_pos)})
        n_belt = SubElement(world, "body", {"name": "n_conveyor", "pos": vector(n_belt_pos)})
        supply_tote(p_supply, "p_tote")
        supply_tote(n_supply, "n_tote")
        conveyor(p_belt, "p", "0.66 0.69 0.25 1", "0.32 0.53 0.27 1")
        conveyor(n_belt, "n", "0.32 0.42 0.45 1", "0.28 0.45 0.25 1")
        agentview = world.find(".//camera[@name='agentview']")
        agentview.set("pos", "1.58 0 2.10")
        agentview.set("fovy", "51")
        SubElement(world, "camera", {
            "name": "station_overview", "pos": "0.24 0 2.45",
            "quat": "0.7071068 0 0 -0.7071068", "fovy": "48",
        })

    def _prepare_objects(self):
        self.robots[0].robot_model.set_base_xpos(np.asarray(ROBOT_BASE))
        super()._prepare_objects()

    def _get_placement_initializer(self):
        from robosuite.utils.placement_samplers import SequentialCompositeSampler

        self.placement_initializer = SequentialCompositeSampler(name="BatterySupplySampler")
        self.placement_initializer.append_sampler(UniformRandomSampler(
            name="CollisionObjectSampler", mujoco_objects=self.objects,
            x_range=(-0.110, 0.110), y_range=(-0.106, 0.106),
            rotation=(0, np.pi / 2), rotation_axis="z", ensure_object_boundary_in_range=True,
            ensure_valid_placement=True, reference_pos=self.bin1_pos, z_offset=SOURCE_HALF[2],
        ))
