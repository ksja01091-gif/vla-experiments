"""One holder on an open tabletop, with Panda centered between both tables."""

from xml.etree.ElementTree import SubElement

import numpy as np
from robosuite.utils.placement_samplers import SequentialCompositeSampler, UniformRandomSampler

from .pick_place_battery_holder import PickPlaceBatteryHolderRightTable


ROBOT_BASE = (0.24, 0.0, 0.0)
TABLE_HALF = (0.226, 0.147, 0.020)
TABLE_LATERAL_OFFSET = 0.354


class PickPlaceBatteryHolderTwoTables(PickPlaceBatteryHolderRightTable):
    table_collision_geom = "xenoarm_opposite_table_collision"
    source_collision_geom = "xenoarm_source_table_collision"

    def _load_model(self):
        self.bin1_pos = np.array([ROBOT_BASE[0], TABLE_LATERAL_OFFSET, 0.80])
        self.bin2_pos = np.array([ROBOT_BASE[0], -TABLE_LATERAL_OFFSET, 0.80])
        super()._load_model()
        world = self.model.worldbody
        for body_name, collision_name in (
            ("bin1", self.source_collision_geom),
            ("bin2", self.table_collision_geom),
        ):
            body = world.find(f"./body[@name='{body_name}']")
            for geom in body.findall("geom"):
                if geom.get("type") == "box" and geom.get("pos") == "0 0 0":
                    geom.set("size", " ".join(map(str, TABLE_HALF)))
                    if geom.get("group") == "0":
                        geom.set("name", collision_name)
                elif geom.get("type") == "cylinder" and "_leg" in geom.get("name", ""):
                    x, y, z = map(float, geom.get("pos").split())
                    geom.set("pos", f"{np.copysign(0.18, x)} {np.copysign(0.11, y)} {z}")
                else:
                    body.remove(geom)

        external = world.find(".//camera[@name='agentview']")
        external.set("pos", "1.52 0 2.06")
        external.set("fovy", "49")
        SubElement(world, "camera", {
            "name": "station_overview", "pos": "0.24 0 2.45",
            "quat": "0.7071068 0 0 -0.7071068", "fovy": "48",
        })

    def _prepare_objects(self):
        self.robots[0].robot_model.set_base_xpos(np.asarray(ROBOT_BASE))
        super()._prepare_objects()

    def _get_placement_initializer(self):
        x, y, z = TABLE_HALF
        self.placement_initializer = SequentialCompositeSampler(name="SourceTableSampler")
        self.placement_initializer.append_sampler(UniformRandomSampler(
            name="CollisionObjectSampler", mujoco_objects=self.objects,
            x_range=(-x + 0.04, x - 0.04), y_range=(-y + 0.015, y - 0.015),
            rotation=(0, np.pi / 2), rotation_axis="z", ensure_object_boundary_in_range=True,
            ensure_valid_placement=True, reference_pos=self.bin1_pos, z_offset=z,
        ))
