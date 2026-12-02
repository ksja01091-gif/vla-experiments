"""Evaluation-only four-object placement onto a flat destination table."""

import numpy as np
from robosuite.environments.manipulation.pick_place import PickPlace


class PickPlaceRightTable(PickPlace):
    table_collision_geom = "xenoarm_right_table_collision"
    placement_hold_steps = 10

    def _load_model(self):
        super()._load_model()
        self._prepare_objects()
        right = self.model.worldbody.find("./body[@name='bin2']")
        if right is None:
            raise RuntimeError("PickPlace arena is missing the right-hand surface")
        floor = [
            geom for geom in right.findall("geom")
            if geom.get("type") == "box" and geom.get("pos") == "0 0 0"
        ]
        if len(floor) != 2 or {geom.get("group") for geom in floor} != {"0", "1"}:
            raise RuntimeError("Expected the right-hand surface's collision and visual floor")
        for geom in right.findall("geom"):
            if geom in floor:
                if geom.get("group") == "0":
                    geom.set("name", self.table_collision_geom)
            elif geom.get("type") == "box":
                right.remove(geom)

        # The original task uses visual-only object copies as destination hints.
        # Retain their bodies and sampler entries to keep reset layouts paired.
        for visual in self.visual_objects:
            body = self.model.worldbody.find(f".//body[@name='{visual.root_body}']")
            if body is None:
                raise RuntimeError(f"Expected destination hint {visual.root_body}")
            for geom in body.iter("geom"):
                geom.set("group", "5")
                geom.set("rgba", "0 0 0 0")

    def _prepare_objects(self):
        """Keep the stock PickPlace objects unless the task supplies a replacement."""

    def _setup_references(self):
        super()._setup_references()
        self._right_table_id = self.sim.model.geom_name2id(self.table_collision_geom)

    def right_table_top(self):
        center = self.sim.data.geom_xpos[self._right_table_id].copy()
        center[2] += self.sim.model.geom_size[self._right_table_id, 2]
        return center

    def right_table_placements(self):
        data = self.sim.data
        center = data.geom_xpos[self._right_table_id]
        half_widths = self.sim.model.geom_size[self._right_table_id, :2]
        supporting = set()
        for contact in data.contact[:data.ncon]:
            if contact.geom1 == self._right_table_id:
                supporting.add(contact.geom2)
            elif contact.geom2 == self._right_table_id:
                supporting.add(contact.geom1)

        placed = {}
        for obj in self.objects:
            body = self.obj_body_id[obj.name]
            position = data.body_xpos[body]
            placed[obj.name.lower()] = bool(
                supporting.intersection(self.obj_geom_id[obj.name])
                and np.all(np.abs(position[:2] - center[:2]) <= half_widths)
                and not self._check_grasp(self.robots[0].gripper, obj)
            )
        return placed

    def _check_success(self):
        placed = self.right_table_placements()
        return bool(placed) and all(placed.values())
