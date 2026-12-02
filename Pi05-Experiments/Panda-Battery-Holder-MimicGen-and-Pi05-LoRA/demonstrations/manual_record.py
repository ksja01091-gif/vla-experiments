"""Collect operator-controlled source demonstrations in the two-table scene."""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from collect_source import DOWN, ENV, pose
from xenoarm.envs.robosuite_multi import RobosuiteMultiRobotEnv


class Recorder:
    def __init__(self, folder):
        self.folder = folder
        self.folder.mkdir(parents=True, exist_ok=True)
        self.env = RobosuiteMultiRobotEnv({**ENV, "resolution": 360})
        self.raw = self.env.raw
        self.robot = self.raw.robots[0]
        self.site = self.robot.gripper.important_sites["grip_site"]
        self.holder = self.raw.objects[0]
        self.body = self.raw.obj_body_id[self.holder.name]
        self.data = self.raw.sim.data
        existing = [int(p.stem.rsplit("-", 1)[-1]) for p in folder.glob("seed-*.npz")]
        self.reset(max(existing, default=19999) + 1)

    def reset(self, seed):
        self.seed = seed
        self.env.reset(seed)
        self.grip = -1
        self.lifted = self.saved = False
        self.lift_steps = 0
        current = self.data.get_site_xmat(self.site)
        self.yaw = np.arctan2(current[1, 0], current[0, 0]) - np.pi / 2
        self.object_height = float(self.data.body_xpos[self.body, 2])
        self.records = {key: [] for key in ("actions", "states", "eef_pose", "holder_pose", "target_pose", "lift")}

    @property
    def success(self):
        return self.lifted and self.env.success({"kind": "native"})

    def advance(self, direction, turn, fine=False, toggle=False, settle=False):
        if self.saved:
            raise ValueError("이미 저장됐어요. 다음 시작 위치를 누르세요.")
        direction = np.asarray(direction, dtype=np.float64)
        if direction.shape != (3,) or not np.isfinite(direction).all() or np.max(np.abs(direction)) > 1:
            raise ValueError("이동 입력을 확인해 주세요.")
        if turn not in (-1, 0, 1):
            raise ValueError("회전 입력을 확인해 주세요.")
        if toggle:
            self.grip *= -1
        count = 20 if settle else 12 if toggle else 3
        for _ in range(count):
            eef = pose(self.data.get_site_xpos(self.site), self.data.get_site_xmat(self.site))
            holder_pose = pose(self.data.body_xpos[self.body], self.data.body_xmat[self.body].reshape(3, 3))
            self.yaw += turn * (.012 if fine else .038)
            target_rotation = Rotation.from_rotvec([0, 0, self.yaw]).as_matrix() @ DOWN
            rotation_error = Rotation.from_matrix(target_rotation @ eef[:3, :3].T).as_rotvec()
            action = np.r_[direction * (.055 if fine else .24),
                           np.clip(rotation_error / .5, -.24, .24), self.grip]
            self.records["states"].append(self.raw.sim.get_state().flatten().copy())
            self.records["eef_pose"].append(eef)
            self.records["holder_pose"].append(holder_pose)
            self.records["actions"].append(action)
            self.records["lift"].append(int(self.lifted))
            self.env.step(action)
            controller = self.robot.controller
            self.records["target_pose"].append(pose(controller.goal_pos, controller.goal_ori))
            held = self.raw._check_grasp(self.robot.gripper, self.holder)
            raised = self.data.body_xpos[self.body, 2] >= self.object_height + .04
            self.lift_steps = self.lift_steps + 1 if held and raised else 0
            self.lifted |= self.lift_steps >= 3

    def save(self):
        if not self.success:
            raise ValueError("홀더를 들고 반대 테이블에 내려놓은 뒤 저장할 수 있어요.")
        path = self.folder / f"seed-{self.seed}.npz"
        with path.open("xb") as stream:
            np.savez_compressed(stream, **{key: np.asarray(items) for key, items in self.records.items()},
                                table_pose=pose(self.raw.right_table_top(), np.eye(3)))
        self.saved = True

    def snapshot(self):
        overview = self.raw.sim.render(camera_name="station_overview", width=360, height=360, depth=False)[::-1]
        outside, wrist = self.env.render().values()
        stream = BytesIO()
        Image.fromarray(np.concatenate((overview, outside, wrist), axis=1)).save(stream, format="JPEG", quality=77)
        return {
            "image": base64.b64encode(stream.getvalue()).decode(),
            "seed": self.seed, "steps": len(self.records["actions"]), "closed": self.grip == 1,
            "lifted": self.lifted, "placed": self.success, "saved": self.saved,
            "saved_count": sum(1 for _ in self.folder.glob("seed-*.npz")),
        }


def handler(recorder, origin):
    page = Path(__file__).with_name("manual_record.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data, status=200, mime="application/json"):
            if not isinstance(data, bytes):
                data = json.dumps(data, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", f"{mime}; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/":
                self.reply(page, mime="text/html")
            elif self.path == "/state":
                self.reply(recorder.snapshot())
            else:
                self.reply({"error": "Unknown path"}, 404)

        def do_POST(self):
            if self.headers.get("Origin") != origin or self.headers.get_content_type() != "application/json":
                self.reply({"error": "Use the local recording tab."}, 403)
                return
            try:
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 1024:
                    raise ValueError("Invalid request")
                message = json.loads(self.rfile.read(size))
                operation = message["operation"]
                if operation == "advance":
                    recorder.advance(message["direction"], message["turn"], fine=message["fine"])
                elif operation == "toggle":
                    recorder.advance([0, 0, 0], 0, toggle=True)
                elif operation == "settle":
                    recorder.advance([0, 0, 0], 0, settle=True)
                elif operation == "next":
                    recorder.reset(recorder.seed + 1)
                elif operation == "restart":
                    if recorder.saved:
                        raise ValueError("저장한 시범은 다음 위치에서 이어가세요.")
                    recorder.reset(recorder.seed)
                elif operation == "save":
                    recorder.save()
                else:
                    raise ValueError("Unknown operation")
                self.reply(recorder.snapshot())
            except (ValueError, KeyError, TypeError, FileExistsError) as exc:
                self.reply({"error": str(exc)}, 400)

        def log_message(self, format, *args):
            if len(args) > 1 and args[1] != "200":
                super().log_message(format, *args)

    return Handler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--port", type=int, default=8779)
    args = parser.parse_args()
    recorder = Recorder(args.folder)
    origin = f"http://127.0.0.1:{args.port}"
    print(f"Manual recording ready on {origin}", flush=True)
    with HTTPServer(("127.0.0.1", args.port), handler(recorder, origin)) as server:
        try:
            server.serve_forever()
        finally:
            recorder.env.close()
