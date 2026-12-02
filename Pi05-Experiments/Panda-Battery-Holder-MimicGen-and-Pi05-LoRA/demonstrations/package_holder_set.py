"""Check action / RGB alignment, make a replay preview, and package the ten demos."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import h5py
import numpy as np
from PIL import Image, ImageDraw
from collect_source import INSTRUCTION


def frame(image, size):
    return Image.fromarray(image[::-1, ::-1]).resize(size, Image.Resampling.NEAREST)


def main(root):
    dataset = root / "dataset"
    meta = json.loads((dataset / "manifest.json").read_text())
    rows = meta["episodes"]
    assert len(rows) == len({r["seed"] for r in rows}) == 10
    xy = np.array([r["object_start_m"][:2] for r in rows])
    distance = np.linalg.norm(xy[:, None] - xy[None, :], axis=-1)
    np.fill_diagonal(distance, np.inf)
    assert distance.min() > .001
    meta["closest_pair_xy_m"] = float(distance.min())
    meta["total_steps"] = sum(r["steps"] for r in rows)
    meta["instruction"] = INSTRUCTION
    standalone = root / "Panda_Holder_10_MimicGen_Sources.hdf5"
    if standalone.is_file():
        shutil.copyfile(standalone, dataset / "mimicgen_sources.hdf5")
    independent = root / "fresh_replay.json"
    if independent.is_file():
        shutil.copyfile(independent, dataset / "independent_replay.json")
    with h5py.File(dataset / "mimicgen_sources.hdf5", "r") as mg:
        for i, row in enumerate(rows):
            file = f'seed-{row["seed"]}'
            with np.load(dataset / "sources" / f"{file}.npz") as src, h5py.File(dataset / "rgb" / f"{file}.h5") as h:
                demo = mg[f"data/demo_{i}"]
                assert demo.attrs["source_file"] == file + ".npz"
                np.testing.assert_array_equal(src["actions"], demo["actions"][:])
                for k in ["agentview", "robot0_eye_in_hand"]:
                    assert h[k].shape == (row["steps"], 128, 128, 3)
                    assert h[k][0].std() > 1 and np.any(h[k][0] != h[k][-1])
    (dataset / "manifest.json").write_text(json.dumps(meta, indent=2))
    row = rows[0]
    file = f'seed-{row["seed"]}'
    with h5py.File(dataset / "rgb" / f"{file}.h5") as h:
        cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", "512x288", "-framerate", str(int(row["control_hz"])), "-i", "-",
               "-filter_threads", "1", "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(root / "demo01.mp4")]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            for t in range(row["steps"]):
                canvas = Image.new("RGB", (512, 288), "#152229")
                for j, cam in enumerate(["agentview", "robot0_eye_in_hand"]):
                    canvas.paste(frame(h[cam][t], (256, 256)), (256*j, 32))
                draw = ImageDraw.Draw(canvas)
                draw.text((8, 9), f'External  |  step {t+1}/{row["steps"]}', fill="white")
                draw.text((264, 9), "Wrist", fill="white")
                enc.stdin.write(canvas.tobytes())
            enc.stdin.close()
            if enc.wait():
                raise RuntimeError("preview encoding failed")
    (dataset / "README.txt").write_text(
        "Panda 배터리 홀더 | 두 테이블 집어서 옮기기 | 스크립트 생성 원본 시범 10판\n"
        "한 판에는 홀더 하나가 있고, 각 판에서 홀더의 시작 위치가 달라집니다. 길이 단위는 m, 좌표는 시뮬레이터 월드 좌표입니다.\n"
        "사람 직접 조종 0판. 물리 시뮬레이터가 제공하는 홀더 위치·방향을 알고 있는 제어 스크립트로 생성했습니다.\n"
        "집기는 잡은 상태에서 초기보다 4cm 이상 올라간 상태가 3스텝 연속 유지됨을 뜻합니다.\n"
        "놓기는 홀더를 놓고 반대 테이블 범위 안에서 상판과 접촉한 상태가 10스텝 연속 유지됨을 뜻합니다.\n"
        "episodes.csv: 시범 위치와 스텝 수. manifest.json: 생성 방식, 전체 시도 수, 세부 판정과 재생 오차.\n"
        "sources/seed-*.npz: 행동(T,7), 행동 전 시뮬레이터 상태, 말단·홀더·목표 포즈, 집기 완료 신호.\n"
        "rgb/seed-*.h5: 같은 번호 NPZ의 행동 t 직전의 외부(agentview)·손목(robot0_eye_in_hand) RGB와 관절·그리퍼 상태.\n"
        "RGB는 robosuite 기본 관측 방향입니다. 미리보기는 프로젝트 뷰어에 맞춰 가로·세로를 뒤집었습니다.\n"
        "mimicgen_sources.hdf5: MimicGen 증강용 원본 10판, data/demo_0 ~ demo_9 순서.\n"
        "각 판은 같은 시드에서 저장한 행동을 다시 실행해 검증했습니다. 성공 시범만 골랐으므로 모델 평가 성공률로 해석할 수 없습니다.\n",
        encoding="utf-8")
    with zipfile.ZipFile(root / "Panda_BatteryHolder_10_Scripted_Demos.zip", "w",
                         compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for path in sorted(dataset.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(dataset))
    print("Validated", meta["total_steps"], "pre-action RGB pairs; min distance", distance.min(), flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
