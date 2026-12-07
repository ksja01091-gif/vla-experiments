"""Render actual pre-action frames from one independently verified regrasp."""
import json
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw


def main():
    root=Path(__file__).resolve().parent
    records=sorted((root/"accepted").glob("1*-*.json"))
    row=json.loads(records[0].read_text())
    assert row["recovery"] and row["replay_placed"]
    _,reopen,second,release=row["changes"]
    with h5py.File(root/row["file"]) as h:
        held=h["held_after_action"][:]
        t_held=second+int(np.flatnonzero(held[second:release])[0])+1
        shots=[("Missed grasp",reopen-1),("Reopen and align",second-1),
               ("Grasp confirmed",t_held),("Before release",release-1),("Placed",row["steps"]-1)]
        canvas=Image.new("RGB",(5*184,2*184+64),"white")
        draw=ImageDraw.Draw(canvas)
        for i,(label,t) in enumerate(shots):
            draw.text((i*184+4,4),f"{label} | t={t}",fill="black")
            for j,cam in enumerate(("agentview","robot0_eye_in_hand")):
                im=Image.fromarray(h[f"observations/{cam}"][t])
                canvas.paste(im.resize((184,184)),(i*184,22+j*184))
        draw.text((6,2*184+32),f"Top: external, bottom: wrist. Native camera orientation. Seed {row['seed']}.",fill="black")
        canvas.save(root/"regrasp_frames.jpg",quality=93)


if __name__=="__main__":
    main()
