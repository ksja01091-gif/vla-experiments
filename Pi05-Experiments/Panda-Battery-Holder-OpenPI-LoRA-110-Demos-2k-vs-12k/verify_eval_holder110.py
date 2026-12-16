import json
from pathlib import Path
import numpy as np
root=Path.cwd()
ref=root.parent/"panda_holder_pi05_centered10_aug100_2k_20261208/centered/aug100/step2000"
out={}
for step in (2000,12000):
    stage=root/"eval"/f"step{step}"
    result=json.loads((stage/"results.json").read_text())
    rows=[]
    for i in range(50):
        x=json.loads((stage/"episodes"/f"{i}.json").read_text())
        y=json.loads((ref/"episodes"/f"{i}.json").read_text())
        assert x["seed"]==i and x["steps"]<=800
        np.testing.assert_allclose(x["start_xyz"],y["start_xyz"],atol=1e-7,rtol=0)
        assert abs(np.angle(np.exp(1j*(x["start_yaw"]-y["start_yaw"]))))<1e-6
        assert (stage/x["video"]).stat().st_size>0
        rows.append(x)
    total={k:sum(bool(x[k]) for x in rows) for k in ("grasped","lifted","placed")}
    assert all(result[k]==v for k,v in total.items())
    out[step]=dict(**total,episodes=50)
(root/"comparison_verified.json").write_text(json.dumps(out,indent=2))
print(out)
