from dataclasses import replace
from xenoarm.teacher import train as teacher
from xenoarm import training

def run(adapter,model,loader,cfg,**kw):
    if kw.get("max_steps") is None:
        cfg=replace(cfg,save_every=2000)
    return training.train(adapter,model,loader,cfg,**kw)

teacher.train=run
if __name__=="__main__":
    teacher.main()
