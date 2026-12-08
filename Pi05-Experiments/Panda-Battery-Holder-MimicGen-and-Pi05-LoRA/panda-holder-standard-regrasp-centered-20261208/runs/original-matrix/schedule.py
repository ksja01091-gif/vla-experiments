"""Train available conditions in order of increasing data size on one GPU."""
import subprocess
import sys
import time

from common import ROOT, read


def main():
    jobs = sorted(read(ROOT/"jobs.json"), key=lambda job:job["augmented"])
    failed = set()
    while True:
        waiting = []
        for job in jobs:
            group,n = job["group"],job["augmented"]
            dataset = ROOT/group
            out = dataset/f"aug{n}"
            if (out/"complete.json").exists() or (group,n) in failed:
                continue
            if not (dataset/f"split-{n}.json").exists():
                waiting.append((group,n))
                continue
            out.mkdir(exist_ok=True)
            with (out/"job.log").open("a") as log:
                print(time.strftime("%Y-%m-%d %H:%M:%S"),group,n,"starting",flush=True)
                code = subprocess.call([sys.executable,"-u",str(ROOT/"train_eval.py"),group,str(n)],
                                       stdout=log,stderr=subprocess.STDOUT)
            if code:
                failed.add((group,n))
                print(group,n,"failed; see",out/"job.log",flush=True)
        if any((ROOT/g/f"split-{n}.json").exists() for g,n in waiting):
            continue
        if not waiting or (ROOT/"collection_finished").exists():
            if failed or waiting:
                raise RuntimeError(f"Failed: {failed}, unavailable datasets: {waiting}")
            return
        time.sleep(15)


if __name__=="__main__":
    main()
