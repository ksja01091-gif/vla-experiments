"""Reuse the prior paired augmentation training code with the verified wide source set."""
from pathlib import Path

root = Path(__file__).resolve().parent
prior = root.parent / "holder_pi05_mimicgen_paired1000_20261203"
wide = "panda_holder_pi05_wide10_r32_s777_2k_eval50_20261205"


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"Upstream protocol changed: {old}")
    return text.replace(old, new)


prep = (prior / "prepare.py").read_text()
prep = replace_once(prep, 'BASE = ROOT.parent / "holder_pi05_10demo"', f'BASE = ROOT.parent / "{wide}"')
prep = replace_once(prep, "for rank in (32, 64):", "for rank in (32,):")
(root / "prepare.py").write_text(prep)
verification = (prior / "summarize.py").read_text()
verification = replace_once(verification, '("holder_pi05_10demo" if rank == 32 else "holder_pi05_10demo_rank64")', f'"{wide}"')
(root / "summarize.py").write_text(verification)
