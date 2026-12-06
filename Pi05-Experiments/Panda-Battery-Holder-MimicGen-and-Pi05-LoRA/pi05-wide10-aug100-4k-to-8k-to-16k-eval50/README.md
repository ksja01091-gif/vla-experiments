# Panda battery holder pickup and placement across training checkpoints

Pi0.5 LoRA rank 32, seed 777, batch 8. All checkpoints use the same 10 original and 100 augmented demonstrations. Training resumes the preceding model, optimizer and random number generators. Each evaluation uses the same 50 initial poses (seeds 0 through 49).

| Cumulative updates | Grasp | Lift | Place on opposite table |
|---:|---:|---:|---:|
| 2000 | 4/50 (8%) | 1/50 (2%) | 0/50 (0%) |
| 4000 | 6/50 (12%) | 5/50 (10%) | 1/50 (2%) |
| 8000 | 10/50 (20%) | 7/50 (14%) | 0/50 (0%) |

8000 updates: [paired outcomes](step8000/paired50.csv), [50 videos](step8000/videos/), [summary](step8000/verified_summary.json).

[Team W&B experiment](https://forge.coreweave.com/wandb/gist-infonet/xenoarm-proposal/runs/holder-wide10-aug100-r32-8k16k-20261206)
