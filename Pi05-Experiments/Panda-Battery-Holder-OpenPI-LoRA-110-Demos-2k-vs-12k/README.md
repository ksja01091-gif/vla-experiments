# Panda battery holder pick-and-place · π0.5 OpenPI LoRA · 110 demonstrations

This experiment used the same 10 original and 100 MimicGen-augmented Panda battery-holder demonstrations as the previous gripper-centred run. We converted the data to the XenoArm OpenPI layout to test the team's trainer with our existing demonstrations. We evaluated two checkpoints from one continuous training run on the same 50 MuJoCo scenes.

| Checkpoint | Grasp | Lift | Place on opposite table |
|---|---:|---:|---:|
| 2,000 updates | 10/50 | 8/50 | 4/50 (8%) |
| 12,000 updates | 17/50 | 17/50 | 10/50 (20%) |

The final placement rate increased by 12 percentage points across these two checkpoints. The previous gripper-centred run, using the earlier LeRobot setup, scored 6/50 grasps, 2/50 lifts and 0/50 placements at 2,000 updates. The older and current setups differ in the base checkpoint, LoRA scope, batch size and input/training pipeline.

## Setup

- Data: 110 demonstrations, 67,727 frames. Two recorded views, exterior and wrist. End-effector pose was reconstructed from the logged joints in the same MuJoCo model.
- Base: public OpenPI π0.5 LIBERO checkpoint converted to PyTorch. XenoArm trainer reference: `7ab9cbe`.
- LoRA: rank 32, alpha 32. LoRA applied to attention and MLP projections in the language backbone and the action expert. Vision weights were frozen.
- Training: seed 777, batch size 32, 12,000 optimizer updates, AdamW (peak LR 5e-5, warmup 200), NVIDIA A100 40 GB.
- Evaluation: seeds 0–49, up to 800 control steps per scene, a new model prediction every 10 control steps. The verification checked all 50 initial holder positions and orientations across both checkpoints.
- Grasp: the simulator detected a grasp at least once. Lift: the holder rose by at least 4 cm while grasped for three consecutive steps. Placement: the MuJoCo task success condition after the lift.

## Failure breakdown at 12,000 updates

| Recorded outcome | Episodes |
|---|---:|
| Did not get within 2 cm of the holder surface | 11 |
| Within 2 cm at least once, with no detected grasp | 22 |
| Released or lost the grasp after lifting, before substantial transport | 1 |
| Dropped during transport | 2 |
| Transport incomplete | 1 |
| Reached the goal area while holding the holder, then placement failed | 3 |
| Full success | 10 |

Distance is measured from the midpoint of the gripper pads to the nearest holder collision surface. These are trace-based categories. They do not establish whether the failure came from closure timing, grasp depth or friction.

## Files

- [Verified comparison](comparison_verified.json)
- [Success counts and video index by seed](evaluation-by-seed.csv)
- [2,000-update results and videos](eval/step2000/) and [12,000-update results and videos](eval/step12000/)
- [Training options and metrics](training/) and [dataset conversion verification](openpi_export_verified.json)
- [Run script](run_holder110.sh), [training entry point](train_holder110.py), [data export](export_holder110_openpi.py), [rollout evaluator](eval_holder110.py) and [failure diagnostic](replay-context/failure_stages.py)

The shell and Python entry points are the scripts archived from the HPC run. They depend on the XenoArm checkout, the original MuJoCo environment, and the HPC dataset and model paths. The dataset and LoRA weights are stored in the separate handoff backup. The training configuration and the checkpoint checksums remain here for identifying the saved artifacts.
