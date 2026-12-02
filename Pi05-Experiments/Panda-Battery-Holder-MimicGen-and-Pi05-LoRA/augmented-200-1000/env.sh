project=$(cd .. && pwd)
holder=$project/panda_battery_holder_mimicgen_lora_20261126
export HOLDER_SOURCE=$holder/scripted_holder10_20261202_o5zKwF/fresh/Panda_Holder_10_MimicGen_Sources.hdf5
sim=$project/source/.venv/bin/python
trainer=$project/source/.external/lerobot/.venv/bin/python
export PYTHONPATH=$holder/overlay:$holder:$holder/holder10_mimicgen_pilot_7acdU2:$holder/vendor/mimicgen:$holder/vendor/robomimic:$holder/vendor/deps:$project/source/src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONUNBUFFERED=1
