# Policy Guided SPC (pg_spc)

This repository contains the code for the paper: **Policy-guided MPC** (`Policy_guided_MPC.pdf`).

The repository is a unified project containing two main sub-components:
- `mujoco_playground`: Our environment suite used for training the base RL policies.
- `hydrax`: Our Sampling-based Predictive Control (SPC) framework used to run MPC with the trained RL policy acting as a prior.

## Installation & Setup

This repository requires setting up two distinct environments for its sub-components:

### 1. Hydrax (Conda)
The `hydrax` framework uses Conda for environment management.
```bash
cd hydrax
conda env create -f environment.yml
conda activate hydrax  # Replace 'hydrax' with the environment name if different
```

### 2. MuJoCo Playground (uv)
The `mujoco_playground` relies on `uv` for its virtual environment. Please refer to [mujoco_playground/README.md](mujoco_playground/README.md) for detailed installation instructions.

## Training the Franka Push Policy

To train the base RL policy for the Franka pushing task, use the PPO training script provided in `mujoco_playground`:

```bash
cd mujoco_playground
python learning/train_jax_ppo.py --env_name=PandaRobotiqPushCube
```

Logs and model checkpoints will be saved automatically in the `mujoco_playground/logs/PandaRobotiqPushCube-<timestamp>/checkpoints` directory. 

*Note: The `FrankaPushGeometry` task in Hydrax is configured to automatically locate and load the latest checkpoint from this directory.*

## Running the Example in Hydrax

To run the interactive Franka push example in `hydrax`, which utilizes the trained policy and runs SPC to optimize residuals for adaptation:

```bash
# Make sure your python path includes the hydrax directory or install it
python hydrax/examples/franka_push.py --geometry=cube
```

You can also test the robustness of the RL+SPC approach under geometry mismatches by running the same policy with different object geometries:

```bash
# Test with a square object
python hydrax/examples/franka_push.py --geometry=square

# Test with a T-block object
python hydrax/examples/franka_push.py --geometry=tblock
```

## Structure
* `hydrax/` - Contains the MPC/SPC implementation and task definitions.
* `mujoco_playground/` - Contains the environment definitions and RL training scripts.
