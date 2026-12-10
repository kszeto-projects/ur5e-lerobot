# Train SmolVLA on another GPU machine

Needs: Linux, an NVIDIA GPU (>= 16 GB VRAM recommended for batch 32; use BATCH=8 on 8-12 GB), Python >= 3.12, internet (downloads the ~0.9 GB lerobot/smolvla_base model and the ~1 GB SmolVLM2 backbone from Hugging Face on first run).

1. Copy `remote_training_bundle.tar.gz` to the machine and unpack it:  `tar xzf remote_training_bundle.tar.gz && cd remote_training`
2. Create an environment with a CUDA build of PyTorch (https://pytorch.org/get-started/locally):
   ```
   python3.12 -m venv .venv && source .venv/bin/activate
   pip install torch torchvision                      # check torch.cuda.is_available() is True
   pip install -e "./lerobot[smolvla]"               # the exact LeRobot source used on the robot PC (0.7.1)
   ```
3. Train:  `./train_smolvla.sh grasp`   (or `pour`; `BATCH=16 STEPS=10000 ./train_smolvla.sh grasp`)
4. Copy `outputs/ur5e_grasp_smolvla/checkpoints/last` back to the robot PC.

The dataset (`ur5e_pitcher_snapshot_21ep`): episodes 0-10 = "grasp the clear pitcher", 11-20 = "pour water from the clear pitcher into the cup". Cameras are mapped overhead -> camera1, wrist -> camera2 (third camera slot left empty).
