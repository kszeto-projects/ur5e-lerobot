# ur5e_marker_smolvla – robot PC deployment

Fine-tuned `lerobot/smolvla_base` on all 24 episodes of `ur5e_marker_insert` (36,574 frames, 30 fps),
checkpoint step 20,000 of 20,000, batch 32, final training loss 0.017.
Trained 0-10k from the base model, then resumed from step 10k to 20k (git `45d62ab-dirty`).

Purpose: stand-in for the pipette task. This checkpoint is the starting point for the pipette fine-tune.

Task instruction seen in training (pass it exactly):
- `pick up the marker from the black container, insert it into the small hole, then place it back in the container`

## Contents

| Path | What |
|---|---|
| `model/` | Trained checkpoint: weights, config, pre/post-processors (normalisation stats, camera renaming external->camera1 / wrist->camera2, third camera slot empty), tokenizer |
| `hf_cache/` | SmolVLM2 config + tokenizer files, so loading needs **no internet** |
| `MODEL_INFO.json` | Training run, dataset, task, git commit, offline-check numbers |

No `run.sh` / `run_smolvla_ur5e.py` in this bundle. The training PC's copy of the runner only knows the
camera name `overhead`; this model is trained with `external`. Use the robot PC's current runner
(`deploy/run_gpu.sh`, GPU inference in Docker), which names the fixed camera `side` and feeds it to this model as `external` (automatic).

## Install on the robot PC

```bash
sha256sum -c ur5e_marker_smolvla.tar.gz.sha256
tar xzf ur5e_marker_smolvla.tar.gz -C deploy/          # -> deploy/ur5e_marker_smolvla/model, deploy/ur5e_marker_smolvla/hf_cache
```

Point `deploy/run_gpu.sh` at `deploy/ur5e_marker_smolvla/model`, as for the other models. For offline loading set
`HF_HUB_OFFLINE=1` and `HF_HUB_CACHE=deploy/ur5e_marker_smolvla/hf_cache/hub` (the files are the same SmolVLM2 ones
the other bundles carry).

State/action: 7 values (shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3 in rad, gripper 0=open..1=closed).
Cameras: `external` (fixed RealSense) and `wrist` (Orbbec Gemini 335Lg), 640x480 RGB at 30 fps, same views as recording.

## Offline check (training PC, before packaging)

Recorded episodes replayed through the model (same load/inference path as the runner, 50-step chunks).
These are training episodes, so this shows the model fits the demos, not that it generalises.

| Episode | Frames | Gripper open/closed agreement | Worst joint mean error (rad) |
|---|---|---|---|
| 0 | 2381 | 99.1% | 0.0130 |
| 8 | 1398 | 99.3% | 0.0225 |
| 16 | 1518 | 99.7% | 0.0253 |
| 23 | 1444 | 99.5% | 0.0158 |

Normaliser check: `OK: action normalisation matches the new dataset`.

## Things to watch in the first live tests

- **Gripper:** the policy decides the grasp and release itself (the pitcher vision trigger does not apply).
  Offline it commits fully (about 1.0 closed, 0.0 open), switching within 7 frames (0.25 s) of the demos.
- **Flicker at the switch:** in some episodes the predicted gripper toggles for a few frames around the
  grasp (e.g. close, open, close within ~25 frames). On the robot this could show as a quick open/close.
- Short first run, hand on the e-stop; dry run first if the runner offers one.
