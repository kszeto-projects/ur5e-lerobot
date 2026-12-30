"""Check that the cameras are called `side` / `wrist` / `front` everywhere in the active code (no robot needed).

  python test_camera_names.py            # static scan + camera_paths + legacy-checkpoint alias + recorder self-test

The fixed camera was called `overhead`, then `external`, and is now `side`; a second RealSense is `front`. Datasets,
checkpoints and bundles recorded before the rename legitimately still say `external` or `overhead`; the runner maps the live
`side` camera to the name a checkpoint was trained with. Everything listed in ACTIVE must mention neither old name
(except the explicit compatibility lines in the runner).
"""
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ACTIVE = ["camera_paths.py", "test_cameras.py", "test_camera_stream.py", "teleop_main.py", "teleop_freedrive.py", "pedal.py",
          "record_demo.py", "test_robot_adapter.py", "test_camera_bad_frame.py", "deploy/run_gpu.sh",
          "remote_training_pipette/train_smolvla_pipette.sh", "remote_training_pipette/make_bundle.sh"]
RUNNER = ROOT / "deploy/ur5e_grasp_smolvla/run_smolvla_ur5e.py"
OLD = re.compile(r"overhead|external", re.I)
RUNNER_OK = re.compile(r"LEGACY_SIDE_NAMES|--external|--overhead|used to be called|before the rename")
fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        fails.append(name)


print("static scan")
for f in ACTIVE:
    bad = [i + 1 for i, line in enumerate((ROOT / f).read_text().splitlines()) if OLD.search(line)]
    check(f"{f}: no 'overhead' / 'external'", not bad, f"lines {bad}")
bad = [i + 1 for i, line in enumerate(RUNNER.read_text().splitlines()) if OLD.search(line) and not RUNNER_OK.search(line)]
check("runner: old names only in the compatibility code", not bad, f"lines {bad}")
check("runner: CAMERAS uses 'side'", 'CAMERAS = ("side", "wrist")' in RUNNER.read_text())
check("launcher passes --side", "--side" in (ROOT / "deploy/run_gpu.sh").read_text())

print("camera_paths")
sys.path.insert(0, str(ROOT))
import camera_paths  # noqa: E402

try:
    paths = camera_paths.camera_paths()
    check("camera_paths() keys are side + wrist (+ front when plugged in)", {"side", "wrist"} <= set(paths) <= {"side", "wrist", "front"}, str(set(paths)))
    check("side and front are different devices", paths.get("side") != paths.get("front"), str(paths))
except RuntimeError as e:  # a camera is unplugged: not a renaming problem
    print(f"  [SKIP] cameras not found: {e}")

print("runner: legacy checkpoint alias")
spec = importlib.util.spec_from_file_location("runner", RUNNER)
runner = importlib.util.module_from_spec(spec)
sys.argv = ["x"]
spec.loader.exec_module(runner)
for ck, old in (("ur5e_grasp_smolvla", "overhead"), ("ur5e_all_smolvla", "overhead"), ("ur5e_marker_smolvla", "external")):
    a = runner.checkpoint_camera_aliases(ROOT / "deploy" / ck / "model")
    check(f"{ck} (trained on '{old}') -> side is aliased to {old}", a == {"side": old}, str(a))
with tempfile.TemporaryDirectory() as d:
    (Path(d) / "policy_preprocessor.json").write_text(json.dumps({"rename_map": {"observation.images.side": "observation.images.camera1"}}))
    check("a checkpoint trained on 'side' needs no alias", runner.checkpoint_camera_aliases(Path(d)) == {})
sample = {"observation.images.external": 1, "observation.images.wrist": 2}
check("offline: dataset key falls back to the legacy name", runner.dataset_camera_key(sample, "side") == "observation.images.external")
check("offline: the wrist key is unchanged", runner.dataset_camera_key(sample, "wrist") == "observation.images.wrist")
check("offline: a dataset with 'side' is used as is", runner.dataset_camera_key({"observation.images.side": 1}, "side") == "observation.images.side")

print("recorder self-test")
out = subprocess.run([sys.executable, "record_demo.py", "--selftest"], cwd=ROOT, capture_output=True, text=True, timeout=300).stdout
check("record_demo --selftest passes", "SELFTEST PASSED" in out, out[-300:])
check("dataset has observation.images.side and .front", "[OK] side image" in out and "[OK] front image" in out, out[-300:])

print("\nALL CAMERA-NAME CHECKS PASSED" if not fails else f"\n{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
