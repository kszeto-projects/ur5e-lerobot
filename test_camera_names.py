"""Check that the fixed camera is called `external` everywhere in the active code (no test of the robot needed).

  python test_camera_names.py            # static scan + camera_paths + legacy-checkpoint alias + recorder self-test

Datasets / checkpoints / bundles recorded before the rename legitimately still say `overhead`; the runner maps the live
`external` camera to the name a checkpoint was trained with. Everything listed in ACTIVE must not mention `overhead`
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
          "record_demo.py", "test_robot_adapter.py", "deploy/run_gpu.sh", "remote_training_pipette/train_smolvla_pipette.sh",
          "remote_training_pipette/README.md", "remote_training_pipette/make_bundle.sh"]
RUNNER = ROOT / "deploy/ur5e_grasp_smolvla/run_smolvla_ur5e.py"
RUNNER_OK = re.compile(r"LEGACY|--overhead|IMG_PREFIX\}overhead|call the external camera|before the camera was renamed")
fails: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'OK' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail and not ok else ""))
    if not ok:
        fails.append(name)


print("static scan")
for f in ACTIVE:
    bad = [i + 1 for i, line in enumerate((ROOT / f).read_text().splitlines()) if "overhead" in line.lower()]
    check(f"{f}: no 'overhead'", not bad, f"lines {bad}")
bad = [i + 1 for i, line in enumerate(RUNNER.read_text().splitlines()) if "overhead" in line.lower() and not RUNNER_OK.search(line)]
check("runner: 'overhead' only in the compatibility code", not bad, f"lines {bad}")
check("runner: CAMERAS uses 'external'", 'CAMERAS = ("external", "wrist")' in RUNNER.read_text())
check("launcher passes --external", "--external" in (ROOT / "deploy/run_gpu.sh").read_text())

print("camera_paths")
sys.path.insert(0, str(ROOT))
import camera_paths  # noqa: E402

try:
    paths = camera_paths.camera_paths()
    check("camera_paths() keys are external + wrist", set(paths) == {"external", "wrist"}, str(set(paths)))
except RuntimeError as e:  # a camera is unplugged: not a renaming problem
    print(f"  [SKIP] cameras not found: {e}")

print("runner: legacy checkpoint alias")
spec = importlib.util.spec_from_file_location("runner", RUNNER)
runner = importlib.util.module_from_spec(spec)
sys.argv = ["x"]
spec.loader.exec_module(runner)
for ck in ("ur5e_grasp_smolvla", "ur5e_all_smolvla"):
    a = runner.checkpoint_camera_aliases(ROOT / "deploy" / ck / "model")
    check(f"{ck} (trained on 'overhead') -> external is aliased to overhead", a == {"external": "overhead"}, str(a))
with tempfile.TemporaryDirectory() as d:
    (Path(d) / "policy_preprocessor.json").write_text(json.dumps({"rename_map": {"observation.images.external": "observation.images.camera1"}}))
    check("a checkpoint trained on 'external' needs no alias", runner.checkpoint_camera_aliases(Path(d)) == {})

print("recorder self-test")
out = subprocess.run([sys.executable, "record_demo.py", "--selftest"], cwd=ROOT, capture_output=True, text=True, timeout=300).stdout
check("record_demo --selftest passes", "SELFTEST PASSED" in out, out[-300:])
check("dataset has observation.images.external", "[OK] external image" in out and "overhead" not in out, out[-300:])

print("\nALL CAMERA-NAME CHECKS PASSED" if not fails else f"\n{len(fails)} FAILED: {fails}")
sys.exit(1 if fails else 0)
