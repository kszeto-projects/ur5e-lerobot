"""Trim the idle start off every episode of a recorded dataset and give it the 3-camera layout (side, wrist, front).

  python remote_training_pipette/convert_trim_dataset.py datasets/ur5e_marker_insert datasets/ur5e_marker_insert_v2
  python remote_training_pipette/convert_trim_dataset.py SRC DST --limit 2      # try the first 2 episodes

For each episode:
  * frames before 0.3 s ahead of the leader's first move are dropped (same rule as the live recorder,
    record_demo.motion_start), so a policy does not learn to sit still at the start pose;
  * the old `external` camera is stored as `side`;
  * `front` (the 3rd camera, added after these were recorded) is an all-black image, which is what the third slot held
    when the source model was trained;
  * the task text names the container the marker was in (looked at from the start frames: episodes 0-15 square bin,
    16-23 round container; the marker went back to the same one each time).
State and action values are copied unchanged. The source dataset is not modified. New episodes recorded with
`teleop_main.py --dataset-name <DST name>` are appended to the result.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import av
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from record_demo import IDLE_THRESH, PREROLL_SEC, motion_start  # noqa: E402

from lerobot.datasets import LeRobotDataset  # noqa: E402

RENAME = {"external": "side", "overhead": "side"}  # old camera name -> new
TASK_SQUARE = "pick up the marker from the square bin, insert it into the small hole, then place it back in the square bin"
TASK_ROUND = "pick up the marker from the round container, insert it into the small hole, then place it back in the round container"


def task_for(episode: int) -> str:
    return TASK_SQUARE if episode < 16 else TASK_ROUND


class VideoReader:
    """Sequential decoder of one camera's concatenated episode videos (LeRobot v3 keeps many episodes per file)."""

    def __init__(self, root: Path, cam: str):
        self.root, self.cam = root, cam
        self.key = f"observation.images.{cam}"
        self._file = self._iter = None
        self._pos = 0

    def frames(self, file_index: int, chunk_index: int, start: int, count: int):
        """Yield `count` RGB frames starting at frame `start` of the given video file."""
        path = self.root / "videos" / self.key / f"chunk-{chunk_index:03d}" / f"file-{file_index:03d}.mp4"
        if self._file != path or self._pos > start:
            if self._file is not None and hasattr(self, "_container"):
                self._container.close()
            self._container = av.open(str(path))
            self._iter = self._container.decode(video=0)
            self._file, self._pos = path, 0
        while self._pos < start:
            next(self._iter)
            self._pos += 1
        for _ in range(count):
            frame = next(self._iter)
            self._pos += 1
            yield frame.to_ndarray(format="rgb24")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--limit", type=int, default=None, help="convert only the first N episodes (for a test)")
    ap.add_argument("--thresh", type=float, default=IDLE_THRESH)
    ap.add_argument("--preroll-sec", type=float, default=PREROLL_SEC)
    ap.add_argument("--overwrite", action="store_true", help="replace DST if it exists")
    args = ap.parse_args()

    if args.dst.exists():
        if not args.overwrite:
            sys.exit(f"{args.dst} exists (use --overwrite to replace it, or pick another name)")
        shutil.rmtree(args.dst)
    info = json.loads((args.src / "meta" / "info.json").read_text())
    fps = int(info["fps"])
    cams = [k.rsplit(".", 1)[1] for k in info["features"] if k.startswith("observation.images.")]
    new_name = {c: RENAME.get(c, c) for c in cams}

    features = {k: v for k, v in info["features"].items() if k in ("action", "observation.state")}
    for c in cams:
        features[f"observation.images.{new_name[c]}"] = info["features"][f"observation.images.{c}"]
    h, w, ch = info["features"][f"observation.images.{cams[0]}"]["shape"]
    features["observation.images.front"] = {"dtype": "video", "shape": [h, w, ch], "names": ["height", "width", "channels"]}
    for v in features.values():
        v.pop("info", None)  # video encoding info is regenerated

    data = pd.concat([pd.read_parquet(f) for f in sorted((args.src / "data").glob("chunk-*/*.parquet"))])
    episodes = pd.concat([pd.read_parquet(f) for f in sorted((args.src / "meta" / "episodes").glob("chunk-*/*.parquet"))])
    episodes = episodes.sort_values("episode_index").reset_index(drop=True)
    if args.limit:
        episodes = episodes.iloc[: args.limit]

    out = LeRobotDataset.create(
        f"local/{args.dst.name}", fps, root=args.dst, robot_type=info.get("robot_type"), features=features,
        use_videos=True, image_writer_threads=8,
    )
    readers = {c: VideoReader(args.src, c) for c in cams}
    black = np.zeros((h, w, ch), np.uint8)
    total_in = total_out = 0
    for _, ep in episodes.iterrows():
        e, n = int(ep["episode_index"]), int(ep["length"])
        rows = data[data["episode_index"] == e].sort_values("frame_index")
        assert len(rows) == n, f"episode {e}: {len(rows)} rows, expected {n}"
        state = np.stack(rows["observation.state"].values).astype(np.float32)
        action = np.stack(rows["action"].values).astype(np.float32)
        start = motion_start(action, fps, args.thresh, args.preroll_sec)
        readers_it = {}
        for c in cams:
            vk = f"videos/observation.images.{c}"
            base = int(round(float(ep[f"{vk}/from_timestamp"]) * fps))
            readers_it[c] = readers[c].frames(int(ep[f"{vk}/file_index"]), int(ep[f"{vk}/chunk_index"]), base + start, n - start)
        task = task_for(e)
        for i in range(start, n):
            frame = {"observation.state": state[i], "action": action[i], "task": task, "observation.images.front": black}
            for c in cams:
                frame[f"observation.images.{new_name[c]}"] = next(readers_it[c])
            out.add_frame(frame)
        out.save_episode()
        total_in, total_out = total_in + n, total_out + (n - start)
        print(f"episode {e:2d}: {n} -> {n - start} frames (dropped {start} = {start / fps:.1f}s)  [{'square bin' if task == TASK_SQUARE else 'round container'}]", flush=True)
    out.finalize()
    print(f"\n{len(episodes)} episodes, {total_in} -> {total_out} frames ({total_in - total_out} idle frames dropped). Wrote {args.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
