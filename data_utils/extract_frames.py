# data_utils/extract_frames.py
import argparse
import json
import os
import shutil
import subprocess
from datetime import datetime
from data_utils.file_utils import prepare_output_dir

"""
Extract Image frames as given fps using ffmpeg utility
"""

def run(input_video, out_dir, fps=2.0, qscale=1, pattern="frame_%06d.jpg", start=None, end=None, meta_path=None, allow_overwrite=False):
    prepare_output_dir(out_dir, allow_overwrite, step_name="extract")
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error"]
    if start: cmd += ["-ss", str(start)]
    cmd += ["-i", input_video]
    if end:   cmd += ["-to", str(end)]
    cmd += ["-vf", f"fps={fps}", "-qscale:v", str(qscale), os.path.join(out_dir, pattern)]
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH")
    subprocess.check_call(cmd)
    if meta_path:
        os.makedirs(os.path.dirname(meta_path), exist_ok=True)
        meta = {
            "input_video": os.path.abspath(input_video),
            "out_dir": os.path.abspath(out_dir),
            "fps": fps, "qscale": qscale, "pattern": pattern,
            "start": start, "end": end,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
        # count frames
        try:
            meta["num_frames"] = len([f for f in os.listdir(out_dir) if f.lower().endswith((".jpg",".png",".jpeg"))])
        except Exception:
            meta["num_frames"] = None
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2)
        print("Extracted num_frames {}; fps {}, video {}".format(meta["num_frames"], fps, input_video))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--fps", type=float, default=2.0)
    ap.add_argument("--qscale", type=int, default=1)
    ap.add_argument("--pattern", default="frame_%06d.jpg")
    ap.add_argument("--start", default=None)
    ap.add_argument("--end", default=None)
    ap.add_argument("--meta_path", default=None)
    args = ap.parse_args()
    run(args.input, args.out_dir, args.fps, args.qscale, args.pattern, args.start, args.end, args.meta_path)

if __name__ == "__main__":
    main()