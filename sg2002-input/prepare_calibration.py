import argparse
import json
import tarfile
from pathlib import Path

import numpy as np

from evaluate_actions import controls, load_actions, physical


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    parser.add_argument("fp32", type=Path)
    parser.add_argument("params", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    params = json.loads(args.params.read_text(encoding="utf-8"))
    steering = controls(physical(load_actions(args.fp32, 666), params))[:, 0, 3]
    rng = np.random.default_rng(57)
    boundaries = [-np.inf, -0.02, -0.01, -0.005, 0.005, 0.01, 0.02, np.inf]
    quotas = [8, 8, 12, 8, 12, 8, 8]
    frames = []
    for lower, upper, count in zip(boundaries, boundaries[1:], quotas):
        band = np.flatnonzero((lower < steering) & (steering <= upper))
        if band.size < count:
            raise ValueError(f"Insufficient calibration coverage in ({lower}, {upper}]")
        frames.extend(rng.choice(band, size=count, replace=False).tolist())
    frames.sort()

    shapes = {"image": (1, 3, 224, 224), "state": (1, 2), "latent": (1, 32)}
    filenames = []
    absolute_images = []
    with tarfile.open(args.archive, "r:gz") as archive:
        for frame in frames:
            inputs = {}
            for name, shape in shapes.items():
                filename = f"fixtures_all/frame_{frame:06d}/{name}.f32"
                with archive.extractfile(filename) as file:
                    inputs[name] = np.frombuffer(file.read(), dtype="<f4").reshape(shape)
            target = (args.output / f"frame_{frame:06d}.npz").resolve()
            np.savez(target, **inputs)
            filenames.append(str(target))
            absolute_images.append(np.abs(inputs["image"]).ravel())
    (args.output / "inputs.txt").write_text("\n".join(filenames) + "\n", encoding="utf-8")
    (args.output / "calibration-frames.json").write_text(json.dumps(frames) + "\n", encoding="utf-8")
    values = np.concatenate(absolute_images)
    image_summary = {"samples": int(values.size), "abs_p99_99": float(np.percentile(values, 99.99))}
    (args.output / "image-threshold.json").write_text(json.dumps(image_summary, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {len(frames)} unique frames across seven signed turn-strength bands")


if __name__ == "__main__":
    main()
