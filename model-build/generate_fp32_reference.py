import argparse
import sys
import tarfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torchvision.models


SHAPES = {"image": (3, 224, 224), "state": (2,), "latent": (32,)}


def read_frame(archive, members, root, frame):
    tensors = {}
    for name, shape in SHAPES.items():
        member = members[f"{root}/frame_{frame:06d}/{name}.f32"]
        source = archive.extractfile(member)
        if not member.isfile() or source is None:
            raise ValueError(f"Expected a regular input file: {member.name}")
        with source:
            data = np.frombuffer(source.read(), dtype="<f4").reshape(shape)
        if not np.isfinite(data).all():
            raise ValueError(f"Nonfinite input: {member.name}")
        tensors[name] = data
    return tensors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="Pinned Proj57 checkout or extracted source")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("inputs", type=Path, help="Board fixture archive")
    parser.add_argument("output", type=Path)
    parser.add_argument("--root", default="fixtures_all")
    parser.add_argument("--frames", type=int, default=666)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--anchor", action="append", required=True, metavar="FRAME=PATH")
    args = parser.parse_args()
    if min(args.frames, args.batch_size, args.threads) < 1:
        parser.error("frame count, batch size and thread count must be positive")
    sys.path.insert(0, str(args.source.resolve()))
    from act.configuration_act import ACTConfig
    from act.modeling_act import ACTModel

    torch.set_num_threads(args.threads)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    resnet18 = torchvision.models.resnet18
    with patch("torchvision.models.resnet18", lambda **_: resnet18(weights=None)):
        model = ACTModel(ACTConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval().float()

    chunks = []
    with tarfile.open(args.inputs, "r:gz") as archive, torch.inference_mode():
        members = {member.name: member for member in archive.getmembers()}
        for start in range(0, args.frames, args.batch_size):
            frames = [read_frame(archive, members, args.root, frame)
                      for frame in range(start, min(start + args.batch_size, args.frames))]
            inputs = {name: torch.from_numpy(np.stack([frame[name] for frame in frames]))
                      for name in SHAPES}
            # Use the exact latent supplied to the board per frame, including for varying latents.
            with model.latent_proj.register_forward_pre_hook(lambda *_: (inputs["latent"],)):
                action = model(inputs["image"], inputs["state"], infer_cvae=False)["action"]
            chunks.append(action.numpy())

    outputs = np.concatenate(chunks).astype("<f4", copy=False)
    if outputs.shape != (args.frames, 8, 3) or not np.isfinite(outputs).all():
        raise ValueError(f"Unexpected FP32 output shape or nonfinite data: {outputs.shape}")
    for anchor in args.anchor:
        frame, filename = anchor.split("=", 1)
        expected = np.fromfile(filename, dtype="<f4").reshape(8, 3)
        actual = outputs[int(frame)]
        print(f"anchor {frame} max_abs_error={np.max(np.abs(actual - expected)):.8g}")
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-4)
    outputs.tofile(args.output)
    print(f"saved {args.frames} PyTorch FP32 action chunks to {args.output}")


if __name__ == "__main__":
    main()
