import argparse
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


STAGES = ["/backbone/backbone.5/", "/backbone/backbone.6/", "/backbone/backbone.7/"]
FFN = re.compile(r"^/(encoder|decoder)/layers\.\d+/linear([12])/")
VARIANTS = [
    "late34", "late234", "w8_transformer", "decoder_ffn", "ffn", "stage7_ffn",
    "late34_encoder_ffn", "late34_linear1",
]


def operators(graph):
    text = graph.read_text(encoding="utf-8")
    locations = dict(re.findall(r'^#(loc\d+) = loc\("([^"]+)"\)', text, re.M))
    return {
        locations[loc]: op for op, loc in re.findall(r'"top\.(\w+)"\([^\n]* loc\(#(loc\d+)\)$', text, re.M)
        if op not in {"Input", "Weight", "None"}
    }


def quantization(name, op, variant):
    if variant == "w8_transformer":
        return "W8BF16" if op == "MatMul" and name.startswith(("/encoder/", "/decoder/")) else "BF16"
    if variant in {"late34", "late234"}:
        prefixes = STAGES[1:] if variant == "late34" else STAGES
        return "INT8" if name.startswith(tuple(prefixes)) else "BF16"
    match = FFN.match(name)
    ffn = op == "MatMul" and match and (
        (variant != "decoder_ffn" or match[1] == "decoder")
        and (variant != "late34_encoder_ffn" or match[1] == "encoder")
        and (variant != "late34_linear1" or match[2] == "1")
    )
    backbone = ((variant == "stage7_ffn" and name.startswith(STAGES[-1])) or
                (variant.startswith("late34_") and name.startswith(tuple(STAGES[1:]))))
    return "INT8" if ffn or backbone else "BF16"


def build(sdk, graph, calibration, out, ops, variant):
    out = out / variant
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        for name in ("act.mlir", "act_sg2002_top_f32_all_weight.npz"):
            (directory / name).symlink_to(graph / name)
        qtable = out / f"{variant}.qtable"
        quantization_plan = {name: quantization(name, op, variant) for name, op in ops.items()}
        qtable.write_text("".join(f"{name} {mode}\n" for name, mode in quantization_plan.items()), encoding="utf-8")
        model = f"{variant}.cvimodel"
        probe = variant == "w8_transformer"
        command = [str(sdk / "model_deploy"), "--mlir", "act.mlir", "--chip", "cv181x",
                   "--quantize", "W8BF16" if probe else "INT8", "--quantize_table", str(qtable),
                   "--model", model]
        if not probe:
            command.extend(["--calibration_table", str(calibration)])
        environment = dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        with (out / "build.log").open("w", encoding="utf-8") as log:
            result = subprocess.run(command, cwd=directory, env=environment, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode or not (directory / model).is_file():
            return variant, result.returncode or 1
        for item in (model, f"{variant}/final.mlir", f"{variant}_tensor_info.txt"):
            source = directory / item
            if source.is_file():
                shutil.copy2(source, out / source.name)
        with (out / "model-info.txt").open("w", encoding="utf-8") as log:
            subprocess.run([str(sdk / "model_tool"), "--info", str(out / model)], stdout=log, check=True)
    return variant, 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("sdk_bin", type=Path)
    parser.add_argument("graph", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("variants", nargs="+", choices=VARIANTS)
    args = parser.parse_args()
    sdk, graph, calibration, output = (
        item.resolve() for item in (args.sdk_bin, args.graph, args.calibration, args.output)
    )
    ops = operators(graph / "act.mlir")
    if not ops:
        parser.error("The graph has no supported named TOP operations")
    failures = False
    with ThreadPoolExecutor(max_workers=3) as workers:
        for name, code in workers.map(lambda name: build(sdk, graph, calibration, output, ops, name),
                                      args.variants):
            print(f"{name}: {code}", flush=True)
            failures |= code != 0
    return int(failures)


if __name__ == "__main__":
    raise SystemExit(main())
