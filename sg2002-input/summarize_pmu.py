import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path


def module(name):
    for label, prefix in (
        ("Backbone", "/backbone/"),
        ("Vision projection", "encoder_img_feat_input_proj"),
        ("State and latent", "state_encoder"),
        ("State and latent", "latent_proj"),
        ("Encoder", "/encoder/"),
        ("Encoder", "encoder.layers."),
        ("Encoder", "encoder.norm."),
        ("Decoder", "/decoder/"),
        ("Decoder", "decoder.layers."),
        ("Decoder", "decoder.norm."),
        ("Action head", "action_Add"),
        ("Action head", "action_head"),
    ):
        if prefix in name:
            return label
    if name == "image" or name.startswith(("image/", "state/", "latent/")):
        return "Input casts"
    return None


def interval_union(intervals):
    total = end = 0
    for start, stop in sorted(intervals):
        if stop > end:
            total += stop - max(start, end)
            end = stop
    return total


def weight_usage(mlir, model_info):
    locations = dict(re.findall(r'^#(loc\d+) = loc\("([^"]+)"\)', mlir, re.M))
    weights = {}
    uses = defaultdict(set)
    operation = r'^\s*(%\d+) = "([\w.]+)"\(([^)]*)\).* loc\(#(loc\d+)\)$'
    for value, method, operands, loc in re.findall(operation, mlir, re.M):
        name = locations.get(loc, "")
        if method == "top.Weight":
            weights[value] = name
        elif method == "tpu.Load" and operands in weights:
            weights[value] = weights[operands]
        else:
            owner = module(name)
            if owner:
                for operand in re.findall(r"%\d+", operands):
                    if operand in weights:
                        uses[weights[operand]].add(owner)

    buffers = defaultdict(set)
    weight_map = model_info.split("WeightMap:", 1)[1].split("Program #", 1)[0]
    for line in weight_map.splitlines():
        match = re.fullmatch(r"\s*\d+\s+(\d+)\s+(\d+)\s+\w+\s+(?:\d+\s+){4}(.+)", line)
        if not match:
            continue
        offset, size, name = match.groups()
        owners = uses[name] or ({module(name)} if module(name) else set())
        buffers[int(offset), int(size)].update(owners)

    grouped = defaultdict(int)
    for (_, size), owners in buffers.items():
        key = next(iter(owners)) if len(owners) == 1 else "Shared" if owners else "Unattributed"
        grouped[key] += size
    return dict(grouped)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--clock-mhz", type=float, required=True)
    args = parser.parse_args()
    if not args.clock_mhz > 0:
        parser.error("Clock frequency must be positive")
    root = args.directory
    ticks_per_ms = args.clock_mhz * 1000
    compiler_names = {}
    for line in (root / "act_bf16_tensor_info.txt").read_text(encoding="utf-8").splitlines():
        fields = line.split()
        if fields and fields[0].isdigit():
            compiler_names[int(fields[0])] = fields[1]

    timings = defaultdict(list)
    by_layer = defaultdict(int)
    with (root / "bf16-pmu.csv_layer.csv").open(newline="") as source:
        for row in csv.DictReader(source, skipinitialspace=True):
            layer = int(row["layerID"])
            group = module(compiler_names[layer]) or "Glue and unattributed"
            timings[group].append((int(row["start"]), int(row["end"])))
            by_layer[layer] += int(row["duration"])

    with (root / "bf16-pmu.csv_des.csv").open(newline="") as source:
        descriptors = defaultdict(list)
        by_descriptor = defaultdict(int)
        for row in csv.DictReader(source, skipinitialspace=True):
            kind = row["desType"]
            if not kind.startswith(("TIU ", "TDMA ")):
                continue
            descriptors[kind.split()[0]].append((int(row["start"]), int(row["end"])))
            by_descriptor[kind] += int(row["duration"])

    with (root / "layer-ranking.csv").open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination)
        writer.writerow(["layer_id", "name", "module", "sum_ms"])
        for layer, ticks in sorted(by_layer.items(), key=lambda item: item[1], reverse=True):
            name = compiler_names[layer]
            writer.writerow([layer, name, module(name) or "Glue and unattributed", ticks / ticks_per_ms])

    mlir = (root / "act_sg2002_cv181x_bf16_final.mlir").read_text(encoding="utf-8")
    info = (root / "bf16-model-info.txt").read_text(encoding="utf-8")
    intervals = [interval for group in timings.values() for interval in group]
    span = (max(stop for _, stop in intervals) - min(start for start, _ in intervals)) / ticks_per_ms
    report = {
        "clock_mhz": args.clock_mhz,
        "layer_trace_span_ms": span,
        "module_active_ms": {group: interval_union(ranges) / ticks_per_ms for group, ranges in timings.items()},
        "layer_active_times_can_overlap": True,
        "engine_active_ms": {kind: interval_union(ranges) / ticks_per_ms for kind, ranges in descriptors.items()},
        "descriptor_sum_ms": {kind: ticks / ticks_per_ms for kind, ticks in sorted(by_descriptor.items(), key=lambda item: item[1], reverse=True)},
        "permutation_named_layer_sum_ms": sum(ticks for layer, ticks in by_layer.items()
                                              if re.search("transpose|permute", compiler_names[layer], re.I)) / ticks_per_ms,
        "run_modes": sorted(set(re.findall(r"run_mode (\w+)", mlir))),
        "explicit_cpu_ops": sorted(set(re.findall(r'"((?:top|tpu)\.\w*Cpu\w*)"', mlir))),
        "model_routines": re.findall(r"^\s*#\d+\s+(tpu|cpu)\s*$", info, re.M),
        "deduplicated_graph_weight_bytes_by_module": weight_usage(mlir, info),
    }
    sections = re.findall(r"^\d+\s+(weight|cmdbuf)\s+\S+\s+(\d+)\s+", info, re.M)
    report["model_section_bytes"] = {name: int(size) for name, size in sections}
    report["compiler_activation_bytes"] = {
        name: int(size) for name, size in re.findall(r"^\s*(private_gmem_size|shared_gmem_size):\s+(\d+)", info, re.M)
    }
    report["runtime_io_tensors"] = [
        line for line in (root / "bench-pmu.log").read_text(encoding="utf-8").splitlines()
        if line.startswith(("input name=", "output name="))
    ]
    (root / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
