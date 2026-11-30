import argparse
import json
from pathlib import Path

import numpy as np


CHANNELS = ("left_vel", "right_vel", "gripper_target", "turn_delta", "mean_wheel_vel")


def load_actions(path, frames):
    values = np.fromfile(path, dtype="<f4")
    if values.size != frames * 8 * 3 or not np.isfinite(values).all():
        raise ValueError(f"Expected {frames} finite [8,3] float32 action chunks in {path}")
    return values.reshape(frames, 8, 3).astype(np.float64)


def physical(actions, params):
    low = np.array(params["action_q01"], dtype=np.float64)
    span = np.array(params["action_q99"], dtype=np.float64) - low
    if low.shape != (3,) or span.shape != (3,) or not np.isfinite([low, span]).all() or (span < 0).any():
        raise ValueError("Invalid action quantiles")
    return low + (actions + 1) / 2 * np.where(span == 0, 1e-8, span)


def controls(actions):
    left, right = actions[..., 0], actions[..., 1]
    return np.concatenate((actions, (right - left)[..., None], ((left + right) / 2)[..., None]), axis=-1)


def direction_counts(reference, prediction, mask, tau, frame_ids):
    agree = np.sign(reference) == np.sign(prediction)
    flips = mask & (reference * prediction < 0)
    total = int(mask.sum())
    return {
        "frames": total,
        "sign_agreement": float(agree[mask].mean()) if total else None,
        "reversals": int(flips.sum()),
        "reversal_frames": frame_ids[flips].tolist(),
        "zero_prediction_frames": frame_ids[mask & (prediction == 0)].tolist(),
        "prediction_in_dead_zone": int((mask & (np.abs(prediction) <= tau)).sum()),
    }


def turn_gate(reference, prediction, tau, frame_ids):
    strength = np.abs(reference)
    active = strength > tau
    agree = np.sign(reference) == np.sign(prediction)
    return {
        "tau": tau,
        "status": "no_coverage" if not active.any() else "pass" if agree[active].all() else "fail",
        "reference_in_dead_zone": int((~active).sum()),
        "prediction_exits_dead_zone": int((~active & (np.abs(prediction) > tau)).sum()),
        "active": direction_counts(reference, prediction, active, tau, frame_ids),
        "by_magnitude": {
            "weak": direction_counts(reference, prediction, active & (strength <= 2 * tau), tau, frame_ids),
            "medium": direction_counts(reference, prediction, (strength > 2 * tau) & (strength <= 4 * tau), tau, frame_ids),
            "strong": direction_counts(reference, prediction, strength > 4 * tau, tau, frame_ids),
        },
    }


def per_channel(errors):
    absolute = np.abs(errors)
    return {
        name: {
            "mae": float(absolute[:, col].mean()),
            "p99": float(np.percentile(absolute[:, col], 99)),
            "max": float(absolute[:, col].max()),
        }
        for col, name in enumerate(CHANNELS)
    }


def compare(reference, prediction, tau, sweep, audit_frames, frame_ids):
    ref, cand = controls(reference), controls(prediction)
    delta = cand - ref
    step_error = delta[:, 0]
    ref_vec = reference.reshape(len(reference), -1)
    cand_vec = prediction.reshape(len(prediction), -1)
    # Velocity dimensions are physical units, with cosine computed only for nonzero vectors.
    norms = np.linalg.norm(ref_vec, axis=1) * np.linalg.norm(cand_vec, axis=1)
    nonzero = norms > 0
    cosines = np.clip((ref_vec[nonzero] * cand_vec[nonzero]).sum(axis=1) / norms[nonzero], -1, 1)
    chunk_rmse = np.sqrt(np.mean(np.square(delta[:, :, :3]), axis=(1, 2)))
    top_turn = np.argsort(-np.abs(step_error[:, 3]), kind="stable")[:10]
    top_chunk = np.argsort(-chunk_rmse, kind="stable")[:10]

    def audit(frame):
        return {
            "frame": int(frame_ids[frame]),
            "reference_step0": dict(zip(CHANNELS, ref[frame, 0].tolist())),
            "candidate_step0": dict(zip(CHANNELS, cand[frame, 0].tolist())),
            "step0_error": dict(zip(CHANNELS, step_error[frame].tolist())),
            "chunk_rmse": float(chunk_rmse[frame]),
        }

    ref_turn, cand_turn = ref[:, 0, 3], cand[:, 0, 3]
    return {
        "steering_gate": turn_gate(ref_turn, cand_turn, tau, frame_ids),
        "dead_zone_sweep": [turn_gate(ref_turn, cand_turn, value, frame_ids) for value in sweep],
        "step0": per_channel(step_error),
        "chunk": {
            "rmse": float(np.sqrt(np.mean(np.square(delta[:, :, :3])))),
            "rmse_by_channel": dict(zip(CHANNELS, np.sqrt(np.mean(np.square(delta), axis=(0, 1))).tolist())),
            "mean_cosine": float(cosines.mean()) if cosines.size else None,
            "p01_cosine": float(np.percentile(cosines, 1)) if cosines.size else None,
            "cosine_frames": int(nonzero.sum()),
        },
        "top10_step0_turn_error": [audit(frame) for frame in top_turn],
        "top10_chunk_rmse": [audit(frame) for frame in top_chunk],
        "audited_frames": [audit(frame) for frame in audit_frames],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32", type=Path, required=True)
    parser.add_argument("--bf16", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--params", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=666)
    parser.add_argument("--dead-zone", type=float, required=True, help="Absolute right-minus-left wheel velocity")
    parser.add_argument("--sweep", type=float, action="append", default=[])
    parser.add_argument("--audit-frame", type=int, action="append", default=[])
    parser.add_argument("--exclude-frames", type=Path, help="JSON list of calibration frame IDs")
    parser.add_argument("--enforce", action="store_true", help="Fail if the FP32 steering gate does not pass")
    args = parser.parse_args()
    if args.frames < 1 or any(not np.isfinite(x) or x < 0 for x in [args.dead_zone, *args.sweep]):
        parser.error("Provide a positive frame count and finite nonnegative dead-zone thresholds")
    if any(not 0 <= frame < args.frames for frame in args.audit_frame):
        parser.error("Audit frame is out of range")

    excluded = json.loads(args.exclude_frames.read_text(encoding="utf-8")) if args.exclude_frames else []
    if not isinstance(excluded, list) or any(type(frame) is not int or not 0 <= frame < args.frames for frame in excluded):
        parser.error("Excluded frames must be a JSON list of valid frame IDs")
    frame_ids = np.setdiff1d(np.arange(args.frames), excluded).astype(np.intp)
    if not frame_ids.size:
        parser.error("No remaining evaluation frames")
    audit = np.flatnonzero(np.isin(frame_ids, args.audit_frame))
    params = json.loads(args.params.read_text(encoding="utf-8"))
    reference, baseline, candidate = (
        physical(load_actions(path, args.frames)[frame_ids], params) for path in (args.fp32, args.bf16, args.candidate)
    )
    report = {
        "frames": int(frame_ids.size),
        "excluded_frame_ids": sorted(set(excluded)),
        "turn_definition": "right_vel - left_vel after action denormalization",
        "temporal_ensemble": "not enabled in the current board replay",
        "candidate_vs_pytorch_fp32": compare(reference, candidate, args.dead_zone, args.sweep, audit, frame_ids),
        "candidate_vs_board_bf16": compare(baseline, candidate, args.dead_zone, args.sweep, audit, frame_ids),
    }
    args.report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    gate = report["candidate_vs_pytorch_fp32"]["steering_gate"]
    print(f'{args.candidate.name}: {gate["status"]}, {gate["active"]["reversals"]} reversals '
          f'among {gate["active"]["frames"]} non-dead-zone references')
    return int(args.enforce and gate["status"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
