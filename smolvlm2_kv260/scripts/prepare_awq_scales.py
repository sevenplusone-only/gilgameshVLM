#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
from safetensors import safe_open


NUM_LAYERS = 32
NUM_VISION_LAYERS = 12


def text_key(layer: int, suffix: str) -> str:
    return f"model.text_model.layers.{layer}.{suffix}"


def vision_key(layer: int, suffix: str) -> str:
    return f"model.vision_model.encoder.layers.{layer}.{suffix}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare an AWQ scale bundle for KV260 export. If no real AWQ scale file is found, write a safe identity bundle."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(r"E:\AICAS\code\my_smolvlm_model"),
        help="Model directory containing model.safetensors.",
    )
    parser.add_argument(
        "--search-root",
        type=Path,
        action="append",
        default=[],
        help="Extra directory to scan for existing AWQ scale files.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("quantized_weights") / "awq_scales.identity.json",
        help="Output JSON scale bundle path.",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "identity", "require-real"),
        default="auto",
        help="auto: use discovered real scales else emit identity; identity: always emit identity; require-real: fail if no real scale file is found.",
    )
    parser.add_argument(
        "--run-export",
        action="store_true",
        help="Run export_kv260_awq.py after writing/selecting the scale file.",
    )
    parser.add_argument(
        "--export-dir",
        type=Path,
        default=Path("quantized_weights") / "hardware_export",
        help="hardware_export directory used together with --run-export.",
    )
    return parser.parse_args()


def supported_tensor_rows(reader: Any) -> dict[str, int]:
    keys: list[str] = []
    for layer in range(NUM_LAYERS):
        keys.extend([
            text_key(layer, "self_attn.q_proj.weight"),
            text_key(layer, "self_attn.k_proj.weight"),
            text_key(layer, "self_attn.v_proj.weight"),
            text_key(layer, "self_attn.o_proj.weight"),
            text_key(layer, "mlp.gate_proj.weight"),
            text_key(layer, "mlp.up_proj.weight"),
            text_key(layer, "mlp.down_proj.weight"),
        ])
    keys.append("lm_head.weight")
    keys.append("model.vision_model.embeddings.patch_embedding.weight")
    for layer in range(NUM_VISION_LAYERS):
        keys.extend([
            vision_key(layer, "self_attn.q_proj.weight"),
            vision_key(layer, "self_attn.k_proj.weight"),
            vision_key(layer, "self_attn.v_proj.weight"),
            vision_key(layer, "self_attn.out_proj.weight"),
            vision_key(layer, "mlp.fc1.weight"),
            vision_key(layer, "mlp.fc2.weight"),
        ])
    keys.append("model.connector.modality_projection.proj.weight")

    rows: dict[str, int] = {}
    for key in keys:
        tensor = reader.get_tensor(key)
        rows[key] = int(tensor.shape[0])
    return rows


def load_scale_candidate(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]] | None:
    try:
        if path.suffix.lower() == ".npz":
            data = np.load(path)
            scales = {key: np.asarray(data[key], dtype=np.float32) for key in data.files}
            return scales, {"format": "npz", "path": str(path)}

        payload = json.loads(path.read_text(encoding="utf-8"))
        metadata: dict[str, Any] = {}
        if isinstance(payload, dict) and isinstance(payload.get("scales"), dict):
            metadata = dict(payload.get("metadata") or {})
            payload = payload["scales"]
        if not isinstance(payload, dict):
            return None
        scales = {key: np.asarray(value, dtype=np.float32) for key, value in payload.items()}
        metadata.setdefault("format", "json")
        metadata["path"] = str(path)
        return scales, metadata
    except Exception:
        return None


def candidate_score(scales: dict[str, np.ndarray], rows: dict[str, int]) -> int:
    matched = 0
    for key, expected_rows in rows.items():
        scale = scales.get(key)
        if scale is None:
            continue
        if scale.ndim == 1 and scale.shape[0] == expected_rows:
            matched += 1
    return matched


def discover_real_scales(rows: dict[str, int], search_roots: list[Path]) -> tuple[Path, dict[str, np.ndarray], dict[str, Any]] | None:
    best: tuple[int, Path, dict[str, np.ndarray], dict[str, Any]] | None = None
    patterns = ("*awq*.json", "*awq*.npz", "*scale*.json", "*scale*.npz")
    for root in search_roots:
        if not root.exists():
            continue
        for pattern in patterns:
            for path in root.rglob(pattern):
                candidate = load_scale_candidate(path)
                if candidate is None:
                    continue
                scales, meta = candidate
                score = candidate_score(scales, rows)
                if score == 0:
                    continue
                if best is None or score > best[0]:
                    best = (score, path, scales, meta)
    if best is None:
        return None
    _, path, scales, meta = best
    meta["matched_tensors"] = candidate_score(scales, rows)
    meta["mode"] = meta.get("mode", "real_discovered")
    return path, scales, meta


def build_identity_bundle(rows: dict[str, int], model_dir: Path, search_roots: list[Path]) -> dict[str, Any]:
    return {
        "metadata": {
            "mode": "identity_noop",
            "source_model_dir": str(model_dir),
            "note": "No explicit AWQ scale/checkpoint file was found. Identity scales keep the export numerically unchanged while making the missing AWQ input explicit.",
            "search_roots": [str(p) for p in search_roots],
        },
        "scales": {
            key: [1.0] * rows_count
            for key, rows_count in rows.items()
        },
    }


def main() -> int:
    args = parse_args()
    model_dir = args.model_dir.expanduser().resolve()
    model_path = model_dir / "model.safetensors"
    if not model_path.exists():
        raise SystemExit(f"missing model.safetensors: {model_path}")

    search_roots = [model_dir]
    search_roots.extend(root.expanduser().resolve() for root in args.search_root)
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent.parent
    for extra in [repo_root, Path(r"E:\fpga_work\smolvlm2-kv260-hls"), Path(r"E:\fpga_awq_bundle")]:
        if extra.exists():
            search_roots.append(extra.resolve())

    with safe_open(str(model_path), framework="pt", device="cpu") as reader:
        rows = supported_tensor_rows(reader)

    selected_scale_path: Path
    written_output = args.output.expanduser().resolve()
    written_output.parent.mkdir(parents=True, exist_ok=True)

    discovered = None if args.mode == "identity" else discover_real_scales(rows, search_roots)
    if discovered is not None:
        found_path, scales, meta = discovered
        payload = {
            "metadata": meta,
            "scales": {
                key: np.asarray(value, dtype=np.float32).tolist()
                for key, value in scales.items()
                if key in rows and value.ndim == 1 and value.shape[0] == rows[key]
            },
        }
        written_output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        selected_scale_path = written_output
        print(f"[AWQ] discovered real scale file: {found_path}")
    else:
        if args.mode == "require-real":
            raise SystemExit("no valid AWQ scale/checkpoint-derived scale file found in the searched directories")
        payload = build_identity_bundle(rows, model_dir, search_roots)
        written_output.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        selected_scale_path = written_output
        print("[AWQ] no real AWQ scale file found; wrote identity_noop scale bundle")

    print(f"[AWQ] bundle: {selected_scale_path}")

    if args.run_export:
        export_script = script_dir / "export_kv260_awq.py"
        export_dir = args.export_dir.expanduser().resolve()
        cmd = [
            sys.executable,
            str(export_script),
            "--model-dir", str(model_dir),
            "--output-dir", str(export_dir),
            "--awq-scales", str(selected_scale_path),
        ]
        subprocess.run(cmd, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
