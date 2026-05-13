#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors import safe_open


GROUP_SIZE = 32
AXI256_BYTES = 32

C = 960
H_KV = 5
D_HEAD = 64
FFN_DIM = 2560
NUM_LAYERS = 32
VOCAB = 49280

VIT_TOKENS = 1024
VIT_C = 768
VIT_QKV = 2304
VIT_FFN = 3072
IMAGE_TOKENS = 64
CONNECTOR_IN = 12288
CONNECTOR_OUT = 960


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export local SmolVLM2 safetensors into KV260 W4A8 hardware_export assets."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(r"E:\AICAS\code\my_smolvlm_model"),
        help="Local HuggingFace model directory containing model.safetensors.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("quantized_weights") / "hardware_export",
        help="Destination hardware_export directory.",
    )
    parser.add_argument(
        "--awq-scales",
        type=Path,
        default=None,
        help="Optional JSON/NPZ file with AWQ scale vectors keyed by tensor name. Legacy row-wise and input-channel scale layouts are both accepted.",
    )
    parser.add_argument(
        "--student-state",
        type=Path,
        default=None,
        help="Optional PyTorch checkpoint containing repaired multimodal weights and awq_input_scale buffers.",
    )
    parser.add_argument(
        "--scheme-manifest",
        type=Path,
        default=None,
        help="Optional scheme_manifest.json paired with --student-state for manifest provenance.",
    )
    parser.add_argument(
        "--scheme-name",
        default="w4a8_awq_g32",
        help="Scheme name written into the manifest.",
    )
    return parser.parse_args()


def tensor_to_numpy(reader: Any, name: str) -> np.ndarray:
    return reader.get_tensor(name).detach().float().cpu().numpy()


def apply_awq_scale(name: str, matrix: np.ndarray, scales: dict[str, np.ndarray]) -> np.ndarray:
    scale = scales.get(name)
    if scale is None:
        return matrix
    scale = np.asarray(scale, dtype=np.float32)
    if scale.ndim != 1:
        raise ValueError(f"AWQ scale for {name} must be 1-D, got {scale.shape}")
    if scale.shape[0] == matrix.shape[1]:
        return matrix * scale[None, :]
    if scale.shape[0] == matrix.shape[0]:
        return matrix * scale[:, None]
    raise ValueError(
        f"AWQ scale for {name} has shape {scale.shape}, expected ({matrix.shape[1]},) or legacy ({matrix.shape[0]},)"
    )


def load_awq_scale_bundle(path: Path | None) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    if path is None:
        return {}, {}
    path = path.expanduser().resolve()
    if path.suffix.lower() == ".npz":
        data = np.load(path)
        scales = {key: np.asarray(data[key], dtype=np.float32) for key in data.files}
        return scales, {
            "format": "npz",
            "path": str(path),
            "tensor_count": len(scales),
        }

    payload = json.loads(path.read_text(encoding="utf-8"))
    metadata: dict[str, Any] = {}
    if isinstance(payload, dict) and isinstance(payload.get("scales"), dict):
        metadata = dict(payload.get("metadata") or {})
        payload = payload["scales"]

    out: dict[str, np.ndarray] = {}
    for key, value in payload.items():
        out[key] = np.asarray(value, dtype=np.float32)

    metadata.setdefault("format", "json")
    metadata.setdefault("path", str(path))
    metadata["tensor_count"] = len(out)
    return out, metadata


def load_student_state(path: Path | None) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    if path is None:
        return {}, {}
    path = path.expanduser().resolve()
    payload = torch.load(str(path), map_location="cpu")
    state_dict = payload.get("state_dict", payload) if isinstance(payload, dict) else payload
    if not isinstance(state_dict, dict):
        raise ValueError(f"student state at {path} is not a state-dict-like object")
    awq_scale_tensors = sum(1 for key in state_dict if key.endswith(".awq_input_scale"))
    lora_pairs = sum(1 for key in state_dict if key.endswith(".lora_a"))
    return state_dict, {
        "path": str(path),
        "tensor_count": len(state_dict),
        "checkpoint_type": type(payload).__name__,
        "awq_scale_tensor_count": awq_scale_tensors,
        "lora_adapter_count": lora_pairs,
    }


def load_scheme_manifest(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    path = path.expanduser().resolve()
    return json.loads(path.read_text(encoding="utf-8"))


def state_tensor_to_numpy(state_dict: dict[str, torch.Tensor], name: str) -> np.ndarray | None:
    tensor = state_dict.get(name)
    if tensor is None or not torch.is_tensor(tensor):
        return None
    return tensor.detach().float().cpu().numpy()


def checkpoint_weight_to_numpy(state_dict: dict[str, torch.Tensor], weight_name: str) -> np.ndarray | None:
    weight = state_dict.get(weight_name)
    if weight is None or not torch.is_tensor(weight):
        return None

    out = weight.detach().float().cpu()
    prefix = weight_name[:-len(".weight")] if weight_name.endswith(".weight") else weight_name
    lora_a = state_dict.get(prefix + ".lora_a")
    lora_b = state_dict.get(prefix + ".lora_b")
    if torch.is_tensor(lora_a) and torch.is_tensor(lora_b):
        out = out + (lora_b.detach().float().cpu() @ lora_a.detach().float().cpu())

    has_scale = state_dict.get(prefix + ".has_awq_scale")
    scale = state_dict.get(prefix + ".awq_input_scale")
    if torch.is_tensor(has_scale) and bool(has_scale.item()) and torch.is_tensor(scale):
        out = out * scale.detach().float().cpu().unsqueeze(0)

    return out.numpy()


def resolve_tensor(
    reader: Any,
    state_dict: dict[str, torch.Tensor],
    name: str,
    awq_scales: dict[str, np.ndarray],
    *,
    is_weight: bool,
) -> np.ndarray:
    if is_weight:
        matrix = checkpoint_weight_to_numpy(state_dict, name)
        if matrix is not None:
            return matrix
    else:
        tensor = state_tensor_to_numpy(state_dict, name)
        if tensor is not None:
            return tensor

    base = tensor_to_numpy(reader, name)
    if is_weight:
        return apply_awq_scale(name, base, awq_scales)
    return base


def quantize_w4_symmetric(matrix: np.ndarray, group_size: int = GROUP_SIZE) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    out_f, in_f = matrix.shape
    if in_f % group_size != 0:
        raise ValueError(f"in_features {in_f} must be divisible by {group_size}")
    groups = in_f // group_size
    w = matrix.astype(np.float32).reshape(out_f, groups, group_size)
    absmax = np.maximum(np.abs(w).max(axis=-1, keepdims=True), 1.0e-8)
    scale = absmax / 7.0
    q_signed = np.clip(np.round(w / scale), -8, 7).astype(np.int16)
    q_u4 = (q_signed + 8).astype(np.uint8)
    flat = q_u4.reshape(out_f, in_f)
    packed = (flat[:, 0::2] & 0xF) | ((flat[:, 1::2] & 0xF) << 4)

    # HLS dequant path interprets scale as Q4.4-ish and shifts by 4.
    scale_i8 = np.clip(np.round(scale.squeeze(-1) * 16.0), 1, 127).astype(np.int8)
    zero_i8 = np.full((out_f, groups), 8, dtype=np.int8)
    return packed.astype(np.uint8), scale_i8, zero_i8


def pack_matrix(matrix: np.ndarray, group_size: int = GROUP_SIZE) -> tuple[bytes, bytes]:
    packed, scales, zeros = quantize_w4_symmetric(matrix, group_size)
    meta = np.stack([scales, zeros], axis=-1).reshape(packed.shape[0], -1)
    return packed.tobytes(), meta.tobytes()


def append_full_matrix(blob_w: bytearray, blob_m: bytearray, manifest: list[dict[str, Any]], name: str, matrix: np.ndarray) -> None:
    w_offset = len(blob_w)
    m_offset = len(blob_m)
    packed, meta = pack_matrix(matrix)
    blob_w.extend(packed)
    blob_m.extend(meta)
    manifest.append({
        "name": name,
        "M": VIT_TOKENS,
        "K": int(matrix.shape[1]),
        "N": int(matrix.shape[0]),
        "w_offset_bytes": w_offset,
        "meta_offset_bytes": m_offset,
        "w_offset_axi256": w_offset // AXI256_BYTES,
        "meta_offset_axi256": m_offset // AXI256_BYTES,
        "quant": "w4a8_g32_awq_folded",
    })


def append_half_split_matrix(blob_w0: bytearray, blob_w1: bytearray, blob_m0: bytearray, blob_m1: bytearray, matrix: np.ndarray) -> None:
    packed, scales, zeros = quantize_w4_symmetric(matrix)
    half = packed.shape[0] // 2
    meta = np.stack([scales, zeros], axis=-1).reshape(packed.shape[0], -1)
    blob_w0.extend(packed[:half].tobytes())
    blob_w1.extend(packed[half:].tobytes())
    blob_m0.extend(meta[:half].tobytes())
    blob_m1.extend(meta[half:].tobytes())


def append_native_q8(blob: bytearray, tensors: list[dict[str, Any]], name: str, matrix: np.ndarray, domain: str) -> None:
    out_f, in_f = matrix.shape
    if in_f % GROUP_SIZE != 0:
        return
    offset = len(blob)
    w = matrix.astype(np.float32).reshape(out_f, in_f // GROUP_SIZE, GROUP_SIZE)
    absmax = np.maximum(np.abs(w).max(axis=-1, keepdims=True), 1.0e-8)
    scale = (absmax / 127.0).astype(np.float32)
    q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
    for r in range(out_f):
        for g in range(in_f // GROUP_SIZE):
            blob.extend(np.asarray(scale[r, g, 0], dtype=np.float16).tobytes())
            blob.extend(q[r, g].tobytes())
    tensors.append({
        "domain": domain,
        "name": name,
        "K": int(in_f),
        "N": int(out_f),
        "offset_bytes": offset,
        "nbytes": len(blob) - offset,
        "quant": "q8_0",
    })


def text_key(layer: int, suffix: str) -> str:
    return f"model.text_model.layers.{layer}.{suffix}"


def vision_key(layer: int, suffix: str) -> str:
    return f"model.vision_model.encoder.layers.{layer}.{suffix}"


def write_decoder(reader: Any, state_dict: dict[str, torch.Tensor], out_dir: Path, manifest: dict[str, Any], awq_scales: dict[str, np.ndarray]) -> None:
    w0 = bytearray()
    w1 = bytearray()
    m0 = bytearray()
    m1 = bytearray()
    gamma_attn = bytearray()
    gamma_ffn = bytearray()
    native = bytearray()
    native_tensors: list[dict[str, Any]] = []

    for layer in range(NUM_LAYERS):
        layer_w_offset = len(w0)
        layer_m_offset = len(m0)
        q = resolve_tensor(reader, state_dict, text_key(layer, "self_attn.q_proj.weight"), awq_scales, is_weight=True)
        k = resolve_tensor(reader, state_dict, text_key(layer, "self_attn.k_proj.weight"), awq_scales, is_weight=True)
        v = resolve_tensor(reader, state_dict, text_key(layer, "self_attn.v_proj.weight"), awq_scales, is_weight=True)
        o = resolve_tensor(reader, state_dict, text_key(layer, "self_attn.o_proj.weight"), awq_scales, is_weight=True)
        gate = resolve_tensor(reader, state_dict, text_key(layer, "mlp.gate_proj.weight"), awq_scales, is_weight=True)
        up = resolve_tensor(reader, state_dict, text_key(layer, "mlp.up_proj.weight"), awq_scales, is_weight=True)
        down = resolve_tensor(reader, state_dict, text_key(layer, "mlp.down_proj.weight"), awq_scales, is_weight=True)

        append_half_split_matrix(w0, w1, m0, m1, np.concatenate([q, k, v], axis=0))
        append_half_split_matrix(w0, w1, m0, m1, o)
        append_half_split_matrix(w0, w1, m0, m1, np.concatenate([gate, up], axis=0))
        append_half_split_matrix(w0, w1, m0, m1, down)

        g1 = resolve_tensor(reader, state_dict, text_key(layer, "input_layernorm.weight"), awq_scales, is_weight=False)
        g2 = resolve_tensor(reader, state_dict, text_key(layer, "post_attention_layernorm.weight"), awq_scales, is_weight=False)
        gamma_attn.extend(np.clip(np.round(g1 * 64.0), -127, 127).astype(np.int8).tobytes())
        gamma_ffn.extend(np.clip(np.round(g2 * 64.0), -127, 127).astype(np.int8).tobytes())

        manifest["decoder_layers"].append({
            "layer": layer,
            "w_offset_bytes": layer_w_offset,
            "meta_offset_bytes": layer_m_offset,
            "w_offset_axi256": layer_w_offset // AXI256_BYTES,
            "meta_offset_axi256": layer_m_offset // AXI256_BYTES,
            "matrices": [
                {"name": "qkv", "K": C, "N": C + H_KV * D_HEAD * 2},
                {"name": "attn_out", "K": C, "N": C},
                {"name": "gate_up", "K": C, "N": FFN_DIM * 2},
                {"name": "down", "K": FFN_DIM, "N": C},
            ],
        })

        append_native_q8(native, native_tensors, f"blk.{layer}.attn_q.weight", q, "text")
        append_native_q8(native, native_tensors, f"blk.{layer}.attn_k.weight", k, "text")
        append_native_q8(native, native_tensors, f"blk.{layer}.attn_v.weight", v, "text")
        append_native_q8(native, native_tensors, f"blk.{layer}.attn_output.weight", o, "text")
        append_native_q8(native, native_tensors, f"blk.{layer}.ffn_gate.weight", gate, "text")
        append_native_q8(native, native_tensors, f"blk.{layer}.ffn_up.weight", up, "text")
        append_native_q8(native, native_tensors, f"blk.{layer}.ffn_down.weight", down, "text")

    lm = resolve_tensor(reader, state_dict, "lm_head.weight", awq_scales, is_weight=True)
    packed, scales, zeros = quantize_w4_symmetric(lm)
    half = packed.shape[0] // 2
    meta = np.stack([scales, zeros], axis=-1).reshape(packed.shape[0], -1)
    (out_dir / "lmhead_wgt_half0.bin").write_bytes(packed[:half].tobytes())
    (out_dir / "lmhead_wgt_half1.bin").write_bytes(packed[half:].tobytes())
    (out_dir / "lmhead_meta_half0.bin").write_bytes(meta[:half].tobytes())
    (out_dir / "lmhead_meta_half1.bin").write_bytes(meta[half:].tobytes())
    append_native_q8(native, native_tensors, "output.weight", lm, "text")

    (out_dir / "weights_half0.bin").write_bytes(w0)
    (out_dir / "weights_half1.bin").write_bytes(w1)
    (out_dir / "meta_half0.bin").write_bytes(m0)
    (out_dir / "meta_half1.bin").write_bytes(m1)
    (out_dir / "gamma_attn.bin").write_bytes(gamma_attn)
    (out_dir / "gamma_ffn.bin").write_bytes(gamma_ffn)
    (out_dir / "native_q8_0_weights.bin").write_bytes(native)
    manifest["native_backend"] = {
        "weights_file": "native_q8_0_weights.bin",
        "tensor_quant": "q8_0",
        "tensors": native_tensors,
    }


def write_vision(reader: Any, state_dict: dict[str, torch.Tensor], out_dir: Path, manifest: dict[str, Any], awq_scales: dict[str, np.ndarray]) -> None:
    vision_w = bytearray()
    vision_m = bytearray()

    patch = resolve_tensor(reader, state_dict, "model.vision_model.embeddings.patch_embedding.weight", awq_scales, is_weight=True).reshape(VIT_C, VIT_C)
    append_full_matrix(vision_w, vision_m, manifest["vision_layers"], "patch_embed", patch)

    for layer in range(12):
        q = resolve_tensor(reader, state_dict, vision_key(layer, "self_attn.q_proj.weight"), awq_scales, is_weight=True)
        k = resolve_tensor(reader, state_dict, vision_key(layer, "self_attn.k_proj.weight"), awq_scales, is_weight=True)
        v = resolve_tensor(reader, state_dict, vision_key(layer, "self_attn.v_proj.weight"), awq_scales, is_weight=True)
        out = resolve_tensor(reader, state_dict, vision_key(layer, "self_attn.out_proj.weight"), awq_scales, is_weight=True)
        fc1 = resolve_tensor(reader, state_dict, vision_key(layer, "mlp.fc1.weight"), awq_scales, is_weight=True)
        fc2 = resolve_tensor(reader, state_dict, vision_key(layer, "mlp.fc2.weight"), awq_scales, is_weight=True)
        append_full_matrix(vision_w, vision_m, manifest["vision_layers"], f"blk.{layer}.qkv", np.concatenate([q, k, v], axis=0))
        append_full_matrix(vision_w, vision_m, manifest["vision_layers"], f"blk.{layer}.attn_out", out)
        append_full_matrix(vision_w, vision_m, manifest["vision_layers"], f"blk.{layer}.ffn_up", fc1)
        append_full_matrix(vision_w, vision_m, manifest["vision_layers"], f"blk.{layer}.ffn_down", fc2)

    connector_w = bytearray()
    connector_m = bytearray()
    conn = resolve_tensor(reader, state_dict, "model.connector.modality_projection.proj.weight", awq_scales, is_weight=True)
    conn_w_off = len(connector_w)
    conn_m_off = len(connector_m)
    packed, meta = pack_matrix(conn)
    connector_w.extend(packed)
    connector_m.extend(meta)

    manifest["connector"] = {
        "name": "connector.projector",
        "M": IMAGE_TOKENS,
        "K": CONNECTOR_IN,
        "N": CONNECTOR_OUT,
        "w_offset_bytes": conn_w_off,
        "meta_offset_bytes": conn_m_off,
        "w_offset_axi256": conn_w_off // AXI256_BYTES,
        "meta_offset_axi256": conn_m_off // AXI256_BYTES,
        "quant": "w4a8_g32_awq_folded",
    }

    (out_dir / "vision_wgt.bin").write_bytes(vision_w)
    (out_dir / "vision_meta.bin").write_bytes(vision_m)
    (out_dir / "connector_wgt.bin").write_bytes(connector_w)
    (out_dir / "connector_meta.bin").write_bytes(connector_m)


def write_manifest(
    out_dir: Path,
    manifest: dict[str, Any],
    scheme_name: str,
    model_dir: Path,
    awq_scales: dict[str, np.ndarray],
    awq_meta: dict[str, Any],
    student_meta: dict[str, Any],
    scheme_manifest: dict[str, Any],
) -> None:
    awq_fold_source = "student_state" if student_meta else ("awq_scales_file" if awq_scales else "none")
    if student_meta:
        awq_note = "Real multimodal AWQ scales were folded from --student-state awq_input_scale buffers."
    elif awq_scales:
        awq_note = "AWQ scales were folded from --awq-scales."
    else:
        awq_note = "No AWQ calibration source was supplied; export is W4A8 RTN-compatible only."
    artifacts = [
        "vision_wgt.bin", "vision_meta.bin",
        "connector_wgt.bin", "connector_meta.bin",
        "weights_half0.bin", "weights_half1.bin",
        "meta_half0.bin", "meta_half1.bin",
        "gamma_attn.bin", "gamma_ffn.bin",
        "lmhead_wgt_half0.bin", "lmhead_wgt_half1.bin",
        "lmhead_meta_half0.bin", "lmhead_meta_half1.bin",
        "native_q8_0_weights.bin",
    ]
    manifest.update({
        "source_model_dir": str(model_dir),
        "version": 3,
        "kv260_status": "native_w4a8_ready_host_folded_awq",
        "scheme": {
            "name": scheme_name,
            "weight_bits": 4,
            "activation_bits": 8,
            "group_size": GROUP_SIZE,
            "awq_scales": bool(awq_scales) or bool(student_meta),
            "awq_fold_source": awq_fold_source,
            "note": awq_note,
        },
        "awq_scale_file": awq_meta.get("path"),
        "awq_scale_tensor_count": awq_meta.get("tensor_count", 0),
        "awq_scale_metadata": awq_meta,
        "student_state": student_meta,
        "scheme_manifest": scheme_manifest if scheme_manifest else None,
        "artifacts": artifacts,
        "kernel_layout": {
            "decoder_split": {
                "kernel_names": [
                    "smolvlm2_residual_norm_core",
                    "smolvlm2_w4a8_gemm_core",
                    "smolvlm2_elemwise_core",
                    "smolvlm2_attention_core",
                ],
                "artifacts": [
                    "weights_half0.bin", "weights_half1.bin",
                    "meta_half0.bin", "meta_half1.bin",
                    "gamma_attn.bin", "gamma_ffn.bin",
                ],
            },
            "lmhead": {
                "kernel_name": "smolvlm2_lmhead_kernel",
                "artifacts": [
                    "lmhead_wgt_half0.bin", "lmhead_wgt_half1.bin",
                    "lmhead_meta_half0.bin", "lmhead_meta_half1.bin",
                ],
            },
            "vision_connector": {
                "artifacts": [
                    "vision_wgt.bin", "vision_meta.bin",
                    "connector_wgt.bin", "connector_meta.bin",
                ],
            },
        },
        "artifact_bytes": {name: (out_dir / name).stat().st_size for name in artifacts if (out_dir / name).exists()},
    })
    text = json.dumps(manifest, indent=2, ensure_ascii=False)
    (out_dir / "hardware_export_manifest.json").write_text(text, encoding="utf-8")
    (out_dir / "hardware_export_manifest.repaired.json").write_text(text, encoding="utf-8")


def main() -> int:
    args = parse_args()
    model_dir = args.model_dir.expanduser().resolve()
    model_path = model_dir / "model.safetensors"
    if not model_path.exists():
        raise SystemExit(f"missing model.safetensors: {model_path}")

    out_dir = args.output_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    awq_scales, awq_meta = load_awq_scale_bundle(args.awq_scales)
    student_state, student_meta = load_student_state(args.student_state)
    scheme_manifest = load_scheme_manifest(args.scheme_manifest)
    manifest: dict[str, Any] = {
        "decoder_layers": [],
        "vision_layers": [],
        "connector": {},
    }

    with safe_open(str(model_path), framework="pt", device="cpu") as reader:
        write_decoder(reader, student_state, out_dir, manifest, awq_scales)
        write_vision(reader, student_state, out_dir, manifest, awq_scales)

    write_manifest(out_dir, manifest, args.scheme_name, model_dir, awq_scales, awq_meta, student_meta, scheme_manifest)
    print(f"KV260 hardware export written to {out_dir}")
    print(f"manifest: {out_dir / 'hardware_export_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
