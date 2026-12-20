#!/usr/bin/env python3
"""Convert a Style-Bert-VITS2 checkpoint to GGUF files.

Two GGUF files are produced:

  * the VITS acoustic model (text encoder, duration predictors, flow, decoder)
  * an optional DeBERTa-v2 feature extractor used by Style-Bert-VITS2's
    Japanese frontend

Only the parts required for inference are written.  In particular the
posterior encoder, discriminators, and the SDP's training-only posterior
flows are skipped.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    from safetensors import safe_open
except ImportError as exc:  # pragma: no cover
    raise SystemExit("safetensors is required: pip install safetensors numpy") from exc


# ---------------------------------------------------------------------------
# GGUF writer
# ---------------------------------------------------------------------------

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1


def _write_string(buf: bytearray, value: str) -> None:
    data = value.encode("utf-8")
    buf += struct.pack("<Q", len(data))
    buf += data


class GGUFWriter:
    def __init__(self, alignment: int = GGUF_DEFAULT_ALIGNMENT) -> None:
        self.alignment = alignment
        self.kv: list[tuple[str, int, Any]] = []
        self.tensors: list[tuple[str, np.ndarray, int]] = []

    def add_kv(self, key: str, value: Any, value_type: int | None = None) -> None:
        if value_type is None:
            if isinstance(value, bool):
                value_type = GGUF_TYPE_BOOL
            elif isinstance(value, (int, np.integer)):
                value_type = GGUF_TYPE_UINT32
                value = int(value)
            elif isinstance(value, (float, np.floating)):
                value_type = GGUF_TYPE_FLOAT32
                value = float(value)
            elif isinstance(value, str):
                value_type = GGUF_TYPE_STRING
            elif isinstance(value, (list, tuple)):
                if value and all(isinstance(v, str) for v in value):
                    value_type = GGUF_TYPE_ARRAY
                    value = list(value)
                elif value and all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in value):
                    value_type = GGUF_TYPE_ARRAY
                    value = [int(v) for v in value]
                elif value and all(isinstance(v, (float, np.floating)) for v in value):
                    value_type = GGUF_TYPE_ARRAY
                    value = [float(v) for v in value]
                else:
                    raise ValueError(f"cannot infer GGUF type for {key!r}")
            else:
                raise ValueError(f"cannot infer GGUF type for {key!r}: {type(value)}")
        self.kv.append((key, value_type, value))

    def add_tensor(self, name: str, array: np.ndarray, dtype: str = "f32") -> None:
        if len(name.encode("utf-8")) >= 64:
            raise ValueError(f"tensor name too long for ggml ({len(name.encode())} bytes): {name}")
        array = np.ascontiguousarray(array)
        if dtype == "f16":
            array = array.astype(np.float16)
            ggml_type = GGML_TYPE_F16
        elif dtype == "f32":
            array = array.astype(np.float32)
            ggml_type = GGML_TYPE_F32
        else:
            raise ValueError(f"unsupported dtype: {dtype}")
        self.tensors.append((name, array, ggml_type))

    @staticmethod
    def _write_kv(buf: bytearray, key: str, value_type: int, value: Any) -> None:
        _write_string(buf, key)
        buf += struct.pack("<I", value_type)
        if value_type == GGUF_TYPE_BOOL:
            buf += struct.pack("<B", 1 if value else 0)
        elif value_type == GGUF_TYPE_UINT32:
            buf += struct.pack("<I", int(value))
        elif value_type == GGUF_TYPE_INT32:
            buf += struct.pack("<i", int(value))
        elif value_type == GGUF_TYPE_FLOAT32:
            buf += struct.pack("<f", float(value))
        elif value_type == GGUF_TYPE_STRING:
            _write_string(buf, str(value))
        elif value_type == GGUF_TYPE_ARRAY:
            if not value:
                raise ValueError("empty GGUF arrays need an explicit element type")
            if isinstance(value[0], str):
                elem_type = GGUF_TYPE_STRING
            elif isinstance(value[0], bool):
                elem_type = GGUF_TYPE_BOOL
            elif isinstance(value[0], float):
                elem_type = GGUF_TYPE_FLOAT32
            else:
                elem_type = GGUF_TYPE_INT32
            buf += struct.pack("<IQ", elem_type, len(value))
            for item in value:
                if elem_type == GGUF_TYPE_STRING:
                    _write_string(buf, item)
                elif elem_type == GGUF_TYPE_BOOL:
                    buf += struct.pack("<B", 1 if item else 0)
                elif elem_type == GGUF_TYPE_FLOAT32:
                    buf += struct.pack("<f", float(item))
                else:
                    buf += struct.pack("<i", int(item))
        else:
            raise ValueError(f"unsupported GGUF type: {value_type}")

    def write(self, path: Path) -> None:
        # Compute tensor data offsets.
        offsets: list[int] = []
        cursor = 0
        for _, array, _ in self.tensors:
            offsets.append(cursor)
            cursor += array.nbytes
            cursor = (cursor + self.alignment - 1) // self.alignment * self.alignment

        header = bytearray()
        header += GGUF_MAGIC
        header += struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kv))
        for key, value_type, value in self.kv:
            self._write_kv(header, key, value_type, value)
        for (name, array, ggml_type), offset in zip(self.tensors, offsets):
            _write_string(header, name)
            header += struct.pack("<I", array.ndim)
            for dim in array.shape:
                header += struct.pack("<Q", dim)
            header += struct.pack("<IQ", ggml_type, offset)
        while len(header) % self.alignment:
            header += b"\x00"

        with open(path, "wb") as f:
            f.write(header)
            for (_, array, _), offset in zip(self.tensors, offsets):
                # Write padding before the tensor if the previous tensor was smaller.
                current = f.tell() - len(header)
                if current < offset:
                    f.write(b"\x00" * (offset - current))
                # ggml stores the first dimension contiguously (ne0 is the
                # fastest-varying axis).  NumPy's C order has the last axis
                # fastest, so write the tensor in Fortran order.
                f.write(array.tobytes(order="F"))
            # Final alignment padding.
            end = len(header) + cursor
            current = f.tell()
            if current < end:
                f.write(b"\x00" * (end - current))


# ---------------------------------------------------------------------------
# Style-Bert-VITS2 constants
# ---------------------------------------------------------------------------

PUNCTUATIONS = ["!", "?", "…", ",", ".", "'", "-"]

ZH_SYMBOLS = [
    "E", "En", "a", "ai", "an", "ang", "ao", "b", "c", "ch", "d", "e", "ei",
    "en", "eng", "er", "f", "g", "h", "i", "i0", "ia", "ian", "iang", "iao",
    "ie", "in", "ing", "iong", "ir", "iu", "j", "k", "l", "m", "n", "o", "ong",
    "ou", "p", "q", "r", "s", "sh", "t", "u", "ua", "uai", "uan", "uang", "ui",
    "un", "uo", "v", "van", "ve", "vn", "w", "x", "y", "z", "zh", "AA", "EE",
    "OO",
]
JP_SYMBOLS = [
    "N", "a", "a:", "b", "by", "ch", "d", "dy", "e", "e:", "f", "g", "gy", "h",
    "hy", "i", "i:", "j", "k", "ky", "m", "my", "n", "ny", "o", "o:", "p", "py",
    "q", "r", "ry", "s", "sh", "t", "ts", "ty", "u", "u:", "w", "y", "z", "zy",
]
EN_SYMBOLS = [
    "aa", "ae", "ah", "ao", "aw", "ay", "b", "ch", "d", "dh", "eh", "er", "ey",
    "f", "g", "hh", "ih", "iy", "jh", "k", "l", "m", "n", "ng", "ow", "oy", "p",
    "r", "s", "sh", "t", "th", "uh", "uw", "V", "w", "y", "z", "zh",
]
SYMBOLS = ["_"] + sorted(set(ZH_SYMBOLS + JP_SYMBOLS + EN_SYMBOLS)) + PUNCTUATIONS + ["SP", "UNK"]

LANGUAGE_ID_MAP = {"ZH": 0, "JP": 1, "EN": 2}
LANGUAGE_TONE_START_MAP = {"ZH": 0, "JP": 6, "EN": 10}
NUM_TONES = 12
NUM_LANGUAGES = 3


# ---------------------------------------------------------------------------
# Checkpoint handling
# ---------------------------------------------------------------------------


def load_safetensors(path: Path) -> dict[str, np.ndarray]:
    tensors: dict[str, np.ndarray] = {}
    with safe_open(str(path), framework="numpy") as f:
        for key in f.keys():
            tensors[key] = np.asarray(f.get_tensor(key))
    return tensors


def resolve_weight_norm(tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Reconstruct plain ``.weight`` tensors from weight_norm/parametrization keys."""
    result: dict[str, np.ndarray] = {}
    skip: set[str] = set()

    for key in list(tensors):
        for suffix in (".weight_g", ".parametrizations.weight.original0"):
            if key.endswith(suffix):
                base = key[: -len(suffix)]
                v_key = base + (
                    ".weight_v"
                    if suffix == ".weight_g"
                    else ".parametrizations.weight.original1"
                )
                if v_key in tensors:
                    g = tensors[key]
                    v = tensors[v_key]
                    dims = tuple(range(1, v.ndim))
                    norm = np.sqrt(np.sum(v.astype(np.float32) ** 2, axis=dims, keepdims=True))
                    norm = np.maximum(norm, 1e-12)
                    result[base + ".weight"] = (g.astype(np.float32) * v.astype(np.float32) / norm).astype(np.float32)
                    skip.add(key)
                    skip.add(v_key)
                break

    for key, value in tensors.items():
        if key in skip:
            continue
        if key.endswith(".weight_g") or key.endswith(".weight_v"):
            continue
        if ".parametrizations.weight." in key:
            continue
        result[key] = value
    return result


def _is_embedding(name: str) -> bool:
    return name.endswith("emb.weight") or name.endswith("emb_g.weight") or (
        name.endswith("tone_emb.weight") or name.endswith("language_emb.weight")
    )


def _is_conv_transpose(name: str) -> bool:
    return name.startswith("dec.ups.") and name.endswith(".weight")


def _is_depthwise(name: str) -> bool:
    return ".convs_sep." in name and name.endswith(".weight")


def _is_relative_embedding(name: str) -> bool:
    return name.endswith(".emb_rel_k") or name.endswith(".emb_rel_v")


def convert_vits_tensor(name: str, value: np.ndarray) -> np.ndarray:
    """Return a tensor in ggml/GGUF dimension order."""
    value = np.asarray(value)
    if name.endswith("style_vectors"):
        return np.ascontiguousarray(value.T.astype(np.float32))  # [hidden, n_styles]
    if name.endswith("sdp.flows.0.m") or name.endswith("sdp.flows.0.logs"):
        return np.ascontiguousarray(value.reshape(-1).astype(np.float32))
    if _is_relative_embedding(name):
        # PyTorch: [1, 2*window+1, k_channels] -> [k_channels, 2*window+1]
        return np.ascontiguousarray(np.squeeze(value, axis=0).T.astype(np.float32))
    if name.endswith(".bias") or name.endswith(".gamma") or name.endswith(".beta"):
        return np.ascontiguousarray(value.astype(np.float32))
    if name.endswith(".weight"):
        if _is_embedding(name):
            # [n_tokens, hidden] -> [hidden, n_tokens]
            return np.ascontiguousarray(value.T.astype(np.float32))
        if _is_conv_transpose(name):
            # [in, out, k] -> [k, out, in]
            return np.ascontiguousarray(np.transpose(value, (2, 1, 0)).astype(np.float32))
        if _is_depthwise(name):
            # [channels, 1, k] -> [k, 1, channels]
            return np.ascontiguousarray(np.transpose(value, (2, 1, 0)).astype(np.float32))
        if value.ndim == 2:
            # Linear: [out, in] -> [in, out]
            return np.ascontiguousarray(value.T.astype(np.float32))
        if value.ndim == 3:
            # Conv1d: [out, in, k] -> [k, in, out]
            return np.ascontiguousarray(np.transpose(value, (2, 1, 0)).astype(np.float32))
    return np.ascontiguousarray(value.astype(np.float32))


def _keep_vits_key(key: str, is_jp_extra: bool) -> bool:
    if key in ("iteration",):
        return False
    if key.startswith(("enc_q.", "ref_enc.", "discriminator.", "mpd.", "msd.", "wd.", "dur_disc.")):
        return False
    if key.startswith("sdp.post_"):
        return False
    if key.startswith("sdp.flows."):
        # Keep the inverse path (elementwise affine, conv flows) and the
        # training-only posterior flows are filtered above.
        return True
    if key.startswith("enc_p."):
        if is_jp_extra and key.startswith(("enc_p.ja_bert_proj.", "enc_p.en_bert_proj.")):
            return False
        return True
    return key.startswith(("sdp.", "flow.", "dp.", "dec.", "emb_g."))


def _ids_to_names(mapping: dict[str, int] | None, count: int) -> list[str]:
    if not mapping:
        return [str(i) for i in range(count)]
    names = [""] * count
    for name, idx in mapping.items():
        if 0 <= int(idx) < count:
            names[int(idx)] = str(name)
    for i, name in enumerate(names):
        if name == "":
            names[i] = str(i)
    return names


def write_vits_gguf(
    model_path: Path,
    config_path: Path,
    style_vectors_path: Path | None,
    output_path: Path,
    dtype: str,
) -> None:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    version = str(config.get("version", "2.0"))
    data = config.get("data", {})
    model = config.get("model", {})
    is_jp_extra = version.endswith("JP-Extra") or bool(data.get("use_jp_extra", False))
    n_speakers = int(data.get("n_speakers", 1))
    gin_channels = int(model.get("gin_channels", 256))
    n_flow_layer = int(model.get("n_flow_layer", 4))
    n_layers_trans_flow = int(model.get("n_layers_trans_flow", 6 if is_jp_extra else 4))
    num_styles = int(data.get("num_styles", 1))
    style2id = data.get("style2id")
    spk2id = data.get("spk2id")

    raw = load_safetensors(model_path)
    tensors = resolve_weight_norm(raw)

    if style_vectors_path is None:
        # Style-Bert-VITS2 always needs a style vector.  A zero vector is a
        # valid fallback for single-style models.
        style_vectors = np.zeros((num_styles, 256), dtype=np.float32)
    else:
        style_vectors = np.asarray(np.load(style_vectors_path), dtype=np.float32)
        if style_vectors.ndim != 2 or style_vectors.shape[1] != 256:
            raise ValueError(f"unexpected style vector shape: {style_vectors.shape}")
        if style_vectors.shape[0] != num_styles:
            num_styles = int(style_vectors.shape[0])

    writer = GGUFWriter()
    writer.add_kv("general.architecture", "style-bert-vits2")
    writer.add_kv("general.name", str(config.get("model_name", "Style-Bert-VITS2")))
    writer.add_kv("general.version", version)
    writer.add_kv("sbv2.version", version)
    writer.add_kv("sbv2.is_jp_extra", is_jp_extra)
    writer.add_kv("sbv2.sample_rate", int(data.get("sampling_rate", 44100)))
    writer.add_kv("sbv2.hop_length", int(data.get("hop_length", 512)))
    writer.add_kv("sbv2.add_blank", bool(data.get("add_blank", True)))
    writer.add_kv("sbv2.n_speakers", n_speakers)
    writer.add_kv("sbv2.num_styles", num_styles)
    writer.add_kv("sbv2.gin_channels", gin_channels)
    writer.add_kv("sbv2.inter_channels", int(model.get("inter_channels", 192)))
    writer.add_kv("sbv2.hidden_channels", int(model.get("hidden_channels", 192)))
    writer.add_kv("sbv2.filter_channels", int(model.get("filter_channels", 768)))
    writer.add_kv("sbv2.n_heads", int(model.get("n_heads", 2)))
    writer.add_kv("sbv2.n_layers", int(model.get("n_layers", 6)))
    writer.add_kv("sbv2.kernel_size", int(model.get("kernel_size", 3)))
    writer.add_kv("sbv2.resblock", str(model.get("resblock", "1")))
    writer.add_kv("sbv2.resblock_kernel_sizes", [int(x) for x in model.get("resblock_kernel_sizes", [3, 7, 11])])
    dilations = model.get("resblock_dilation_sizes", [[1, 3, 5]] * len(model.get("resblock_kernel_sizes", [3, 7, 11])))
    flat_dilations: list[int] = []
    for d in dilations:
        flat_dilations.extend(int(x) for x in d)
    writer.add_kv("sbv2.resblock_dilation_sizes", flat_dilations)
    writer.add_kv("sbv2.upsample_rates", [int(x) for x in model.get("upsample_rates", [8, 8, 2, 2, 2])])
    writer.add_kv("sbv2.upsample_kernel_sizes", [int(x) for x in model.get("upsample_kernel_sizes", [16, 16, 8, 2, 2])])
    writer.add_kv("sbv2.upsample_initial_channel", int(model.get("upsample_initial_channel", 512)))
    writer.add_kv("sbv2.n_flow_layer", n_flow_layer)
    writer.add_kv("sbv2.n_layers_trans_flow", n_layers_trans_flow)
    writer.add_kv("sbv2.flow_kernel_size", 5)
    writer.add_kv("sbv2.sdp_n_flows", 4)
    writer.add_kv("sbv2.sdp_filter_channels", 192)
    writer.add_kv("sbv2.sdp_kernel_size", 3)
    writer.add_kv("sbv2.dp_filter_channels", 256)
    writer.add_kv("sbv2.dp_kernel_size", 3)
    writer.add_kv("sbv2.use_spk_conditioned_encoder", bool(model.get("use_spk_conditioned_encoder", True)))
    writer.add_kv("sbv2.cond_layer_idx", 2)
    writer.add_kv("sbv2.language", "JP")
    writer.add_kv("sbv2.language_id", LANGUAGE_ID_MAP["JP"])
    writer.add_kv("sbv2.tone_start", LANGUAGE_TONE_START_MAP["JP"])
    writer.add_kv("sbv2.num_tones", NUM_TONES)
    writer.add_kv("sbv2.num_languages", NUM_LANGUAGES)
    writer.add_kv("sbv2.bert_dim", 1024)
    writer.add_kv("sbv2.symbols", SYMBOLS)
    writer.add_kv("sbv2.style_names", _ids_to_names(style2id, num_styles))
    writer.add_kv("sbv2.speaker_names", _ids_to_names(spk2id, n_speakers))
    writer.add_kv("sbv2.style_vectors_layout", "row-major [hidden, n_styles]")
    writer.add_kv("sbv2.quantization", dtype)

    n_written = 0
    for key, value in tensors.items():
        if not _keep_vits_key(key, is_jp_extra):
            continue
        converted = convert_vits_tensor(key, value)
        writer.add_tensor(key, converted, dtype=dtype)
        n_written += 1

    writer.add_tensor("style_vectors", convert_vits_tensor("style_vectors", style_vectors), dtype="f32")
    writer.write(output_path)
    print(f"wrote {output_path} ({n_written + 1} tensors, {output_path.stat().st_size / 1e6:.1f} MB)")


# ---------------------------------------------------------------------------
# DeBERTa-v2 feature extractor
# ---------------------------------------------------------------------------


def _load_vocab(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    # The vocabulary index is the line number.  A trailing empty line is not
    # a token.
    if lines and lines[-1] == "":
        lines = lines[:-1]
    return lines


def _deberta_keep_key(key: str, used_layers: int) -> bool:
    if key.startswith(("deberta.", "bert.")):
        key = key.split(".", 1)[1]
    if key.startswith(("embeddings.", "encoder.rel_embeddings.", "encoder.LayerNorm.")):
        return True
    if key.startswith(("encoder.conv.",)):
        return True
    if key.startswith("encoder.layer."):
        try:
            layer = int(key.split(".")[2])
        except (IndexError, ValueError):
            return False
        return layer < used_layers
    # MLM head and pooler are not needed.
    return False


def _strip_deberta_prefix(key: str) -> str:
    for prefix in ("deberta.", "bert."):
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def convert_deberta_tensor(key: str, value: np.ndarray) -> np.ndarray:
    value = np.asarray(value)
    if key.endswith("word_embeddings.weight"):
        # [vocab, hidden] -> [hidden, vocab]
        return np.ascontiguousarray(value.T.astype(np.float32))
    if key.endswith("rel_embeddings.weight"):
        # [positions, hidden] -> [hidden, positions]
        return np.ascontiguousarray(value.T.astype(np.float32))
    if key.endswith(".weight"):
        if value.ndim == 2:
            # Linear: [out, in] -> [in, out]
            return np.ascontiguousarray(value.T.astype(np.float32))
        if value.ndim == 3:
            # Conv1d: [out, in, k] -> [k, in, out]
            return np.ascontiguousarray(np.transpose(value, (2, 1, 0)).astype(np.float32))
    return np.ascontiguousarray(value.astype(np.float32))


def write_bert_gguf(bert_dir: Path, output_path: Path, dtype: str) -> None:
    config_path = bert_dir / "config.json"
    vocab_path = bert_dir / "vocab.txt"
    weights_path = bert_dir / "model.safetensors"
    if not weights_path.exists():
        raise FileNotFoundError(f"{weights_path} not found (only safetensors is supported)")
    if not config_path.exists() or not vocab_path.exists():
        raise FileNotFoundError(f"config.json and vocab.txt are required in {bert_dir}")

    config = json.loads(config_path.read_text(encoding="utf-8"))
    tokenizer_config = {}
    tokenizer_config_path = bert_dir / "tokenizer_config.json"
    if tokenizer_config_path.exists():
        tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
    vocab = _load_vocab(vocab_path)
    hidden_size = int(config["hidden_size"])
    num_heads = int(config["num_attention_heads"])
    head_size = int(config.get("attention_head_size", hidden_size // num_heads))
    num_layers = int(config["num_hidden_layers"])
    # Style-Bert-VITS2 takes hidden_states[-3].
    used_layers = max(1, num_layers - 2)
    intermediate_size = int(config.get("intermediate_size", hidden_size * 4))
    max_position = int(config.get("max_position_embeddings", 512))
    max_relative = int(config.get("max_relative_positions", -1))
    if max_relative < 1:
        max_relative = max_position
    position_buckets = int(config.get("position_buckets", -1))
    pos_ebd_size = position_buckets * 2 if position_buckets > 0 else max_relative * 2

    raw = load_safetensors(weights_path)
    tensors = {_strip_deberta_prefix(k): v for k, v in raw.items()}

    writer = GGUFWriter()
    writer.add_kv("general.architecture", "deberta-v2")
    writer.add_kv("general.name", str(bert_dir.name))
    writer.add_kv("bert.hidden_size", hidden_size)
    writer.add_kv("bert.num_attention_heads", num_heads)
    writer.add_kv("bert.attention_head_size", head_size)
    writer.add_kv("bert.num_hidden_layers", num_layers)
    writer.add_kv("bert.num_layers_used", used_layers)
    writer.add_kv("bert.intermediate_size", intermediate_size)
    writer.add_kv("bert.max_position_embeddings", max_position)
    writer.add_kv("bert.max_relative_positions", max_relative)
    writer.add_kv("bert.position_buckets", position_buckets)
    writer.add_kv("bert.pos_ebd_size", pos_ebd_size)
    writer.add_kv("bert.relative_attention", bool(config.get("relative_attention", True)))
    writer.add_kv("bert.share_att_key", bool(config.get("share_att_key", False)))
    writer.add_kv("bert.pos_att_type", "|".join(config.get("pos_att_type", [])))
    writer.add_kv("bert.conv_kernel_size", int(config.get("conv_kernel_size", 0)))
    writer.add_kv("bert.conv_act", str(config.get("conv_act", "gelu")))
    writer.add_kv("bert.norm_rel_ebd", str(config.get("norm_rel_ebd", "none")))
    writer.add_kv("bert.layer_norm_eps", float(config.get("layer_norm_eps", 1e-7)))
    writer.add_kv("bert.hidden_act", str(config.get("hidden_act", "gelu")))
    writer.add_kv("bert.vocab_size", len(vocab))
    writer.add_kv("bert.pad_token_id", int(config.get("pad_token_id", 0)))
    # BertJapaneseTokenizer defaults.
    special = {
        "[PAD]": 0,
        "[CLS]": 1,
        "[SEP]": 2,
        "[UNK]": 3,
    }
    for token, default_id in special.items():
        try:
            special[token] = vocab.index(token)
        except ValueError:
            special[token] = default_id
    writer.add_kv("bert.cls_token_id", special["[CLS]"])
    writer.add_kv("bert.sep_token_id", special["[SEP]"])
    writer.add_kv("bert.unk_token_id", special["[UNK]"])
    writer.add_kv("bert.do_lower_case",
                  bool(tokenizer_config.get("do_lower_case", config.get("do_lower_case", False))))
    writer.add_kv("bert.tokenizer", "bert_japanese_char")
    writer.add_kv("bert.vocab", vocab)

    n_written = 0
    for key, value in tensors.items():
        if not _deberta_keep_key(key, used_layers):
            continue
        writer.add_tensor(key, convert_deberta_tensor(key, value), dtype=dtype)
        n_written += 1
    writer.write(output_path)
    print(f"wrote {output_path} ({n_written} tensors, {output_path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, help="Style-Bert-VITS2 .safetensors checkpoint")
    parser.add_argument("--config", type=Path, help="Style-Bert-VITS2 config.json")
    parser.add_argument("--style-vectors", type=Path, default=None, help="style_vectors.npy")
    parser.add_argument("--output", type=Path, help="output VITS GGUF")
    parser.add_argument("--dtype", choices=["f32", "f16"], default="f32")
    parser.add_argument("--bert-model", type=Path, default=None, help="local DeBERTa-v2 model directory")
    parser.add_argument("--bert-output", type=Path, default=None, help="output BERT GGUF")
    parser.add_argument("--bert-dtype", choices=["f32", "f16"], default=None)
    args = parser.parse_args()

    if args.model or args.config or args.output:
        if not (args.model and args.config and args.output):
            parser.error("--model, --config and --output must be given together")
        write_vits_gguf(args.model, args.config, args.style_vectors, args.output, args.dtype)

    if args.bert_model:
        if not args.bert_output:
            parser.error("--bert-output is required with --bert-model")
        write_bert_gguf(args.bert_model, args.bert_output, args.bert_dtype or args.dtype)

    if not (args.model or args.bert_model):
        parser.error("nothing to do: pass --model/--config/--output and/or --bert-model/--bert-output")


if __name__ == "__main__":
    main()
