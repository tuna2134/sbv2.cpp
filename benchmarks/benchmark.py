#!/usr/bin/env python3
"""End-to-end performance benchmark for the sbv2-cli TTS pipeline.

The benchmark is intentionally dependency-free (Python standard library only)
so it can be run in the same minimal environment as the C++ build.  It runs
the CLI in a subprocess, measures wall-clock time, parses the built-in
profile timings, and samples the child process RSS from /proc.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path


TEXTS = {
    "short": "こんにちは、世界。",
    "medium": "今日はいい天気ですね。明日は公園へ散歩に行きましょう。",
    "long": (
        "吾輩は猫である。名前はまだ無い。どこで生れたかとんと見当がつかぬ。"
        "何でも薄暗いじめじめした所でニャーニャー泣いていた事だけは記憶している。"
    ),
}

RE_LOAD = re.compile(r"model loaded in ([0-9.]+) s")
RE_SYNTH = re.compile(
    r"synthesized ([0-9.]+) s of audio in ([0-9.]+) s \(([0-9]+) samples\)"
)
RE_PROFILE = re.compile(
    r"\[profile\] g2p=([0-9.]+) s\s+bert=([0-9.]+) s\s+vits=([0-9.]+) s"
)
RE_VITS_PROFILE = re.compile(
    r"\[profile:vits\] enc_p=([0-9.]+) s\s+sdp\+dp=([0-9.]+) s"
    r"\s+flow=([0-9.]+) s\s+decoder=([0-9.]+) s"
)


class MemorySampler(threading.Thread):
    """Poll /proc/<pid>/status while the CLI runs and keep the peak RSS/HWM."""

    def __init__(self, pid: int) -> None:
        super().__init__(daemon=True)
        self.pid = pid
        self.peak_hwm_kb = 0
        self.peak_rss_kb = 0
        self._stop = threading.Event()

    def run(self) -> None:
        path = f"/proc/{self.pid}/status"
        while not self._stop.is_set():
            try:
                with open(path, encoding="utf-8") as f:
                    for line in f:
                        if line.startswith("VmHWM:"):
                            self.peak_hwm_kb = max(
                                self.peak_hwm_kb, int(line.split()[1])
                            )
                        elif line.startswith("VmRSS:"):
                            self.peak_rss_kb = max(
                                self.peak_rss_kb, int(line.split()[1])
                            )
            except (FileNotFoundError, ProcessLookupError):
                break
            self._stop.wait(0.02)

    def stop(self) -> None:
        self._stop.set()


def run_once(args: argparse.Namespace, text: str, threads: int) -> dict:
    out_wav = Path(args.tmp_dir) / f"bench_{os.getpid()}_{time.time_ns()}.wav"
    cmd = [
        args.cli,
        "--vits",
        args.vits,
        "--bert",
        args.bert,
        "--dict",
        args.dict,
        "--text",
        text,
        "--out",
        str(out_wav),
        "--style",
        args.style,
        "--noise",
        str(args.noise),
        "--noise-w",
        str(args.noise_w),
        "--seed",
        str(args.seed),
        "--threads",
        str(threads),
    ]
    env = os.environ.copy()
    env["SBV2_PROFILE"] = "1"

    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    sampler = MemorySampler(proc.pid)
    sampler.start()
    stdout, stderr = proc.communicate()
    wall = time.perf_counter() - t0
    sampler.stop()
    sampler.join(timeout=1.0)

    combined = (stdout or "") + "\n" + (stderr or "")
    if proc.returncode != 0:
        raise RuntimeError(
            f"sbv2-cli failed with exit code {proc.returncode}\n{combined}"
        )

    m_load = RE_LOAD.search(combined)
    m_synth = RE_SYNTH.search(combined)
    m_profile = RE_PROFILE.search(combined)
    m_vits = RE_VITS_PROFILE.search(combined)
    if not m_synth:
        raise RuntimeError(f"could not parse synthesis time from output:\n{combined}")

    audio_sec = float(m_synth.group(1))
    synth_sec = float(m_synth.group(2))
    samples = int(m_synth.group(3))
    result = {
        "wall_sec": wall,
        "load_sec": float(m_load.group(1)) if m_load else None,
        "synth_sec": synth_sec,
        "audio_sec": audio_sec,
        "samples": samples,
        "rtf": synth_sec / audio_sec if audio_sec > 0 else None,
        "realtime_x": audio_sec / synth_sec if synth_sec > 0 else None,
        "peak_hwm_mb": sampler.peak_hwm_kb / 1024.0,
        "peak_rss_mb": sampler.peak_rss_kb / 1024.0,
        "profile": None,
        "vits_profile": None,
    }
    if m_profile:
        result["profile"] = {
            "g2p_sec": float(m_profile.group(1)),
            "bert_sec": float(m_profile.group(2)),
            "vits_sec": float(m_profile.group(3)),
        }
    if m_vits:
        result["vits_profile"] = {
            "enc_p_sec": float(m_vits.group(1)),
            "sdp_dp_sec": float(m_vits.group(2)),
            "flow_sec": float(m_vits.group(3)),
            "decoder_sec": float(m_vits.group(4)),
        }
    return result


def summarize(runs: list[dict]) -> dict:
    keys = [
        "wall_sec",
        "load_sec",
        "synth_sec",
        "audio_sec",
        "rtf",
        "realtime_x",
        "peak_hwm_mb",
    ]
    summary = {}
    for key in keys:
        values = [r[key] for r in runs if r[key] is not None]
        if values:
            summary[key] = {
                "median": statistics.median(values),
                "mean": statistics.mean(values),
                "min": min(values),
                "max": max(values),
            }
    return summary


def fmt(value: float | None, digits: int = 3) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", default="build/sbv2-cli")
    parser.add_argument("--vits", required=True)
    parser.add_argument("--bert", required=True)
    parser.add_argument("--dict", required=True)
    parser.add_argument("--style", default="Neutral")
    parser.add_argument("--noise", type=float, default=0.0)
    parser.add_argument("--noise-w", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--threads", default="1,2,4,8")
    parser.add_argument("--texts", default="short,medium,long")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--model-label", default="f32")
    parser.add_argument("--json", default="benchmarks/results.json")
    args = parser.parse_args()

    thread_list = [int(x) for x in args.threads.split(",") if x.strip()]
    text_names = [x.strip() for x in args.texts.split(",") if x.strip()]
    for name in text_names:
        if name not in TEXTS:
            parser.error(f"unknown text name {name!r}; choose from {sorted(TEXTS)}")
    if args.runs < 1:
        parser.error("--runs must be >= 1")
    if not Path(args.cli).exists():
        parser.error(f"CLI not found: {args.cli}")
    if not Path(args.vits).exists():
        parser.error(f"VITS GGUF not found: {args.vits}")
    if not Path(args.bert).exists():
        parser.error(f"BERT GGUF not found: {args.bert}")
    if not Path(args.dict).exists():
        parser.error(f"OpenJTalk dictionary not found: {args.dict}")

    results = []
    with tempfile.TemporaryDirectory(prefix="sbv2-bench-") as tmp_dir:
        args.tmp_dir = tmp_dir
        for name in text_names:
            text = TEXTS[name]
            for threads in thread_list:
                print(
                    f"[{args.model_label}] text={name} ({len(text)} chars) "
                    f"threads={threads} warmup={args.warmup} runs={args.runs}",
                    flush=True,
                )
                for _ in range(args.warmup):
                    run_once(args, text, threads)
                runs = [run_once(args, text, threads) for _ in range(args.runs)]
                summary = summarize(runs)
                row = {
                    "model_label": args.model_label,
                    "text_name": name,
                    "chars": len(text),
                    "threads": threads,
                    "runs": runs,
                    "summary": summary,
                }
                results.append(row)
                print(
                    "  "
                    f"audio={fmt(summary['audio_sec']['median'], 2)}s  "
                    f"synth={fmt(summary['synth_sec']['median'], 2)}s  "
                    f"load={fmt(summary.get('load_sec', {}).get('median'), 2)}s  "
                    f"RTF={fmt(summary['rtf']['median'], 2)}  "
                    f"xRT={fmt(summary['realtime_x']['median'], 2)}  "
                    f"peakRSS={fmt(summary['peak_hwm_mb']['median'], 0)}MB",
                    flush=True,
                )
                profile = runs[0].get("profile")
                vits_profile = runs[0].get("vits_profile")
                if profile:
                    print(
                        "  "
                        f"g2p={fmt(profile['g2p_sec'])}s  "
                        f"bert={fmt(profile['bert_sec'])}s  "
                        f"vits={fmt(profile['vits_sec'])}s",
                        flush=True,
                    )
                if vits_profile:
                    print(
                        "  "
                        f"enc_p={fmt(vits_profile['enc_p_sec'])}s  "
                        f"sdp+dp={fmt(vits_profile['sdp_dp_sec'])}s  "
                        f"flow={fmt(vits_profile['flow_sec'])}s  "
                        f"decoder={fmt(vits_profile['decoder_sec'])}s",
                        flush=True,
                    )

    payload = {
        "meta": {
            "cli": args.cli,
            "vits": args.vits,
            "bert": args.bert,
            "dict": args.dict,
            "model_label": args.model_label,
            "style": args.style,
            "noise": args.noise,
            "noise_w": args.noise_w,
            "seed": args.seed,
            "threads": thread_list,
            "texts": text_names,
            "runs": args.runs,
            "warmup": args.warmup,
        },
        "results": results,
    }
    json_path = Path(args.json)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {json_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
