#!/usr/bin/env python3
"""One approved H3 speed render: server, SSE curl, metrics, optional mp4/png frames."""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path("/Users/jsrodka/Github/mlx-serve-speed")
PREFLIGHT = ROOT / "reports/h3-speed/preflight.sh"
BIN = ROOT / "zig-out/bin/mlx-serve"
FL2VA = Path(
    "/Users/jsrodka/Models/omlx/ddalcu/MiniMax-H3-FL2VA-MLX-Serve-8bit"
)
REF2VA = Path(
    "/Users/jsrodka/Models/omlx/ddalcu/MiniMax-H3-REF2VA-MLX-Serve-8bit"
)
TURBO_LORA = Path(
    "/Users/jsrodka/Models/minimax_h3_turbo_v4_step600_ema.safetensors"
)
FOX_LONG = (
    "A red fox walks through fresh snow in a pine forest. Medium tracking shot, "
    "natural winter light, realistic fur, soft footsteps and wind."
)
FOX_SHORT = "A red fox walks through fresh snow in a pine forest."
PORT = 8097
SWAP_ABORT_GIB = 1.5
SWAP_POLL_S = 3.0
PREFLIGHT_MIN_GIB = 30

STEP_RE = re.compile(
    r"\[minimax-h3\] step (\d+)/(\d+) sigma [\d.]+ \((\d+) ms\)"
)
DECODE_CHUNK_RE = re.compile(
    r"\[minimax-h3\] decode chunk (\d+)/(\d+) \((\d+) ms\)"
)
DIT_RESIDENT_RE = re.compile(
    r"\[minimax-h3\] dit resident: ([\d.]+) GB mlx-active"
)
STREAM_BYTES_RE = re.compile(
    r"\[minimax-h3\] dit stream(?:: bytes read)?(?:\s*:)? ([\d.]+) GiB read"
)
STREAM_WAIT_RE = re.compile(r"stream read wait (\d+) ms")
SWAP_RE = re.compile(
    r"total\s*=\s*[\d.]+\s*M\s+used\s*=\s*([\d.]+)M\s+free\s*="
)


def swap_used_gib() -> float:
    try:
        out = subprocess.check_output(["sysctl", "-n", "vm.swapusage"], text=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return 0.0
    m = SWAP_RE.search(out)
    if not m:
        return 0.0
    return float(m.group(1)) / 1024.0


def run_preflight(min_gib: int = PREFLIGHT_MIN_GIB, allow_splash: bool = False) -> str:
    if not PREFLIGHT.is_file():
        return "ok (no preflight.sh)"
    env = os.environ.copy()
    if allow_splash:
        env["H3_PREFLIGHT_ALLOW_SPLASH"] = "1"
    cmd = ["bash", str(PREFLIGHT), str(min_gib)]
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    out = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        raise SystemExit(f"preflight failed:\n{out}")
    return out.strip()


def memory_free_gib() -> float:
    page = 16384
    out = subprocess.check_output(["vm_stat"], text=True)
    pages: dict[str, int] = {}
    for line in out.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip().lower().replace(" ", "_")
        v = v.strip().rstrip(".")
        if v.isdigit():
            pages[k] = int(v)
    free = pages.get("pages_free", 0) + pages.get("pages_inactive", 0)
    return free * page / (1024**3)


def lsof_listening(port: int) -> bool:
    try:
        subprocess.check_call(
            ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return True
    except subprocess.CalledProcessError:
        return False


def rss_mb(pid: int) -> float:
    try:
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)], text=True
        ).strip()
        return int(out) / 1024.0
    except (subprocess.CalledProcessError, ValueError):
        return 0.0


class SwapGuard:
    def __init__(self, baseline_gib: float, on_abort) -> None:
        self.baseline = baseline_gib
        self.on_abort = on_abort
        self._stop = threading.Event()
        self.peak_delta = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.wait(SWAP_POLL_S):
            used = swap_used_gib()
            delta = used - self.baseline
            if delta > self.peak_delta:
                self.peak_delta = delta
            if delta > SWAP_ABORT_GIB:
                self.on_abort(delta)
                return


def wait_health(timeout_s: float = 600.0) -> bool:
    url = f"http://127.0.0.1:{PORT}/health"
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(1.0)
    return False


def stop_server(proc: subprocess.Popen | None, log_path: Path) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=120)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=30)
    time.sleep(2)


def parse_sse(path: Path) -> dict:
    events: list[dict] = []
    if not path.exists() or path.stat().st_size == 0:
        return {"events": [], "complete": None, "progress": [], "decode_progress": []}
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            events.append(json.loads(payload))
        except json.JSONDecodeError:
            pass
    complete = next((e for e in events if e.get("type") == "complete"), None)
    err_evt = next((e for e in events if e.get("type") == "error"), None)
    progress = [e for e in events if e.get("type") == "progress"]
    decode_prog = [
        e
        for e in progress
        if e.get("stage") == "Decoding video"
        and isinstance(e.get("step"), int)
        and isinstance(e.get("total"), int)
        and e["total"] > 1
    ]
    return {
        "events": events,
        "complete": complete,
        "error": err_evt,
        "progress": progress,
        "decode_progress": decode_prog,
    }


def save_rgb_mp4(complete: dict, out_mp4: Path) -> None:
    frames = int(complete["frames"])
    h = int(complete["height"])
    w = int(complete["width"])
    raw = base64.b64decode(complete["data"])
    expected = frames * h * w * 3
    if len(raw) != expected:
        raise SystemExit(f"rgb len {len(raw)} != {expected}")
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        "24",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(out_mp4),
    ]
    subprocess.run(cmd, input=raw, check=True, capture_output=True)


def extract_frame_png(mp4: Path, frame_idx: int, out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(mp4),
            "-vf",
            f"select=eq(n\\,{frame_idx})",
            "-vframes",
            "1",
            str(out_png),
        ],
        check=True,
        capture_output=True,
    )


def psnr_ssim(a: Path, b: Path) -> tuple[float | None, float | None]:
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return None, None
    ia = np.asarray(Image.open(a).convert("RGB"), dtype=np.float64)
    ib = np.asarray(Image.open(b).convert("RGB"), dtype=np.float64)
    if ia.shape != ib.shape:
        return None, None
    mse = np.mean((ia - ib) ** 2)
    psnr = 10 * np.log10(255**2 / mse) if mse > 0 else float("inf")
    y_a = 0.299 * ia[:, :, 0] + 0.587 * ia[:, :, 1] + 0.114 * ia[:, :, 2]
    y_b = 0.299 * ib[:, :, 0] + 0.587 * ib[:, :, 1] + 0.114 * ib[:, :, 2]
    mu_a, mu_b = y_a.mean(), y_b.mean()
    sig_a, sig_b = y_a.var(), y_b.var()
    sig_ab = ((y_a - mu_a) * (y_b - mu_b)).mean()
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssim = ((2 * mu_a * mu_b + c1) * (2 * sig_ab + c2)) / (
        (mu_a**2 + mu_b**2 + c1) * (sig_a + sig_b + c2)
    )
    return float(psnr), float(ssim)


def parse_log_metrics(log_path: Path) -> dict:
    text = log_path.read_text(errors="replace") if log_path.exists() else ""
    steps = [int(m.group(3)) for m in STEP_RE.finditer(text)]
    step_counts: list[tuple[int, int]] = [
        (int(m.group(1)), int(m.group(2))) for m in STEP_RE.finditer(text)
    ]
    last_step = step_counts[-1] if step_counts else (0, 0)
    decode_chunks = [
        (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        for m in DECODE_CHUNK_RE.finditer(text)
    ]
    dit_res = None
    m = DIT_RESIDENT_RE.search(text)
    if m:
        dit_res = float(m.group(1))
    stream_gib = None
    m = STREAM_BYTES_RE.search(text)
    if m:
        stream_gib = float(m.group(1))
    waits = [int(m.group(1)) for m in STREAM_WAIT_RE.finditer(text)]
    return {
        "step_ms": steps,
        "mean_step_ms": sum(steps) / len(steps) if steps else None,
        "steps_logged": last_step[0],
        "steps_expected_in_log": last_step[1],
        "decode_chunks": decode_chunks,
        "dit_resident_gib": dit_res,
        "stream_bytes_gib": stream_gib,
        "stream_read_wait_ms": waits,
    }


def curl_sse(body: dict, out_sse: Path, timeout: int) -> dict:
    """POST via curl -N; return {exit, stderr_tail, bytes_written}."""
    out_sse.parent.mkdir(parents=True, exist_ok=True)
    body_path = out_sse.with_suffix(".body.json")
    body_path.write_text(json.dumps(body))
    # Server default --timeout 300 stalls long denoise+decode; render uses --timeout 0 on server.
    cmd = [
        "curl",
        "-sS",
        "-N",
        "--max-time",
        str(timeout),
        "-H",
        "Content-Type: application/json",
        "-d",
        f"@{body_path}",
        f"http://127.0.0.1:{PORT}/v1/video/generations",
        "-o",
        str(out_sse),
        "-w",
        "%{http_code}",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout + 60)
    except subprocess.TimeoutExpired:
        return {"exit": "curl_timeout", "stderr_tail": "subprocess TimeoutExpired", "http_code": None, "bytes": out_sse.stat().st_size if out_sse.exists() else 0}
    http_code = proc.stdout.strip()[-3:] if proc.stdout.strip() else None
    nbytes = out_sse.stat().st_size if out_sse.exists() else 0
    err_tail = (proc.stderr or "")[-2000:]
    return {
        "exit": proc.returncode,
        "stderr_tail": err_tail,
        "http_code": http_code,
        "bytes": nbytes,
    }


def infer_failure(
    *,
    expected_steps: int,
    log_metrics: dict,
    sse_info: dict,
    curl_info: dict,
    server_exit: int | None,
    aborted: str | None,
) -> str | None:
    if aborted:
        return aborted
    if server_exit not in (None, 0) and not sse_info.get("complete_frames"):
        return f"server_exit_{server_exit}"
    logged = int(log_metrics.get("steps_logged") or 0)
    if logged < expected_steps and not sse_info.get("complete_frames"):
        if curl_info.get("exit") == "curl_timeout":
            return "curl_max_time"
        if curl_info.get("bytes", 0) == 0:
            return "no_sse_bytes (likely runner SIGTERM or server stall timeout before first event)"
        if logged > 0:
            return f"denoise_incomplete step {logged}/{expected_steps}"
        return curl_info.get("stderr_tail") or "unknown"
    if not sse_info.get("complete_frames") and logged >= expected_steps:
        return "missing_sse_complete (decode or client disconnect)"
    if sse_info.get("sse_error"):
        return f"sse_error: {sse_info['sse_error']}"
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", choices=["fl2va", "ref2va"], default="fl2va")
    ap.add_argument("--body-json", type=Path, required=True)
    ap.add_argument("--sse-out", type=Path, required=True)
    ap.add_argument("--log-out", type=Path, required=True)
    ap.add_argument("--mp4-out", type=Path, default=None)
    ap.add_argument("--stills-dir", type=Path, default=None)
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--server-timeout", type=int, default=0, help="mlx-serve --timeout (0=off)")
    ap.add_argument("--load-only", action="store_true")
    ap.add_argument("--extra-env", action="append", default=[])
    ap.add_argument("--metrics-json", type=Path, required=True)
    ap.add_argument("--preflight", action="store_true", help="run preflight.sh before start")
    ap.add_argument("--preflight-min-gib", type=int, default=PREFLIGHT_MIN_GIB)
    ap.add_argument("--allow-splash", action="store_true", help="skip Splash port block (req 14)")
    ap.add_argument("--resident", action="store_true", help="keep DiT resident (default off for A/B kill switch)")
    args = ap.parse_args()

    if not BIN.is_file():
        raise SystemExit(f"missing binary {BIN}")

    preflight_note = ""
    if args.preflight:
        preflight_note = run_preflight(args.preflight_min_gib, allow_splash=args.allow_splash)

    model = FL2VA if args.pack == "fl2va" else REF2VA
    body = json.loads(args.body_json.read_text())
    expected_steps = int(body.get("steps", 6))
    env = os.environ.copy()
    if args.resident:
        env.pop("MLX_SERVE_H3_RESIDENT", None)
    else:
        env["MLX_SERVE_H3_RESIDENT"] = "0"
    for kv in args.extra_env:
        k, _, v = kv.partition("=")
        env[k] = v

    swap_baseline = swap_used_gib()
    aborted_reason: list[str] = []
    server_proc: subprocess.Popen | None = None

    def on_swap_abort(delta: float) -> None:
        aborted_reason.append(f"aborted (swap pressure) delta={delta:.2f} GiB")
        if server_proc and server_proc.poll() is None:
            server_proc.send_signal(signal.SIGTERM)

    swap_guard = SwapGuard(swap_baseline, on_swap_abort)

    args.log_out.parent.mkdir(parents=True, exist_ok=True)
    log_f = args.log_out.open("w")
    proc = subprocess.Popen(
        [
            str(BIN),
            "--model",
            str(model),
            "--serve",
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--no-w8a8",
            "--log-level",
            "info",
            "--timeout",
            str(args.server_timeout),
        ],
        stdout=log_f,
        stderr=subprocess.STDOUT,
        env=env,
    )
    server_proc = proc
    peak_rss = 0.0
    curl_info: dict = {}
    t0 = time.time()
    swap_guard.start()
    try:
        if args.load_only:
            deadline = time.time() + 900
            while time.time() < deadline:
                if proc.poll() is not None:
                    break
                if aborted_reason:
                    break
                peak_rss = max(peak_rss, rss_mb(proc.pid))
                if DIT_RESIDENT_RE.search(args.log_out.read_text(errors="replace")):
                    time.sleep(2)
                    peak_rss = max(peak_rss, rss_mb(proc.pid))
                    break
                time.sleep(2)
            wall = time.time() - t0
        else:
            if not wait_health(900):
                raise SystemExit("server health timeout")
            peak_rss = max(peak_rss, rss_mb(proc.pid))
            if aborted_reason:
                wall = time.time() - t0
            else:
                curl_result: dict = {}
                curl_exc: list[BaseException] = []

                def do_curl() -> None:
                    try:
                        curl_result.update(
                            curl_sse(body, args.sse_out, args.timeout)
                        )
                    except BaseException as e:
                        curl_exc.append(e)

                ct = threading.Thread(target=do_curl, daemon=True)
                ct.start()
                while ct.is_alive():
                    if aborted_reason:
                        break
                    peak_rss = max(peak_rss, rss_mb(proc.pid))
                    ct.join(timeout=2.0)
                ct.join(timeout=5)
                if curl_exc:
                    raise curl_exc[0]
                curl_info = curl_result
                wall = time.time() - t0
                peak_rss = max(peak_rss, rss_mb(proc.pid))
    finally:
        swap_guard.stop()
        stop_server(proc, args.log_out)
        log_f.close()

    server_exit = proc.returncode
    log_metrics = parse_log_metrics(args.log_out)
    sse_info: dict = {}
    if args.sse_out.exists() and args.sse_out.stat().st_size > 0:
        parsed = parse_sse(args.sse_out)
        sse_info = {
            "n_progress": len(parsed["progress"]),
            "n_decode_progress": len(parsed["decode_progress"]),
            "complete_frames": (
                parsed["complete"].get("frames") if parsed["complete"] else None
            ),
            "sse_error": (
                parsed["error"].get("message") if parsed.get("error") else None
            ),
        }
        if parsed["complete"] and args.mp4_out:
            save_rgb_mp4(parsed["complete"], args.mp4_out)
            n = int(parsed["complete"]["frames"])
            if args.stills_dir:
                for label, idx in (
                    ("first", 0),
                    ("middle", n // 2),
                    ("last", max(0, n - 1)),
                ):
                    extract_frame_png(
                        args.mp4_out, idx, args.stills_dir / f"{label}.png"
                    )

    failure = infer_failure(
        expected_steps=expected_steps,
        log_metrics=log_metrics,
        sse_info=sse_info,
        curl_info=curl_info,
        server_exit=server_exit,
        aborted=aborted_reason[0] if aborted_reason else None,
    )
    status = "ok" if failure is None else "failed"

    metrics = {
        "status": status,
        "failure_reason": failure,
        "wall_s": round(wall, 1),
        "peak_rss_mb": round(peak_rss, 1),
        "peak_rss_gib": round(peak_rss / 1024, 2),
        "swap_baseline_gib": round(swap_baseline, 3),
        "swap_peak_delta_gib": round(swap_guard.peak_delta, 3),
        "preflight": preflight_note or None,
        "curl": curl_info or None,
        "server_exit": server_exit,
        **log_metrics,
        **sse_info,
    }
    args.metrics_json.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_json.write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    if failure:
        raise SystemExit(f"render {status}: {failure}")


if __name__ == "__main__":
    main()