"""
Throughput benchmark for the gaze tracking pipeline.

Worker mode (one process = one video stream):
    python benchmark.py --worker --video test.h264 --out w0.json [--attrs] [--viz]

Orchestrator mode (spawns N workers, samples VRAM, aggregates):
    python benchmark.py --video test.h264 --workers 1 2 3 4 --out bench_results.json

The aggregate answer for capacity planning: each bag camera produces 25 fps in
real time, so max concurrent bags ~= total_fps_across_workers / 25.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

CAMERA_FPS = 15.0  # камеры сумок пишут 15 fps (group.video.fps в конверте события)


def run_worker(video: str, out: str, attrs: bool, viz: bool, batch_size: int, rotate: int, fps: float = 15.0):
    import logging
    logging.disable(logging.INFO)
    from pipeline import GazeTrackingPipeline

    t0 = time.time()
    face_model = Path(__file__).resolve().parent / 'yolov11n-face.pt'
    pipeline = GazeTrackingPipeline(
        face_model_path=str(face_model) if face_model.is_file() else None,
        device='cuda',
        batch_size=batch_size,
        enable_attributes=attrs,
        rotate=rotate,
        default_fps=fps,
    )
    init_time = time.time() - t0

    out_video = str(Path(out).with_suffix('.mp4'))
    t1 = time.time()
    metrics = pipeline.process_video(video, out_video,
                                     save_visualization=viz, show_progress=False)
    proc_time = time.time() - t1

    result = {
        'pid': os.getpid(),
        'video': video,
        'init_time_s': round(init_time, 2),
        'proc_time_s': round(proc_time, 2),
        'frames': metrics.total_frames,
        'fps': round(metrics.total_frames / proc_time, 2) if proc_time > 0 else 0,
        'realtime_factor': round(metrics.total_frames / proc_time / fps, 2) if proc_time > 0 else 0,
        'tracks': metrics.total_tracks,
        'attrs': attrs,
        'viz': viz,
    }
    Path(out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


def gpu_mem_by_pid():
    """pid -> MiB from nvidia-smi compute apps"""
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid,used_memory',
             '--format=csv,noheader,nounits'], text=True)
        result = {}
        for line in out.strip().splitlines():
            if not line.strip():
                continue
            pid_s, mem_s = [x.strip() for x in line.split(',')]
            result[int(pid_s)] = int(mem_s)
        return result
    except Exception:
        return {}


def gpu_total_used():
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.used,utilization.gpu',
             '--format=csv,noheader,nounits'], text=True)
        mem, util = [int(x.strip()) for x in out.strip().split(',')]
        return mem, util
    except Exception:
        return 0, 0


def run_orchestrator(video: str, workers_list, out: str, attrs: bool, viz: bool, batch_size: int, rotate: int):
    all_results = {}
    for n in workers_list:
        print(f"\n=== Benchmark: {n} parallel worker(s) ===")
        base_mem, _ = gpu_total_used()
        procs = []
        outs = []
        for i in range(n):
            wout = f"/tmp/bench_worker_{n}_{i}.json"
            outs.append(wout)
            cmd = [sys.executable, __file__, '--worker', '--video', video,
                   '--out', wout, '--batch-size', str(batch_size),
                   '--rotate', str(rotate)]
            if attrs:
                cmd.append('--attrs')
            if viz:
                cmd.append('--viz')
            procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                                          stderr=subprocess.DEVNULL))

        # Sample GPU while workers run
        peak_mem, peak_util, samples = 0, 0, []
        per_pid_peak = {}
        stop = threading.Event()

        def sampler():
            nonlocal peak_mem, peak_util
            while not stop.is_set():
                mem, util = gpu_total_used()
                peak_mem = max(peak_mem, mem)
                peak_util = max(peak_util, util)
                samples.append(util)
                for pid, m in gpu_mem_by_pid().items():
                    if pid in {p.pid for p in procs}:
                        per_pid_peak[pid] = max(per_pid_peak.get(pid, 0), m)
                time.sleep(1)

        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        rc = [p.wait() for p in procs]
        stop.set()
        th.join(timeout=2)

        worker_results = []
        for wout in outs:
            try:
                worker_results.append(json.loads(Path(wout).read_text()))
            except Exception as e:
                worker_results.append({'error': str(e)})

        ok = [w for w in worker_results if 'fps' in w]
        total_fps = sum(w['fps'] for w in ok)
        summary = {
            'workers': n,
            'return_codes': rc,
            'per_worker': worker_results,
            'total_fps': round(total_fps, 2),
            'avg_fps_per_worker': round(total_fps / len(ok), 2) if ok else 0,
            'max_concurrent_bags_15fps': round(total_fps / CAMERA_FPS, 2),
            'gpu_mem_baseline_mib': base_mem,
            'gpu_mem_peak_mib': peak_mem,
            'gpu_mem_delta_mib': peak_mem - base_mem,
            'vram_per_worker_peak_mib': per_pid_peak,
            'gpu_util_peak_pct': peak_util,
            'gpu_util_avg_pct': round(sum(samples) / len(samples), 1) if samples else 0,
        }
        all_results[str(n)] = summary
        print(json.dumps({k: v for k, v in summary.items() if k != 'per_worker'}, indent=2))

    Path(out).write_text(json.dumps(all_results, indent=2))
    print(f"\nSaved: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--worker', action='store_true')
    ap.add_argument('--workers', type=int, nargs='+', default=[1])
    ap.add_argument('--out', default='bench_results.json')
    ap.add_argument('--attrs', action='store_true', help='Enable DeepFace attributes')
    ap.add_argument('--viz', action='store_true', help='Write annotated video')
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--rotate', type=int, default=0, choices=[0, 90, 180, 270])
    ap.add_argument('--fps', type=float, default=15.0, help='camera fps for raw h264 (bags: 15)')
    args = ap.parse_args()

    if args.worker:
        run_worker(args.video, args.out, args.attrs, args.viz, args.batch_size, args.rotate, args.fps)
    else:
        run_orchestrator(args.video, args.workers, args.out, args.attrs, args.viz,
                         args.batch_size, args.rotate)


if __name__ == '__main__':
    main()
