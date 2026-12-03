"""Compare two local FlashAttention wheels in alternating, synchronized GPU trials."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile


def worker(package, yolov13):
    sys.path.insert(0, str(package))
    import torch
    from importlib.metadata import version
    from flash_attn import flash_attn_func, flash_attn_qkvpacked_func, flash_attn_varlen_func, flash_attn_with_kvcache

    torch.set_num_threads(2)
    torch.manual_seed(120)
    device = torch.cuda.current_device()
    options = dict(dtype=torch.float16, device=device)
    p4 = [torch.randn(4, 400, 2, 32, **options) for _ in range(3)]
    p5 = [torch.randn(1, 400, 4, 32, **options) for _ in range(3)]
    packed = torch.randn(1, 128, 3, 2, 32, **options)
    lengths = [47, 64, 83, 128]
    cu = torch.tensor([0, 47, 111, 194, 322], device=device, dtype=torch.int32)
    ragged = [torch.randn(sum(lengths), 4, 32, **options) for _ in range(3)]
    long = [torch.randn(4, 1024, 8, 32, **options) for _ in range(3)]
    aligned = [torch.randn(1, 256, 4, 32, **options) for _ in range(3)]
    batch8 = [torch.randn(8, 400, 4, 32, **options) for _ in range(3)]
    training = [x.detach().requires_grad_() for x in p4]
    dout = torch.randn_like(training[0])
    cases = {
        "dense_p4": (lambda: flash_attn_func(*p4), 1024),
        "dense_p5": (lambda: flash_attn_func(*p5), 1024),
        "dense_p5_b8": (lambda: flash_attn_func(*batch8), 512),
        "dense_aligned": (lambda: flash_attn_func(*aligned), 1024),
        "packed": (lambda: flash_attn_qkvpacked_func(packed), 1024),
        "varlen": (lambda: flash_attn_varlen_func(*ragged, cu, cu, 128, 128), 512),
        "dense_1024": (lambda: flash_attn_func(*long), 128),
        "forward_backward_p4": (lambda: torch.autograd.grad(flash_attn_func(*training), training, dout), 64),
    }
    decode_q = torch.randn(2, 1, 8, 32, **options)
    cache_k, cache_v = (torch.randn(2, 1024, 2, 32, **options) for _ in range(2))
    lengths = torch.tensor([513, 771], device=device, dtype=torch.int32)
    cases["kvcache_uniform_129"] = (lambda: flash_attn_with_kvcache(decode_q, cache_k, cache_v, cache_seqlens=129), 512)
    cases["kvcache_split4"] = (lambda: flash_attn_with_kvcache(
        decode_q, cache_k, cache_v, cache_seqlens=lengths, num_splits=4), 256)
    graphs = {}
    ops_per_graph = 16
    with torch.inference_mode():
        for name in ("dense_aligned", "dense_p5_b8"):
            fn, _ = cases[name]
            expected = fn()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for _ in range(ops_per_graph):
                    captured = fn()
            graph.replay()
            torch.testing.assert_close(captured, expected)
            graph_name = "gpu_" + name
            graphs[graph_name] = (graph, captured)
            cases[graph_name] = (graph.replay, 32)
    boxes = None
    model_input = None
    if yolov13:
        sys.path.insert(0, str(yolov13))
        import cv2
        from ultralytics import YOLO
        from ultralytics.nn.modules.block import USE_FLASH_ATTN

        if not USE_FLASH_ATTN:
            raise RuntimeError("The original YOLOv13 did not select FlashAttention.")
        image_path = yolov13 / "ultralytics/assets/bus.jpg"
        image = cv2.imread(str(image_path))
        weights = yolov13 / "yolov13n.pt"
        if image is None or not weights.is_file():
            raise FileNotFoundError("Expected the local bus.jpg and yolov13n.pt in the YOLOv13 checkout.")
        model_input = dict(weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
                           image_sha256=hashlib.sha256(image_path.read_bytes()).hexdigest(),
                           imgsz=640, half=True, rect=False, batch=1)
        model = YOLO(str(weights), task="detect")

        def predict():
            return model.predict(image, device=device, imgsz=640, rect=False, half=True, verbose=False, save=False)

        boxes = predict()[0].boxes.data.cpu().tolist()
        cases["yolov13n_predict"] = (predict, 5)

    def send(value):
        print("RESULT " + json.dumps(value, allow_nan=False), flush=True)

    send(dict(version=version("flash-attn"), gpu=torch.cuda.get_device_name(device),
              capability=torch.cuda.get_device_capability(device), cuda=torch.version.cuda,
              python=sys.version.split()[0], torch=str(torch.__version__), model_input=model_input,
              cases={k: n for k, (_, n) in cases.items()}, boxes=boxes))
    for line in sys.stdin:
        name = line.strip()
        if name == "quit":
            break
        fn, count = cases[name]
        with torch.inference_mode(name != "forward_backward_p4"):
            # The preceding block may have run in the other process's CUDA context.
            for _ in range(max(1, count // 4)):
                fn()
            torch.cuda.synchronize()
            if name in graphs:
                start_event = torch.cuda.Event(enable_timing=True)
                end_event = torch.cuda.Event(enable_timing=True)
                start_event.record()
                for _ in range(count):
                    fn()
                end_event.record()
                end_event.synchronize()
                send(start_event.elapsed_time(end_event) * 1000 / (count * ops_per_graph))
                continue
            start = time.perf_counter_ns()
            for _ in range(count):
                fn()
            torch.cuda.synchronize()
            send((time.perf_counter_ns() - start) / (1000 * count))


def read_result(process):
    for line in process.stdout:
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError(f"Benchmark worker exited with status {process.wait()}")


def compare(args):
    source = args.yolov13.resolve() if args.yolov13 else None
    wheels = {"baseline": args.baseline.resolve(strict=True), "candidate": args.candidate.resolve(strict=True)}
    samples = {}
    metadata = {}
    with tempfile.TemporaryDirectory(prefix="flash-attn-bench-") as folder:
        processes = {}
        try:
            for label, wheel in wheels.items():
                stage = Path(folder) / label
                with ZipFile(wheel) as archive:
                    archive.extractall(stage)
                command = [sys.executable, "-u", __file__, "--worker", str(stage)]
                if source:
                    command += ["--yolov13", str(source)]
                env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2",
                           YOLO_CONFIG_DIR=str(stage / "yolo_settings"), YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
                proc = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                        encoding="utf-8", env=env)
                processes[label] = proc
                metadata[label] = read_result(proc)
            old, new = metadata.values()
            if any(old[key] != new[key] for key in ("gpu", "capability", "cuda", "python", "torch", "model_input", "cases")):
                raise RuntimeError("The worker configurations differ.")
            if source:
                import torch
                from torchvision.ops import box_iou

                a, b = (torch.tensor(m["boxes"]) for m in (old, new))
                if a.shape != b.shape or not a.numel():
                    raise RuntimeError("The reference image must produce matching, nonempty detection counts.")
                overlaps = box_iou(a[:, :4], b[:, :4]).masked_fill(a[:, 5, None] != b[:, 5], -1)
                scores, order = overlaps.max(1)
                if (scores < 0.95).any() or order.unique().numel() != len(a):
                    raise RuntimeError("Could not match detections by class and IoU.")
                b = b[order]
                torch.testing.assert_close(a[:, :4], b[:, :4], rtol=0, atol=1)
                torch.testing.assert_close(a[:, 4], b[:, 4], rtol=0, atol=0.005)
            for i in range(args.rounds + 1):
                for j, name in enumerate(old["cases"]):
                    result = samples.setdefault(name, {"baseline": [], "candidate": []})
                    order = list(wheels) if (i + j) % 2 == 0 else list(reversed(wheels))
                    for label in order:
                        proc = processes[label]
                        proc.stdin.write(name + "\n")
                        proc.stdin.flush()
                        elapsed = read_result(proc)
                        if i:
                            result[label].append(elapsed)
        finally:
            for proc in processes.values():
                proc.stdin.close()
            for proc in processes.values():
                proc.wait()
                proc.stdout.close()

    summary = {}
    for case, values in samples.items():
        base, new = (statistics.median(values[k]) for k in wheels)
        gains = [a / b for a, b in zip(values["baseline"], values["candidate"])]
        paired = statistics.median(gains)
        quartiles = statistics.quantiles(gains, n=4, method="inclusive") if len(gains) > 1 else gains * 3
        summary[case] = dict(baseline_us=base, candidate_us=new, ratio_of_medians=base / new,
                             paired_ratio=paired, paired_iqr=[quartiles[0], quartiles[2]],
                             paired_faster=sum(g > 1 for g in gains), pairs=len(gains))
        print(f"{case:22s} {base:10.2f} -> {new:10.2f} us  paired {paired:.3f}x")
    data = dict(unit="us per operation; gpu_* uses CUDA events around graph replays, other rows use synchronized wall time", rounds=args.rounds,
                warmup_blocks=1, per_block_warmup="max(1, count // 4)", operations_per_graph=16,
                metadata=metadata, summary=summary, samples=samples)
    if args.output:
        args.output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--yolov13", type=Path, help="Original local YOLOv13 checkout with yolov13n.pt and bus.jpg")
    parser.add_argument("--rounds", type=int, default=9)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker, args.yolov13)
    elif not args.baseline or not args.candidate or args.rounds < 1:
        parser.error("Provide --baseline and --candidate and at least one measured round.")
    else:
        compare(args)
