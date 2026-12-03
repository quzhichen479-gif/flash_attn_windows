"""Alternate two wheels' dense inference kernels in one CUDA context and one YOLOv13n."""
import argparse
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from zipfile import ZipFile

from compare_wheels import check_detections, paired_summary


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def measure(args):
    import torch
    import cv2

    roots = dict(zip(("baseline", "candidate"), args.stages))
    wrappers = []
    for path in roots.values():
        mod = ast.parse((path / "flash_attn/flash_attn_interface.py").read_text(encoding="utf-8"))
        wrappers.append({n.name: ast.dump(n) for n in mod.body if isinstance(n, ast.FunctionDef)
                         and n.name in ("flash_attn_func", "_is_compiling")})
    assert wrappers[0] == wrappers[1] and len(wrappers[0]) == 2
    sys.path[:0] = [str(roots["baseline"]), str(args.yolov13)]
    import flash_attn.flash_attn_interface as interface
    import ultralytics.nn.modules.block as block
    from ultralytics import YOLO

    native = {"baseline": interface.flash_attn_gpu}
    pyd, = roots["candidate"].glob("flash_attn_2_cuda*.pyd")
    spec = importlib.util.spec_from_file_location("candidate.flash_attn_2_cuda", pyd)
    native["candidate"] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native["candidate"])
    for name, mod in native.items():
        assert Path(mod.__file__).resolve().parent == roots[name] and hasattr(mod, "fwd_inference")
    assert block.USE_FLASH_ATTN and block.flash_attn_func is interface.flash_attn_func and interface._HAS_FWD_INFERENCE
    torch.set_num_threads(2)
    torch.manual_seed(120)
    weights = args.yolov13 / "yolov13n.pt"
    photo = args.yolov13 / "ultralytics/assets/bus.jpg"
    image = cv2.imread(str(photo))
    model = YOLO(str(weights), task="detect")
    device = torch.cuda.current_device()

    def predict():
        return model.predict(image, device=device, imgsz=640, rect=False, half=True, verbose=False, save=False)

    qkv = [torch.randn(1, 400, 4, 32, device=device, dtype=torch.float16) for _ in range(3)]
    graphs, boxes = {}, {}
    graph_ops, replays, images = 16, 64, 10
    samples = {case: {name: [] for name in native} for case in ("gpu_dense_p5", "yolov13n_predict")}
    with torch.inference_mode():
        ref = torch.nn.functional.scaled_dot_product_attention(*(x.float().transpose(1, 2) for x in qkv)).transpose(1, 2)
        for name, mod in native.items():
            interface.flash_attn_gpu = mod
            boxes[name] = predict()[0].boxes.data.cpu()
            torch.testing.assert_close(interface.flash_attn_func(*qkv).float(), ref, atol=0.003, rtol=0.003)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(graph_ops):
                    out = interface.flash_attn_func(*qkv)
            g.replay()
            torch.testing.assert_close(out.float(), ref, atol=0.003, rtol=0.003)
            graphs[name] = g, out
        detections = check_detections(boxes["baseline"], boxes["candidate"])
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        for cycle in range(args.rounds + 1):
            for name in (list(native) if cycle % 2 == 0 else list(reversed(native))):
                interface.flash_attn_gpu = native[name]
                g = graphs[name][0]
                for _ in range(4):
                    g.replay()
                begin.record()
                for _ in range(replays):
                    g.replay()
                end.record()
                end.synchronize()
                kernel_us = begin.elapsed_time(end) * 1000 / (graph_ops * replays)
                for _ in range(2):
                    predict()
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                for _ in range(images):
                    predict()
                torch.cuda.synchronize()
                elapsed_us = (time.perf_counter_ns() - start) / (1000 * images)
                if cycle:
                    samples["gpu_dense_p5"][name].append(kernel_us)
                    samples["yolov13n_predict"][name].append(elapsed_us)
    result = dict(gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), rounds=args.rounds,
                  method="Alternating AB/BA in one process, CUDA context, YOLO instance and bytecode-equivalent dense API.",
                  weights_sha256=digest(weights), image_sha256=digest(photo), imgsz=640, batch=1, fp16=True,
                  wheel_sha256={k: digest(getattr(args, k)) for k in native},
                  boxes=boxes["baseline"].tolist(), detection_comparison=detections, graph_ops=graph_ops, replays=replays,
                  images_per_sample=images, samples_us=samples, summary={k: paired_summary(v) for k,v in samples.items()})
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result["summary"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("baseline", "candidate", "yolov13", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=30)
    parser.add_argument("--stages", type=Path, nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("At least one measured pair is required.")
    if args.stages:
        measure(args)
    else:
        with tempfile.TemporaryDirectory(prefix="fa-shared-") as tmp:
            stages = []
            for label in ("baseline", "candidate"):
                stage = Path(tmp) / label
                with ZipFile(getattr(args, label)) as z:
                    z.extractall(stage)
                stages.append(str(stage))
            env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", YOLO_OFFLINE="true",
                       YOLO_AUTOINSTALL="false", YOLO_CONFIG_DIR=str(Path(tmp) / "settings"))
            subprocess.run([sys.executable, "-B", __file__, *sys.argv[1:], "--stages", *stages], env=env, check=True)
