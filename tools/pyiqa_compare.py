#!/usr/bin/env python3
"""Time the Perceptual Index of the pyiqa package (IQA-PyTorch) on the fixed inputs (optional, E8).

  python3 tools/pyiqa_compare.py --manifest data/inputs/manifest.json --out results/<run>/pyiqa [--cpu]

Inputs: the first image of the manifest at every size class (the 1080x800 crop and the
complete 2K image), the same files that the CUDA extension and the OpenMP versions are
timed on.

Devices: the GPU (cuda) when torch can use one. The CPU is timed only with --cpu, because
pyiqa on the CPU is not a reference point of this project: the comparison of interest is
GPU against GPU on the same machine.

Protocol, per device and input: one warm-up call (weights, CUDA context, allocator), then
--reps timed calls (default 3). A timed call is metric(path): image decoding, the transfer
to the device and the score ("seconds"). On cuda, torch.cuda.synchronize() is called before
the clock starts and before it stops, so that queued kernels are inside the timed region.

The times of pi_eval and pi_eval_cuda do not contain image decoding. For a like-for-like
comparison the same calls are therefore timed a second time on an image that pyiqa has
already decoded into a tensor in main memory ("seconds_decoded": transfer to the device and
the score). If the installed pyiqa does not accept a tensor, this second timing is left
empty with a note, and the first one stands.

Writes <out>/pyiqa.json: the versions of pyiqa, torch and CUDA, and one entry per device
and input with every timing and the PI value pyiqa returns. A device or input that fails is
recorded with its error and does not stop the others. pyiqa downloads its model weights on
first use. Its PI uses its own MATLAB-compatible resizing and colour conversion, so the
value is expected to be close to, not identical with, the value of pi_eval.

Exit status: 0 if at least one timing was taken, 3 if there was nothing to time (no GPU
and no --cpu), 1 otherwise.
"""
import argparse
import json
import os
import sys
import time


def first_image_inputs(manifest):
    """The entries of the first image: one per size class."""
    inputs = json.load(open(manifest))["inputs"]
    return [i for i in inputs if i.get("image", "") == inputs[0].get("image", "")] if "image" in inputs[0] else inputs[:1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=3, help="timed calls per device and input (default 3)")
    ap.add_argument("--cpu", action="store_true", help="also time pyiqa on the CPU")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    out_path = os.path.join(a.out, "pyiqa.json")
    doc = {"pyiqa": "", "torch": "", "cuda": "", "cudnn": "", "gpu": "", "reps": a.reps, "runs": [], "notes": []}

    def save():
        with open(out_path, "w") as f:
            json.dump(doc, f, indent=1)

    try:
        import pyiqa
        import torch
    except Exception as e:  # noqa: BLE001 - recorded for the run summary
        doc["notes"].append(f"import failed: {type(e).__name__}: {e}")
        save()
        print(doc["notes"][-1])
        return 1
    doc["pyiqa"] = getattr(pyiqa, "__version__", "")
    doc["torch"] = torch.__version__
    doc["cuda"] = torch.version.cuda or ""
    doc["torch_threads"] = torch.get_num_threads()
    try:
        doc["cudnn"] = str(torch.backends.cudnn.version() or "")
    except Exception:  # noqa: BLE001 - informational only
        pass

    devices = []
    if torch.cuda.is_available():
        devices.append("cuda")
        doc["gpu"] = torch.cuda.get_device_name(0)
    else:
        doc["notes"].append("torch cannot use a GPU on this machine (torch.cuda.is_available() is false)")
    if a.cpu:
        devices.append("cpu")
    inputs = first_image_inputs(a.manifest)
    if not devices:
        doc["notes"].append("nothing was timed: no GPU, and the CPU is timed only with --cpu")
        save()
        print("; ".join(doc["notes"]))
        return 3

    for device in devices:
        metric = None
        error = ""
        try:
            metric = pyiqa.create_metric("pi", device=torch.device(device))
        except Exception as e:  # noqa: BLE001 - recorded, the next device is still tried
            error = f"create_metric failed: {type(e).__name__}: {e}"
        for inp in inputs:
            run = {"input": inp["id"], "size_class": inp.get("size_class", ""), "width": inp.get("width"),
                   "height": inp.get("height"), "device": device, "seconds": [], "pi": None, "warmup_seconds": None}
            try:
                if metric is None:
                    raise RuntimeError(error)
                t0 = time.perf_counter()
                metric(inp["path"])  # warm-up, not part of the timings
                if device == "cuda":
                    torch.cuda.synchronize()
                run["warmup_seconds"] = time.perf_counter() - t0
                for _ in range(a.reps):
                    if device == "cuda":
                        torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    value = float(metric(inp["path"]))
                    if device == "cuda":
                        torch.cuda.synchronize()
                    run["seconds"].append(time.perf_counter() - t0)
                    run["pi"] = value
                # the same calls without image decoding
                try:
                    from pyiqa.utils.img_util import imread2tensor
                    tensor = imread2tensor(inp["path"]).unsqueeze(0)
                    value_t = float(metric(tensor))  # warm-up for this kind of input
                    run["seconds_decoded"] = []
                    for _ in range(a.reps):
                        if device == "cuda":
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        value_t = float(metric(tensor))
                        if device == "cuda":
                            torch.cuda.synchronize()
                        run["seconds_decoded"].append(time.perf_counter() - t0)
                    run["pi_decoded"] = value_t
                except Exception as e:  # noqa: BLE001 - the timing with decoding stands
                    run["seconds_decoded"] = []
                    run["decoded_note"] = f"{type(e).__name__}: {e}"
                print(f"pyiqa PI on {device}, {inp['id']}: median {sorted(run['seconds'])[len(run['seconds']) // 2]:.3f} s "
                      f"of {a.reps} call(s), PI {run['pi']:.4f}")
            except Exception as e:  # noqa: BLE001 - recorded, the other inputs and devices still run
                run["error"] = str(e) if metric is None else f"{type(e).__name__}: {e}"
                print(f"pyiqa on {device}, {inp['id']} failed: {run['error']}")
            doc["runs"].append(run)
            save()
    save()
    return 0 if any(r["seconds"] for r in doc["runs"]) else 1


if __name__ == "__main__":
    sys.exit(main())
