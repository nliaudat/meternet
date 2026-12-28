"""int8 quantization for ESP-DL, scored on the same test sets as the float model.

    docker compose run --rm meternet python tools/quantize.py [--tqt] [--target esp32s3]

The model exported here has no "x * 2 - 1" of its own: its input is in [-1, 1], so the firmware feeds
pixel / 127.5 - 1. Left inside the model, esp-ppq gave the "x * 2" the input's range and cut it off at 1,
which was most of the int8 loss measured before 2026-12-27.

In:  work/runs/<run>/last.pt, work/prepared/
Out: work/runs/<run>/int8_<target>[_tqt]/{meternet.espdl, results.json, ...}

The scores come from esp-ppq's simulation of the quantized graph, not from a chip.
"""
import argparse, json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as t

from esp_ppq import QuantizationSettingFactory
from esp_ppq.api import espdl_quantize_onnx
from esp_ppq.executor import TorchExecutor


def calibration(n, device):
    """Training windows only: half own meters, half public, spread evenly over each set."""
    out = []
    for split in ("own_train", "public_train"):
        x = t.load(split)[0]
        pick = np.linspace(0, len(x) - 1, n // 2).astype(int)
        out += [torch.from_numpy(np.array(x[i:i + 1])).permute(0, 3, 1, 2) for i in pick]
    return [t.augment(b.to(device), False) * 2 - 1 for b in out]


def windows(x, device):
    return t.augment(torch.from_numpy(np.array(x)).permute(0, 3, 1, 2).to(device), False) * 2 - 1


class Centred(torch.nn.Module):
    """The reader, taking input already in [-1, 1]."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        b = self.m.backbone
        return self.m.head(b.collapse(b.net(x)).squeeze(2))


def export(run_dir, path):
    model = t.MeterNet("attention", 1.0)
    model.load_state_dict(torch.load(f"{run_dir}/last.pt", map_location="cpu", weights_only=False)["model"])
    torch.onnx.export(Centred(model).eval(), torch.zeros(1, 3, 48, 320), path, input_names=["window"],
                      output_names=["digits"], opset_version=18, dynamo=False)


def read(run, x, device, size=128, rule=t.decode):
    out = []
    for i in range(0, len(x), size):
        out += [rule(q) for q in t.wheels(run(windows(x[i:i + size], device))[0].float().softmax(-1))]
    return out


def allow_batches(graph, executor, x, device):
    """The export fixes the batch size at 1 in some Reshape shapes. Lift that for scoring only
    (the .espdl file is already written), and check the outputs match one-at-a-time."""
    single = torch.cat([executor(windows(x[i:i + 1], device))[0] for i in range(64)])
    for op in graph.operations.values():
        if op.type == "Reshape":
            shape = op.inputs[1].value
            if len(shape) >= 3 and int(shape[0]) == 1:
                shape = shape.clone() if torch.is_tensor(shape) else shape.copy()
                shape[0] = -1
                op.inputs[1].value = shape
    executor = TorchExecutor(graph, device=device)
    batched = executor(windows(x[:64], device))[0]
    gap = (single - batched).abs().max().item()
    same = (single.argmax(-1) == batched.argmax(-1)).float().mean().item()
    print(f"batch check: largest output difference {gap:.6f}, same class {same:.4f}", flush=True)
    assert same > 0.995 and gap < 0.5, "batched outputs differ"
    return executor


def agreement(run_dir, run, device, n=2000):
    """Share of training-source windows where int8 reads what the float model reads.

    Use this, not the test sets, to choose between quantization settings.
    """
    model = t.MeterNet("attention", 1.0).to(device)
    model.load_state_dict(torch.load(f"{run_dir}/last.pt", weights_only=False)["model"])
    x = t.load("public_train")[0]
    pick = np.linspace(3, len(t.load("public_train")[1]) - 4, n).astype(int)
    floats = t.predictions(model, np.array(x[pick]), device)
    return round(sum(a == b for a, b in zip(read(run, x[pick], device), floats)) / n, 4)


def scores(run, device, cut):
    res = {}
    for name in ("own_recent", "test_kaggle", "test_scut", "test_wmeter"):
        x, _, truth, _ = t.load(name)
        truth = [str(v) for v in truth]
        preds = read(run, x, device, rule=t.nearest if name == "test_kaggle" else t.decode)
        res[name] = t.score(name, preds, truth)
        if name == "own_recent":
            res["own_recent_cold"] = t.score(name, preds[:cut], truth[:cut])
            res["own_recent_hot"] = t.score(name, preds[cut:], truth[cut:])
        print(name, res[name], flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="work/runs/attention_clean_s1")
    ap.add_argument("--target", default="esp32s3", choices=["esp32s3", "esp32p4"])
    ap.add_argument("--calib", type=int, default=512)   # 1024 agreed less with float: 84 against 88%
    ap.add_argument("--equalize", action="store_true", help="balance weight ranges between layers first")
    ap.add_argument("--tqt", action="store_true", help="fine-tune the int8 scales (slower)")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--lr", type=float, default=1e-5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = f"{args.run}/int8_{args.target}{'_eq' if args.equalize else ''}{'_tqt' if args.tqt else ''}"
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)

    setting = QuantizationSettingFactory.espdl_setting()
    setting.equalization = args.equalize
    if args.tqt:
        setting.tqt_optimization = True
        s = setting.tqt_optimization_setting
        s.steps, s.lr, s.collecting_device = args.steps, args.lr, device

    export(args.run, f"{out}/meternet_centred.onnx")
    data = calibration(args.calib, device)
    graph = espdl_quantize_onnx(
        onnx_import_file=f"{out}/meternet_centred.onnx", espdl_export_file=f"{out}/meternet.espdl",
        calib_dataloader=data, calib_steps=len(data), input_shape=[1, 3, 48, 320],
        target=args.target, num_of_bits=8, setting=setting, device=device, error_report=False)

    with torch.no_grad():
        executor = allow_batches(graph, TorchExecutor(graph, device=device), t.load("own_recent")[0], device)
        # own_recent lists the cold meter first; this is how many of its windows are cold
        import csv
        cold = sum(r["status"] == "anchor" and r["meter"] == "coldwater"
                   for r in csv.DictReader(open("work/labels/labels.csv", encoding="utf8")))
        res = scores(executor, device, cold - int(cold * 0.9))
    with torch.no_grad():
        res["agrees_with_float"] = agreement(args.run, executor, device)
    res["espdl_bytes"] = os.path.getsize(f"{out}/meternet.espdl")
    with open(f"{out}/results.json", "w") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
