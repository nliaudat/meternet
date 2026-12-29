"""Quantization-aware training of the reader for ESP-DL: int8 rounding in the loop.

    docker compose run --rm meternet python tools/qat.py --name qat_a [--lr 5e-5] [--steps 3000] [--test]

Starts from the float reader, lets esp-ppq quantize it as tools/quantize.py does, then trains the weights
of that quantized graph with the scales held where calibration put them. The loss is half the labels,
half the float reader's output. Data: the training sets only. Progress is judged on the 513 Kaggle
tuning strips (work/confidence/cuts_*.npz); --test adds the test sets, for the one run that is kept.

Out: work/qat/<name>/{meternet.espdl, log.jsonl, results.json, weights.pt}
"""
import argparse, csv, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as t
import quantize as q
from reading import right

import esp_ppq.lib as PFL
from esp_ppq import QuantableOperation, QuantizationSettingFactory, QuantizationStates
from esp_ppq.api import espdl_quantize_onnx
from esp_ppq.executor import TorchExecutor
from esp_ppq.quantization.optim.training import TQTDelegator

RUN = "work/runs/attention_clean_s1"
TRAINED = ("Conv", "Gemm", "MatMul", "LayerNormalization", "Add")     # not Clip limits or shapes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--score", nargs="+", help="no training: score the saved weights on these test sets, "
                    "or on dev (tuning strips) or agree; --test-device cpu leaves the GPU alone")
    ap.add_argument("--test-device", default="cuda")
    args = ap.parse_args()
    out = f"work/qat/{args.name}"
    device = args.test_device if args.score else "cuda"
    torch.set_num_threads(4)
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    np.random.seed(0)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(0.3)

    work = f"{out}/score_{args.score[0]}" if args.score else out      # a scoring run writes no model
    os.makedirs(work, exist_ok=True)
    q.export(RUN, f"{work}/meternet_centred.onnx")
    data = q.calibration(512, device)
    graph = espdl_quantize_onnx(
        onnx_import_file=f"{work}/meternet_centred.onnx", espdl_export_file=f"{work}/meternet.espdl",
        calib_dataloader=data, calib_steps=len(data), input_shape=[1, 3, 48, 320], target="esp32s3",
        num_of_bits=8, setting=QuantizationSettingFactory.espdl_setting(), device=device, error_report=False,
        skip_export=True)

    shapes = {op: op.inputs[1].value for op in graph.operations.values() if op.type == "Reshape"}
    with torch.no_grad():
        executor = q.allow_batches(graph, TorchExecutor(graph, device=device), t.load("own_recent")[0], device)

    real = t.MeterNet("attention", 1.0).to(device).eval()
    real.load_state_dict(torch.load(f"{RUN}/last.pt", weights_only=False, map_location=device)["model"])
    cuts = [np.load(f"work/confidence/cuts_{i}.npz") for i in range(3)]
    strips, values = np.concatenate([c["x"] for c in cuts]), [str(v) for c in cuts for v in c["v"]]

    @torch.no_grad()
    def dev():
        preds = q.read(executor, strips, device, rule=t.nearest)
        return round(float(np.mean([right(p, v) for p, v in zip(preds, values)])), 4)

    if args.score:
        saved = torch.load(f"{out}/weights.pt", map_location=device)
        for n, tensors in saved.items():
            holders = [v for v in graph.operations[n].inputs if v.is_parameter]
            for var, value in zip(holders, tensors, strict=True):
                var.value = value.to(device)
        with torch.no_grad():
            for name in args.score:
                if name == "dev":
                    res = dev()
                elif name == "agree":
                    public = t.load("public_train")[0]        # as quantize.agreement, on any device
                    x = np.array(public[np.linspace(3, len(t.load("public_train")[1]) - 4, 2000).astype(int)])
                    floats = t.predictions(real, x, device)
                    res = round(float(np.mean([a == b for a, b in zip(q.read(executor, x, device), floats)])), 4)
                else:
                    x, _, truth, _ = t.load(name)
                    truth = [str(v) for v in truth]
                    preds = q.read(executor, x, device, rule=t.nearest if name == "test_kaggle" else t.decode)
                    res = t.score(name, preds, truth)
                    if name == "own_recent":
                        cold = sum(r["status"] == "anchor" and r["meter"] == "coldwater"
                                   for r in csv.DictReader(open("work/labels/labels.csv", encoding="utf8")))
                        cut = cold - int(cold * 0.9)
                        res = {"all": res, "cold": t.score(name, preds[:cut], truth[:cut]),
                               "hot": t.score(name, preds[cut:], truth[cut:])}
                print("SCORE", name, json.dumps(res), flush=True)
        return

    log = open(f"{out}/log.jsonl", "w")

    def note(**line):
        print(json.dumps(line), flush=True)
        log.write(json.dumps(line) + "\n")
        log.flush()

    note(step=0, dev=dev(), float_dev=round(float(np.mean(
        [right(p, v) for p, v in zip(t.predictions(real, strips, device, t.nearest), values)])), 4))

    params, delegators = [], {}
    for op in graph.operations.values():
        if op.type in TRAINED:
            for var in op.inputs:
                if var.is_parameter and var.value.is_floating_point():
                    var.value = var.value.detach().clone().to(device).requires_grad_(True)
                    params.append(var.value)
        if isinstance(op, QuantableOperation):
            for cfg, var in op.config_with_variable:
                if cfg.state in (QuantizationStates.ACTIVATED, QuantizationStates.PASSIVE) and cfg not in delegators:
                    delegators[cfg] = TQTDelegator(config=cfg, var=var, is_scale_trainable=False)
                    executor.register_quantize_delegate(config=cfg, delegator=delegators[cfg])
    print("trained tensors", len(params), "values", sum(p.numel() for p in params), flush=True)

    loader = DataLoader(t.Mixed(args.steps * args.batch, "v2", 0.5), args.batch, num_workers=3,
                        pin_memory=True, drop_last=True,
                        worker_init_fn=lambda i: np.random.seed(torch.initial_seed() % 2**32))
    opt = torch.optim.Adam(params, args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=args.lr / 20)
    running, start = 0.0, time.time()
    for step, (x, y, source, coarse) in enumerate(loader, 1):
        x, y, source, coarse = (v.to(device) for v in (x, y, source, coarse))
        x, y = t.swap_wheels(x, y, source)
        x = t.augment(x, True, 0.0, 0.5)
        with torch.no_grad():
            target = t.ten_classes(real(x).softmax(-1))         # older readers have 101 classes
        logits = t.ten_logits(executor.forward_with_gradient(x * 2 - 1)[0])
        loss = 0.5 * t.loss_fn(logits, y, coarse) - 0.5 * (target * F.log_softmax(logits, -1)).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 2.0)
        opt.step()
        sched.step()
        running += loss.item()
        if step % 500 == 0 or step == args.steps:
            note(step=step, loss=round(running / (step % 500 or 500), 4), dev=dev(), seconds=round(time.time() - start))
            running = 0.0

    for cfg in delegators:                       # scales were not trained, so nothing to write back
        executor.remove_quantize_delegate(config=cfg)
    for p in params:
        p.requires_grad_(False)
    res = {"lr": args.lr, "steps": args.steps, "dev": dev()}
    with torch.no_grad():
        res["agrees_with_float"] = q.agreement(RUN, executor, device)
        if args.test:
            cold = sum(r["status"] == "anchor" and r["meter"] == "coldwater"
                       for r in csv.DictReader(open("work/labels/labels.csv", encoding="utf8")))
            res.update(q.scores(executor, device, cold - int(cold * 0.9)))
    torch.save({n: [v.value.cpu() for v in op.inputs if v.is_parameter]
                for n, op in graph.operations.items() if op.type in TRAINED}, f"{out}/weights.pt")
    for op, shape in shapes.items():             # the chip reads one window at a time
        op.inputs[1].value = shape
    platform = next(op.platform for op in graph.operations.values() if isinstance(op, QuantableOperation))
    PFL.Exporter(platform=platform).export(file_path=f"{out}/meternet.espdl", graph=graph)
    res["espdl_bytes"] = os.path.getsize(f"{out}/meternet.espdl")
    with open(f"{out}/results.json", "w") as h:
        json.dump(res, h, indent=2)
    print("RESULT", json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
