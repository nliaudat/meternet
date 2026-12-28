"""ONNX -> .tflite for the reader, the up/down network and the finder. Runs in the tflite image.

    docker compose run --rm tflite python tools/tflite_export.py

See tools/tflite_data.py for the steps before and after. In work/tflite/ it writes, per network,
<name>_float32.tflite and <name>_uint8.tflite. The uint8 one is int8 inside and takes the camera's
pixels as they are: its input scale is 2/255 about zero point 127 or 128.
"""
import os, shutil, sys, time
import numpy as np
import onnx2tf
import onnx2tf.onnx2tf
import tensorflow as tf

# onnx2tf fetches sample photos from the internet to try the graph on, stored as a Python pickle. Neither
# is wanted: give it noise of the same shape instead (the service has no network either).
onnx2tf.onnx2tf.download_test_image_data = lambda: np.random.default_rng(0).random((20, 128, 128, 3)).astype(np.float32)

OUT = "work/tflite"
MODELS = ("reader", "updown", "finder")


def convert(name):
    work = f"{OUT}/{name}_saved"
    shutil.rmtree(work, ignore_errors=True)
    onnx2tf.convert(input_onnx_file_path=f"{OUT}/{name}.onnx", output_folder_path=work,
                    output_signaturedefs=True, not_use_onnxsim=True, non_verbose=True)
    with open(f"{OUT}/{name}_float32.tflite", "wb") as h:       # onnx2tf's own file has no signature
        h.write(tf.lite.TFLiteConverter.from_saved_model(work).convert())

    calib = np.load(f"{OUT}/{name}_calib.npy")
    c = tf.lite.TFLiteConverter.from_saved_model(work)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = lambda: ([calib[i:i + 1]] for i in range(len(calib)))
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]     # fails rather than stay float
    c.inference_input_type = c.inference_output_type = tf.uint8
    with open(f"{OUT}/{name}_uint8.tflite", "wb") as h:
        h.write(c.convert())
    shutil.rmtree(work)


class Net:
    """A .tflite file: pixels (uint8, NHWC, one image) in, dict of float outputs out."""

    def __init__(self, path, threads=None):
        self.interpreter = tf.lite.Interpreter(model_path=path, num_threads=threads or os.cpu_count())
        self.run = self.interpreter.get_signature_runner()
        (self.name, self.input), = self.run.get_input_details().items()

    def __call__(self, image):
        if self.input["dtype"] == np.float32 and image.dtype == np.uint8:
            image = image.astype(np.float32) / 127.5 - 1
        out = self.run(**{self.name: image})
        for k, d in self.run.get_output_details().items():
            if d["dtype"] == np.uint8:
                scale, zero = d["quantization"]
                out[k] = (out[k].astype(np.float32) - zero) * scale
        return out


def run_tests(name, kind):
    net = Net(f"{OUT}/{name}_{kind}.tflite")
    out = {}
    with np.load(f"{OUT}/{name}_test.npz") as test:
        for split in test.files:
            x = test[split]
            (key,) = net(x[:1]).keys()
            out[split] = np.concatenate([net(x[i:i + 1])[key] for i in range(len(x))])
            print(name, kind, split, out[split].shape, flush=True)
    np.savez(f"{OUT}/{name}_{kind}_out.npz", **out)


def describe(name):
    for kind in ("float32", "uint8"):
        net = Net(f"{OUT}/{name}_{kind}.tflite")
        i = net.input
        print(f"{name}_{kind}: {os.path.getsize(f'{OUT}/{name}_{kind}.tflite')} bytes, input {i['shape'].tolist()} "
              f"{i['dtype'].__name__} {i['quantization']}, outputs "
              + ", ".join(f"{k} {d['shape'].tolist()} {d['quantization']}" for k, d in net.run.get_output_details().items()),
              flush=True)
        ops = sorted({o["op_name"] for o in net.interpreter._get_ops_details()} - {"DELEGATE"})
        print("  ops:", " ".join(ops), flush=True)


def serve(kind):
    """Run the .tflite networks for scripts that hold the photos but have no TensorFlow: they leave pixels
    in serve_<kind>/ask_<network>.npy and take the outputs from answer.npz. Ends when "stop" appears."""
    d = f"{OUT}/serve_{kind}"
    nets = {name: Net(f"{OUT}/{name}_{kind}.tflite", threads=4) for name in MODELS}
    while not os.path.exists(f"{d}/stop"):
        asked = [name for name in MODELS if os.path.exists(f"{d}/ask_{name}.npy")]
        if not asked:
            time.sleep(0.005)
            continue
        out = nets[asked[0]](np.load(f"{d}/ask_{asked[0]}.npy"))
        os.remove(f"{d}/ask_{asked[0]}.npy")
        np.savez(f"{d}/part.npz", **out)
        os.replace(f"{d}/part.npz", f"{d}/answer.npz")


if __name__ == "__main__":
    if sys.argv[1:2] == ["serve"]:
        serve(sys.argv[2])
        sys.exit()
    names = sys.argv[1:] or MODELS
    for name in names:
        convert(name)
        describe(name)
        if os.path.exists(f"{OUT}/{name}_test.npz"):
            for kind in ("float32", "uint8"):
                run_tests(name, kind)
