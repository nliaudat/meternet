"""The per-digit teacher models: every .onnx in teachers/100cls_RGB and teachers/10cls_RGB.

100-class models read wheel positions in tenths and make the labels. 10-class models read whole digits and
cross-check them. A new file in either folder is used by the next run of reread.py.
"""
import glob, os
import onnxruntime as ort

# The single model for scripts that use one (baseline, wheel label checks).
BEST = "teachers/100cls_RGB/digit_recognizer_v46.onnx"


def paths(classes):
    found = sorted(glob.glob(f"teachers/{classes}cls_RGB/*.onnx"))
    if not found:
        raise SystemExit(f"no teacher models in teachers/{classes}cls_RGB/")
    return found


def name(path):
    return os.path.splitext(os.path.basename(path))[0].replace("digit_recognizer_", "")


def load(classes, options=None):
    return {name(p): ort.InferenceSession(p, options) for p in paths(classes)}
