#!/usr/bin/env python
"""Train MNIST MLP (784-24-10), export fp32 + int8 TFLite, embed as C arrays.

Run with the tf-mnist venv:
  C:\\Users\\Xwate\\venvs\\tf-mnist\\Scripts\\python.exe mnist/tools/train_mnist.py
"""
import os

import numpy as np

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf

MNIST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAIN_DIR = os.path.join(MNIST_DIR, "main")
MODELS_DIR = os.path.join(MNIST_DIR, "models")
TEST_IMAGE_COUNT = 20

np.random.seed(0)
tf.random.set_seed(0)

(x_train_u8, y_train), (x_test_u8, y_test) = tf.keras.datasets.mnist.load_data()
x_train = x_train_u8.reshape(-1, 784).astype(np.float32) / 255.0
x_test = x_test_u8.reshape(-1, 784).astype(np.float32) / 255.0

model = tf.keras.Sequential(
    [
        tf.keras.layers.Input(shape=(784,)),
        tf.keras.layers.Dense(24, activation="relu"),
        tf.keras.layers.Dense(10, activation="softmax"),
    ]
)
model.summary()
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"],
)
model.fit(
    x_train,
    y_train,
    epochs=8,
    batch_size=128,
    validation_split=0.1,
    verbose=2,
)
keras_acc = model.evaluate(x_test, y_test, verbose=0)[1]
print(f"keras fp32 test accuracy: {keras_acc * 100:.2f}%")

# ---- fp32 tflite ----
conv = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_fp32 = conv.convert()
fp32_path = os.path.join(MODELS_DIR, "mnist_fp32.tflite")
with open(fp32_path, "wb") as f:
    f.write(tflite_fp32)


# ---- int8 tflite (full integer) ----
def rep_ds():
    rng = np.random.default_rng(0)
    for i in rng.choice(len(x_train), 300, replace=False):
        yield [x_train[i : i + 1]]


conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep_ds
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8
conv.inference_output_type = tf.int8
tflite_int8 = conv.convert()
int8_path = os.path.join(MODELS_DIR, "mnist_int8.tflite")
with open(int8_path, "wb") as f:
    f.write(tflite_int8)

print(f"fp32 tflite: {len(tflite_fp32)} bytes -> {fp32_path}")
print(f"int8 tflite: {len(tflite_int8)} bytes -> {int8_path}")


def inspect_and_eval(tflite_bytes, name, is_int8):
    it = tf.lite.Interpreter(model_content=tflite_bytes)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    out = it.get_output_details()[0]
    ops = [o["op_name"] for o in it._get_ops_details()]
    print(f"[{name}] ops: {ops}")
    print(f"[{name}] input : shape={inp['shape'].tolist()} dtype={inp['dtype'].__name__} quant={inp['quantization']}")
    print(f"[{name}] output: shape={out['shape'].tolist()} dtype={out['dtype'].__name__} quant={out['quantization']}")
    correct = 0
    for i in range(len(x_test)):
        x = x_test[i : i + 1]
        if is_int8:
            scale, zp = inp["quantization"]
            x = np.clip(np.round(x / scale) + zp, -128, 127).astype(np.int8)
        it.set_tensor(inp["index"], x)
        it.invoke()
        y = it.get_tensor(out["index"])[0]
        correct += int(np.argmax(y)) == int(y_test[i])
    acc = correct / len(x_test) * 100
    print(f"[{name}] tflite test accuracy: {acc:.2f}%")
    return acc


acc_fp32 = inspect_and_eval(tflite_fp32, "fp32", False)
acc_int8 = inspect_and_eval(tflite_int8, "int8", True)


# ---- export C arrays ----
def c_array(values, per_line=12):
    lines = []
    for i in range(0, len(values), per_line):
        lines.append("    " + ", ".join(f"0x{int(b):02x}" for b in values[i : i + per_line]) + ",")
    return "\n".join(lines)


def write_model(name, tflite_bytes):
    h_path = os.path.join(MAIN_DIR, f"{name}.h")
    cc_path = os.path.join(MAIN_DIR, f"{name}.cc")
    with open(h_path, "w", encoding="utf-8") as f:
        f.write(f"#pragma once\nextern const unsigned char g_{name}[];\nextern const int g_{name}_len;\n")
    with open(cc_path, "w", encoding="utf-8") as f:
        f.write(f'#include "{name}.h"\n\n')
        f.write(f"alignas(8) const unsigned char g_{name}[] = {{\n{c_array(tflite_bytes)}\n}};\n")
        f.write(f"const int g_{name}_len = {len(tflite_bytes)};\n")
    print(f"exported {h_path} / {cc_path}")


write_model("model_fp32", tflite_fp32)
write_model("model_int8", tflite_int8)

# ---- 20 test images (2 per digit, raw uint8 pixels) ----
sel = []
for digit in range(10):
    idx = np.flatnonzero(y_test == digit)[:2]
    sel.extend(int(i) for i in idx)
sel = sel[:TEST_IMAGE_COUNT]
labels = [int(y_test[i]) for i in sel]
print("test image indices:", sel)
print("test image labels :", labels)

with open(os.path.join(MAIN_DIR, "test_images.h"), "w", encoding="utf-8") as f:
    f.write("#pragma once\n#include <cstdint>\n\n")
    f.write(f"constexpr int kTestImageCount = {TEST_IMAGE_COUNT};\n")
    f.write("constexpr int kTestImagePixels = 784;\n\n")
    f.write("static const uint8_t kTestImages[kTestImageCount][kTestImagePixels] = {\n")
    for i in sel:
        px = x_test_u8[i].reshape(-1)
        f.write("  {\n" + c_array(px, 28) + "\n  },\n")
    f.write("};\n\n")
    f.write("static const uint8_t kTestLabels[kTestImageCount] = {\n    " + ", ".join(str(v) for v in labels) + ",\n};\n")
print("exported test_images.h")

print(f"\nSUMMARY: keras fp32 acc={keras_acc * 100:.2f}%  fp32 tflite acc={acc_fp32:.2f}%  int8 tflite acc={acc_int8:.2f}%")
