# mnist — 端侧 int8 基准工程（MLP 784-24-10）

供实验 1（Tensor Arena 临界值）、实验 2（PSRAM vs SRAM）、实验 3（fp32 vs int8）使用的 MNIST 推理工程。三个实验共用同一对模型（同源训练 + 量化）：

- 结构：MLP `784 → 24 (ReLU) → 10 (Softmax)`，参数量 19090
- 产物：`models/mnist_fp32.tflite`、`models/mnist_int8.tflite`；对应 C 数组 `main/model_fp32.*`、`main/model_int8.*`
- 测试集：20 张 MNIST 测试图（每个数字 2 张）嵌在 `main/test_images.h`，板端循环喂图推理

## 生成模型（首次构建前必须）

模型产物不入库（`models/*.tflite`、`main/model_*.cc/.h`、`main/test_images.h`），首次构建前先跑训练脚本本地生成。训练需要 TensorFlow（CPU 版即可），在仓库根目录建 `.venv`（已 gitignore，不污染 ESP-IDF 的 Python 环境），要求 Python 3.11 或 3.12：

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r mnist\tools\requirements.txt
.venv\Scripts\python.exe mnist\tools\train_mnist.py
```

脚本会重新生成 `models/*.tflite` 和 `main/` 下的模型 / 测试图 C 数组，并打印两版模型在 10k 测试集上的准确率。

## 编译烧录

前提：已按上一节跑过训练脚本生成模型产物（不入库）。`sdkconfig.defaults` 已包含 PSRAM 配置（OCT 80MHz），首次构建自动生成 `sdkconfig`（`COMx` 换成本机串口）：

```powershell
cd mnist
idf.py set-target esp32s3
idf.py -p COMx flash monitor
```

## 实验开关（`main/main.cc` 顶部）

| 开关 | 取值 | 用途 |
| --- | --- | --- |
| `USE_FP32_MODEL` | 0 = int8 / 1 = fp32 | 实验 3 模型格式切换 |
| `MODEL_IN_PSRAM` | 0 = 内部 SRAM / 1 = PSRAM | 实验 2 基线 / 实验组 |
| `kTensorArenaSize` | 字节 | 实验 1 临界值搜索 |

> `kTensorArenaSize` 默认 16KB 是部署前的保守初始值（模型自定、未测需求时取的 2^14 保底），**不是**最优值：实验 1 实测 int8 临界 3064B / 推荐 3584B，实验 3 测得 fp32 临界 3880B。

## 串口输出

- `SRAM free before/after model: ...`、`model @ %p (%d bytes)`：模型副本落点与内部 SRAM 占用
- `AllocateTensors() OK` / `failed`、`Arena used: %d bytes (configured: %d bytes)`：arena 分配结果与实际用量
- `Invoke OK, %d us`、`Pred d, label l, score`：每次推理耗时与预测
- `Pass done: x/20 correct`：20 张测试图一轮跑完的准确数
