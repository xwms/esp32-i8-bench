# mnist — 端侧 int8 基准工程（MLP 784-24-10）

供实验 1（Tensor Arena 临界值）、实验 2（PSRAM vs SRAM）、实验 3（fp32 vs int8）使用的 MNIST 推理工程。三个实验共用同一对模型（同源训练 + 量化）：

- 结构：MLP `784 → 24 (ReLU) → 10 (Softmax)`，参数量 19090
- 产物：`models/mnist_fp32.tflite`、`models/mnist_int8.tflite`；对应 C 数组 `main/model_fp32.*`、`main/model_int8.*`
- 测试集：20 张 MNIST 测试图（每个数字 2 张）嵌在 `main/test_images.h`，板端循环喂图推理

## 重新训练（可选）

训练用独立的 Python 3.11 + TensorFlow 环境（不污染 ESP-IDF 的 venv）：

```powershell
python -m venv C:\Users\<you>\venvs\tf-mnist
C:\Users\<you>\venvs\tf-mnist\Scripts\python.exe -m pip install tensorflow
C:\Users\<you>\venvs\tf-mnist\Scripts\python.exe mnist\tools\train_mnist.py
```

脚本会重新生成 `models/*.tflite` 和 `main/` 下的模型 / 测试图 C 数组，并打印两版模型在 10k 测试集上的准确率。

## 编译烧录

`sdkconfig.defaults` 已包含 PSRAM 配置（OCT 80MHz），首次构建自动生成 `sdkconfig`（`COMx` 换成本机串口）：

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

## 串口输出

- `SRAM free before/after model: ...`、`model @ %p (%d bytes)`：模型副本落点与内部 SRAM 占用
- `AllocateTensors() OK` / `failed`、`Arena used: %d bytes (configured: %d bytes)`：arena 分配结果与实际用量
- `Invoke OK, %d us`、`Pred d, label l, score`：每次推理耗时与预测
- `Pass done: x/20 correct`：20 张测试图一轮跑完的准确数
