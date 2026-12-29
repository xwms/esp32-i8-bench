# ESP32-S3 端侧 int8 推理：内存与延迟权衡

用同一个 MNIST 模型（MLP 784→24→10，同源训练 fp32 + 量化 int8）做四组端侧实验，量化“内存怎么规划、数据放哪、用什么数值格式、算子实现差多少”的工程权衡。

## 硬件配置
- ESP32-S3 N16R8 (16MB Flash, 8MB PSRAM)
- ESP-IDF v5.5.7，esp-tflite-micro 1.4.4（内置 esp-nn）
- CPU 160MHz，PSRAM 80MHz OCT，flash 80MHz QIO

## 实验 1: Tensor Arena 临界值

int8 模型逐字节二分逼近 `AllocateTensors()` 的失败边界：

| 项目 | 结果 |
| --- | --- |
| 初始 16KB 配置 used / 余量 | 3068 B / 81.27% |
| 实测临界值 | **3064 B**（3064 OK / 3063 FAIL） |
| 临界处 used | 3060 B（= 配置 − 4） |
| 推荐配置 | **3.5KB（3584 B）**（临界 + 10% 余量），省约 12.5KB |

**结论**：`arena_used_bytes()` 会随配置浮动（紧贴临界时报「配置−4」），只能当参考，临界值必须实测；分配器是硬边界拒绝；临界配置下 `Invoke()` 无额外临时峰值；工程上取“实测临界 + 10% headroom”。详见 [experiment/TACVS](experiment/TACVS/README.md)。

## 实验 2: PSRAM vs SRAM

固定 arena = 3.5KB 在内部 SRAM，只把模型权重（21984 B）换成内部 SRAM / PSRAM 两种落点，各采 20 次 Invoke：

| 指标 | 基线（内部 SRAM） | 实验组（PSRAM） |
| --- | --- | --- |
| Invoke 中位延迟 | 404.0 µs | 413.5 µs（**+2.35%**） |
| IQR | 15.0 µs | 24.75 µs |
| 模型占内部 SRAM | 22020 B | 0（释放 21.5 KB） |

**结论**：模型放 PSRAM 延迟 +9.5 µs（+2.35%，绝对值与抖动同量级），释放 21.5KB 内部 SRAM；SRAM 紧张时值得挪，延迟敏感或 SRAM 宽裕时留内部 SRAM。详见 [experiment/PSRAMvsSRAM](experiment/PSRAMvsSRAM/README.md)。

## 实验 3: fp32 vs int8

同一模型的两版（同源训练 fp32 + full-integer 量化 int8），模型均放 PSRAM、arena 同配置：

| 指标 | fp32 | int8 | 对比 |
| --- | --- | --- | --- |
| 模型大小 | 78084 B | 21984 B | int8 省 71.8%（3.55×） |
| arena 临界值 | 3880 B | 3064 B | int8 少 21.0% |
| Invoke 中位延迟 | 1535.0 µs | 417.0 µs | int8 快 3.68× |
| 10k 测试集准确率 | 95.40% | 95.38% | −0.02pp |

**结论**：int8 体积 / arena / 延迟全面占优、精度几乎无损（板载 20 图双方 19/20 持平；延迟优势含 esp-nn 的 int8 SIMD 加速，fp32 走参考实现）——在 ESP32-S3 + esp-tflite-micro 上端侧默认 int8（esp-nn 只优化 int8；fp16/fp8 无硬件与库支持，不在候选）。详见 [experiment/FP32vsINT8](experiment/FP32vsINT8/README.md)。

## 实验 4: esp-nn 开启 vs 关闭

同一会话三组连测（各 20 次 Invoke；int8 组只切 `ESP_TFLITE_MICRO_USE_ESP_NN`——关掉即回退 TFLM 参考内核，fp32 组切 `USE_FP32_MODEL`，其余同实验 3 配置）：

| 组别 | Invoke 中位延迟 | arena used（16384 配置） |
| --- | --- | --- |
| int8（esp-nn 开，默认） | 417.0 µs | 3068 B |
| int8（esp-nn 关） | 1708.5 µs | 1788 B |
| fp32 | 1535.0 µs | 3880 B |

**结论**：esp-nn 加速 4.10×（1708.5 ÷ 417.0）；关掉后 int8 反比 fp32 慢 1.11×（1708.5 ÷ 1535.0）——int8 相对 fp32 的 3.68× 延迟优势几乎全部来自 esp-nn（3.68 ≈ 4.10 ÷ 1.11）；没有 esp-nn 时 int8 只剩体积与 arena 优势。详见 [experiment/ESPNN](experiment/ESPNN/README.md)。

## 总结: 端侧推理的内存与延迟权衡原则
1. **Arena 留 10% headroom**：临界值靠实测（二分 AllocateTensors 成败），`arena_used_bytes()` 只当参考
2. **模型可放 PSRAM，Arena 优先留内部 SRAM**：权重放 PSRAM 延迟代价是百分之几、换等量内部 SRAM；arena 是高频读写区域，且本系列未测其放 PSRAM 的效果
3. **int8 是端侧默认选择**（ESP32-S3 上唯一被 esp-nn 优化覆盖的格式；fp16/fp8 无硬件与库支持）：体积省 71.8%、延迟快 3.68 倍、arena 小 21%，精度几乎不变
4. **延迟主要看算子库，不只看格式**：同一 int8 模型，esp-nn 定制内核与 TFLM 参考内核差出数倍；关掉 esp-nn 后 int8 甚至比 fp32 还慢（见实验 4）——选型或换平台先确认优化内核覆盖

## 工程与复现

- `mnist/`：MNIST 基准工程（ESP-IDF）+ 训练/量化脚本（`tools/train_mnist.py`），实验开关与步骤见 [mnist/README.md](mnist/README.md)
- `experiment/`：四组实验完整记录（README + result CSV）
- 模型产物与 build 不入库：clone 后用仓库根 `.venv` 跑训练脚本生成（见 mnist/README.md）
