# 实验 4 — esp-nn 开启 vs 关闭（int8 的加速从哪来）

## 为什么做这个实验

1. 实验 3 的“int8 比 fp32 快 3.68 倍”是**数值格式 + esp-nn 的 int8 SIMD 加速**混在一起的结果，两者各占多少没拆开。
2. esp-nn 在 esp-tflite-micro 里默认开启（`ESP_TFLITE_MICRO_USE_ESP_NN` default y），它单独贡献了多少没有数字。
3. 把 **int8（esp-nn 开）、int8（esp-nn 关）、fp32** 三组放进同一会话连测，直接对比就能把“格式收益”和“库收益”拆开——顺带回答“没有 esp-nn 时选 int8 还快吗”。

## 实验目的

同一会话三组连测（各 20 次 Invoke），拆开“数值格式”与“算子库”各自的贡献。

要回答三个问题：

1. esp-nn 开/关，延迟各是多少？加速比几倍？
2. 关掉 esp-nn 后，int8 还比 fp32 快吗？
3. 对“int8 是端侧默认选择”的结论有什么影响？

## 控制变量

| 组别 | 模型格式 | 内核实现 | 关键开关（main.cc / sdkconfig） |
| --- | --- | --- | --- |
| int8（esp-nn 开） | int8 | esp-nn 优化内核 | `USE_FP32_MODEL 0`；`CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=y`（默认） |
| int8（esp-nn 关） | int8 | TFLM 参考内核（纯 C 实现） | `USE_FP32_MODEL 0`；`CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN` 关 |
| fp32 | fp32 | TFLM 参考实现（fp32 无 esp-nn 内核） | `USE_FP32_MODEL 1`；esp-nn 开关对 fp32 无影响 |

> 其余完全一致：模型副本放 PSRAM（`MODEL_IN_PSRAM 1`）、`kTensorArenaSize = 16384`、PSRAM 80MHz OCT、CPU 160MHz——除 fp32 组的 `USE_FP32_MODEL 1` 外全是仓库默认值。“esp-nn 关”= 关掉 `ESP_TFLITE_MICRO_USE_ESP_NN` 后回退到 TFLM 自带的参考内核（reference kernels，可移植的纯 C 实现，无 SIMD/硬件优化）。

## 前提动作

1. 切换开关：`USE_FP32_MODEL` 在 `mnist/main/main.cc` 顶部；`CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN` 在 menuconfig → **Component config → ESP TFLite-Micro → `Use ESP-NN optimized kernels`**（或直接改 `mnist/sdkconfig` 对应行）
2. 改完重新 build（esp-tflite-micro 组件会重编）
3. 注意：关闭后 `esp_nn_*` 符号仍在固件里（per-kernel profiling 符号保留），不能拿 nm 判开关——以 sdkconfig 那行为准

## 实验过程

1. **int8（esp-nn 开）**：仓库默认配置，编译烧录（`COMx` 换成本机串口）：

   ```powershell
   idf.py -p COMx flash monitor
   ```

2. **int8（esp-nn 关）**：关 `CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN`，重新编译烧录
3. **fp32**：esp-nn 开关改回开，`USE_FP32_MODEL 1`，重新编译烧录
4. **采样**：三组同一次会话连测；每组复位抓串口，连续采集 20 次 `Invoke OK, x us` + 一轮 `Pass done`
5. **统计**：逐次延迟排序后算中位数、Q1/Q3（线性插值）与 IQR；各倍率用三组中位数相除
6. **控制条件**：同板、模型放 PSRAM、arena 16384B、PSRAM 80MHz OCT、CPU 160MHz

## 实验结果

原始数据：[result/ESPNN-Results.csv](result/ESPNN-Results.csv)，汇总：[result/ESPNN-Summary.csv](result/ESPNN-Summary.csv)

**延迟统计（µs，每组 20 次 Invoke，同一会话连测）**

| 组别 | 模型 / 内核 | min–max | 中位数 | Q1–Q3 | IQR |
| --- | --- | --- | --- | --- | --- |
| int8（esp-nn 开） | int8 / esp-nn 优化内核 | 399–655 | **417.0** | 411.0–424.75 | 13.75 |
| int8（esp-nn 关） | int8 / TFLM 参考内核 | 1694–1884 | **1708.5** | 1703.25–1712.5 | 9.25 |
| fp32 | fp32 / TFLM 参考实现 | 1534–1797 | **1535.0** | 1535.0–1537.25 | 2.25 |

**倍率**

| 对比 | 算式 | 倍率 |
| --- | --- | --- |
| int8（esp-nn 开）比 fp32 快 | 1535.0 ÷ 417.0 | **3.68×** |
| esp-nn 加速（关 ÷ 开） | 1708.5 ÷ 417.0 | **4.10×** |
| int8（esp-nn 关）比 fp32 慢 | 1708.5 ÷ 1535.0 | **1.11×** |

**其它观测**

| 项目 | int8（esp-nn 开） | int8（esp-nn 关） | fp32 |
| --- | --- | --- | --- |
| arena used（16384 配置） | 3068 B | 1788 B | 3880 B |
| 板载 20 图准确率 | 19/20 | 19/20 | 19/20 |

<details>
<summary>逐次延迟（µs，20 次 × 三组）</summary>

| 序号 | int8（esp-nn 开） | int8（esp-nn 关） | fp32 |
| --- | --- | --- | --- |
| 1 | 655 | 1884 | 1797 |
| 2 | 414 | 1712 | 1545 |
| 3 | 433 | 1718 | 1546 |
| 4 | 402 | 1710 | 1534 |
| 5 | 423 | 1694 | 1535 |
| 6 | 406 | 1706 | 1535 |
| 7 | 420 | 1710 | 1541 |
| 8 | 399 | 1694 | 1534 |
| 9 | 412 | 1706 | 1536 |
| 10 | 413 | 1701 | 1541 |
| 11 | 424 | 1710 | 1535 |
| 12 | 411 | 1704 | 1535 |
| 13 | 429 | 1711 | 1535 |
| 14 | 422 | 1714 | 1535 |
| 15 | 421 | 1701 | 1535 |
| 16 | 401 | 1696 | 1535 |
| 17 | 430 | 1723 | 1535 |
| 18 | 411 | 1707 | 1535 |
| 19 | 427 | 1715 | 1535 |
| 20 | 411 | 1707 | 1535 |

</details>

## 数据分析

1. **esp-nn 贡献 4.10×**：同一 int8 模型只换内核实现，中位 417.0 → 1708.5 µs。
2. **int8 的速度优势不是格式自带的**：esp-nn 关掉后 int8（1708.5 µs）反而比 fp32（1535.0 µs）慢 1.11×——TFLM 的 int8 参考内核是通用 C 循环，没有速度红利。三个倍率自洽：3.68 ≈ 4.10 ÷ 1.11，**实验 3 的 3.68× 几乎全部来自 esp-nn**。
3. **arena used**：esp-nn 关掉后 3068 → 1788 B（少 1280 B）——esp-nn 优化内核在内存规划里要更多临时/scratch 空间；fp32 为 3880 B。省下的是内存，还回去的是 4 倍延迟。
4. **bit-exact 旁证**：三组板载 20 图准确率同为 19/20（源码注释亦写明 esp-nn 与参考实现 bit-exact）。
5. **对结论的影响**：“int8 是端侧默认选择”的**延迟优势依赖 esp-nn**（ESP32-S3 上它默认开启，所以成立）；没有 esp-nn 的平台或关掉它的配置下，int8 相对 fp32 不再有速度优势（还略慢），收益只剩体积（−71.8%）和 arena（−21%）。

## 实验总结

回扣实验目的的三个问题：

1. **开/关延迟与加速比？** 417.0 → 1708.5 µs，esp-nn 加速 **4.10×**。
2. **关掉后 int8 还比 fp32 快吗？** 不——1708.5 µs 比 fp32 的 1535.0 µs 还慢 1.11×；实验 3 的 3.68× 优势 = esp-nn 的 4.10× ÷ int8（esp-nn 关）的 1.11× 劣势。
3. **对“int8 默认”结论的影响？** 延迟优势依赖 esp-nn（S3 默认开启）；无 esp-nn 时 int8 仍靠体积（−71.8%）和 arena（−21%）占优，速度上不再领先。

实验 4 测得（同一会话三组连测）：esp-nn 把 int8 推理加速 4.10×（1708.5 → 417.0 µs）；关掉后 int8（1708.5 µs）比 fp32（1535.0 µs）还慢 1.11×，int8 的延迟优势几乎全部来自 esp-nn；esp-nn 开时 arena used 多 1280 B（临时缓冲）。局限：只测了这一模型/配置；“esp-nn 关”组用的是 TFLM 通用 C 内核，不代表其它平台 int8 实现水平。

> 口径：中位数 = 排序中间两数均值；Q1/Q3 为线性插值法；IQR = Q3 − Q1。
