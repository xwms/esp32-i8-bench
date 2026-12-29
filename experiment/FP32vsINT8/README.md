# 实验 3 — fp32 vs int8（MNIST）

原理：同一 MNIST 模型（MLP 784→24→10）训出 fp32 原版、再做 full-integer int8 量化，两版任务/结构/数据完全相同，只差数值格式。比较维度：模型体积、arena、延迟、精度。

## 为什么做这个实验

1. 实验 1/2 只用了 int8 模型——量化究竟换来了什么、代价是什么，还没量化。
2. 本工程的 MNIST 模型是“同源训练 + 量化”的成对版本（`mnist/tools/train_mnist.py` 一次产出 fp32 / int8 两版），对比变量干净。
3. 精度损失要用数据说话：PC 端 10k 测试集 + 板载 20 张测试图。
4. 为“int8 是端侧默认选择”这条经验结论提供自测数据。

## 实验目的

测出同一 MNIST 模型 fp32 与 int8 两版在 ESP32-S3 上的体积 / arena / 延迟 / 准确率差异，量化“省资源 vs 精度”的权衡。

要回答三个问题：

1. int8 相比 fp32 省了多少模型体积和 arena？
2. 延迟差多少倍？精度损失多少？
3. 端侧默认该用哪一个？

## 控制变量

| 组别 | 模型格式 | 模型大小 | 模型位置 | Arena 位置 | 测量 |
| --- | --- | --- | --- | --- | --- |
| fp32 组 | fp32（`model_fp32`） | 78084 B | PSRAM | 内部 SRAM | 延迟 / arena / 准确率 |
| int8 组 | int8（`model_int8`） | 21984 B | PSRAM | 内部 SRAM | 同上 |

> 除 `USE_FP32_MODEL` 开关外两组代码完全一致：模型都拷到 PSRAM（`MODEL_IN_PSRAM 1`，实验 2 实验组配置）。arena 两组同用 16384B（工程初始默认配置）：实验 1 推荐的 3584B 放不下 fp32（临界 3880B），必须在两者共同可用的值里选；arena 大小不改变 `Invoke()` 计算路径，也不影响延迟对比（佐证：int8 + PSRAM 在 arena 3584 下中位 413.5 µs、16384 下 417.0 µs，差别在抖动内）。

## 前提动作

1. 模型：`mnist/tools/train_mnist.py` 产出同源两版（详见 `mnist/README.md`）——`mnist_fp32.tflite` 原始训练结果；`mnist_int8.tflite` full-integer 量化（权重/激活 int8，输入输出也是 int8，scale=1/255、zp=-128）
2. 切换开关（`mnist/main/main.cc` 顶部）：`#define USE_FP32_MODEL`（0 = int8，1 = fp32）；两组都要求 `#define MODEL_IN_PSRAM 1`（模型副本都拷到 PSRAM）
3. 输入/输出适配已内置：fp32 模型喂 `像素/255.0` 的 float；int8 模型按输入量化参数（scale=1/255, zp=-128）量化成 int8；输出取 argmax
4. arena：`kTensorArenaSize = 16384`（两组同配置；不能沿用实验 1 推荐的 3584B——fp32 临界 3880B，放不下）
5. 准确率来源：板载 20 张测试图（每数字 2 张，`Pass done: x/20 correct`）；10k 测试集（PC 端 `train_mnist.py` 用 TFLite Interpreter 评测）

## 实验过程

1. **int8 组**：`USE_FP32_MODEL 0`、`MODEL_IN_PSRAM 1`，编译烧录（`COMx` 换成本机串口）：

   ```powershell
   idf.py -p COMx flash monitor
   ```

2. **fp32 组**：`USE_FP32_MODEL 1`、`MODEL_IN_PSRAM 1`，编译烧录
3. **采样**：每组复位抓串口，连续采集 20 次 `Invoke OK, x us` + 一轮 `Pass done`
4. **统计**：逐次延迟排序后算中位数、Q1/Q3（线性插值）与 IQR
5. **模型大小**：`.tflite` 文件大小 + ELF 符号表（`xtensa-esp32s3-elf-nm -S build/mnist.elf | Select-String g_model`）
6. **arena 临界值**：用实验 1 的二分法分别对两版测（int8 见实验 1；fp32 同样在 0～16384 间二分）
7. **控制条件**：同板、模型都放 PSRAM、arena 16384B、PSRAM 80MHz OCT、CPU 160MHz

## 实验结果

原始数据：[result/FP32vsINT8-Results.csv](result/FP32vsINT8-Results.csv)，汇总：[result/FP32vsINT8-Summary.csv](result/FP32vsINT8-Summary.csv)

**格式对比**

| 指标 | fp32 | int8 | 对比 |
| --- | --- | --- | --- |
| 模型大小 | 78084 B（约 76.3 KB） | 21984 B（约 21.5 KB） | int8 省 71.8%（fp32 的 3.55×） |
| arena used（16384 配置） | 3880 B | 3068 B | int8 少 812 B（−20.9%） |
| arena 临界值 | 3880 B（3880 OK / 3879 FAIL） | 3064 B（3064 OK / 3063 FAIL） | int8 少 816 B（−21.0%） |
| 临界处 used | 3872 B（配置 − 8） | 3060 B（配置 − 4） | — |
| Invoke 中位延迟 | **1535.0 µs** | **417.0 µs** | fp32 是 int8 的 3.68 倍 |
| Q1–Q3 / IQR | 1534.0–1537.25 / 3.25 µs | 411.0–424.75 / 13.75 µs | — |
| 板载 20 图准确率 | 19/20 | 19/20 | 持平 |
| 10k 测试集准确率 | 95.40% | 95.38% | int8 低 0.02 个百分点 |

**模型文件与符号**

- fp32：`mnist_fp32.tflite` 78084 B；ELF 符号 `g_model_fp32` size `0x13104` = 78084
- int8：`mnist_int8.tflite` 21984 B；ELF 符号 `g_model_int8` size `0x55e0` = 21984

<details>
<summary>逐次延迟（µs，20 次 × 两组）</summary>

| 序号 | fp32 | int8 |
| --- | --- | --- |
| 1 | 1797 | 653 |
| 2 | 1545 | 414 |
| 3 | 1545 | 433 |
| 4 | 1534 | 402 |
| 5 | 1535 | 423 |
| 6 | 1535 | 405 |
| 7 | 1541 | 420 |
| 8 | 1534 | 398 |
| 9 | 1536 | 412 |
| 10 | 1541 | 413 |
| 11 | 1535 | 424 |
| 12 | 1534 | 411 |
| 13 | 1535 | 429 |
| 14 | 1534 | 422 |
| 15 | 1535 | 421 |
| 16 | 1534 | 401 |
| 17 | 1535 | 430 |
| 18 | 1534 | 411 |
| 19 | 1535 | 427 |
| 20 | 1534 | 411 |

</details>

## 数据分析

1. **体积**：int8 只有 fp32 的 28%（省 71.8%）——权重从 4 字节压到 1 字节。
2. **arena**：fp32 3880B vs int8 3068B（+26.5%）——激活是 float（输入 784×4=3136B）所以 fp32 arena 更大；MLP 中间激活小，差距只有 812B。
3. **延迟**：fp32 中位 1535 µs vs int8 417 µs，**fp32 是 int8 的 3.68 倍慢**——float 算子走参考实现（吃不到 esp-nn 的 int8 SIMD 优化），加上权重 3.55×。其中 esp-nn 的贡献已在[实验 4](../ESPNN/README.md)里拆开测：esp-nn 4.10×，关掉后 int8 反比 fp32 慢 1.11×（3.68 ≈ 4.10 ÷ 1.11）。
4. **精度**：10k 测试集 95.40% vs 95.38%（−0.02pp）、板载 20 图 19/20 持平——这个 MLP 上量化几乎无损失。
5. **权衡**：int8 在体积/延迟/arena 全面占优、精度基本不掉 → 端侧默认 int8；fp32 只在量化损失明显或需要调试对照时用。
6. **为什么只比了 fp32 / int8**：在 ESP32-S3 + esp-tflite-micro 上，被硬件指令和 esp-nn 优化覆盖的数值格式只有 int8（esp-nn 只做 int8 SIMD），fp32 是参考实现档；fp16 在本芯片无硬件支持、TFLM 也不支持 fp16 计算（TFLite 的 float16 只是权重存储压缩，算还是 fp32），fp8 连张量类型都没有——两者都不在候选之列，所以“int8 是端侧默认选择”限定在这条平台栈上成立。

## 实验总结

回扣实验目的的三个问题：

1. **int8 省了多少体积和 arena？** 模型 78084 → 21984 B（−71.8%）；arena 临界 3880 → 3064 B（−21.0%）。
2. **延迟差多少倍？精度损失多少？** 中位 1535.0 → 417.0 µs（int8 快 3.68 倍）；10k 准确率 95.40% → 95.38%（−0.02pp），板载 20 图 19/20 持平。
3. **端侧默认该用哪一个？** 在 ESP32-S3 + esp-tflite-micro 上（esp-nn 只优化 int8，fp16/fp8 无硬件与库支持不在候选），默认 int8——本模型上量化几乎无损，体积/延迟/arena 全面占优；fp32 仅作量化损失大时的备选/调试用。

实验 3 测得：同一 MNIST MLP 模型上，int8 相对 fp32 模型体积省 71.8%、arena 临界省 21.0%、Invoke 中位延迟快 3.68 倍，精度几乎不变（−0.02pp）。局限：只测了这一模型/结构（换模型量化损失与加速比会变）；只比较了本平台可用的 fp32/int8 两种格式（fp16/fp8 无硬件与库支持，不在候选）。

> 口径：中位数 = 排序中间两数均值；Q1/Q3 为线性插值法；IQR = Q3 − Q1。准确率为 10k 测试集（PC、TFLite Interpreter）与板载 20 图（每数字 2 张）两套。
