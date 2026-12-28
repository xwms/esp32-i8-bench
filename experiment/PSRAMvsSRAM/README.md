# 实验 2 — 模型放 PSRAM vs 内部 SRAM（MNIST）

## 为什么做这个实验

1. **实验 1 只解决了“arena 要多大”，没解决“内存怎么分层用”**：实验 1 定出 arena 最小 3064B、推荐 3.5KB，但 ESP32-S3 的内存不止 arena 一块——内部 SRAM 512KB、PSRAM 8MB。模型权重 21984 B 默认放在 flash DROM、运行时读；`heap_caps_malloc` 可以把它拷到内部 SRAM 或 PSRAM。实验 1 没碰这个维度，实验 2 补上。
2. **内部 SRAM 是稀缺资源，PSRAM 是富余资源**：板子上的 8MB PSRAM 几乎闲置，内部 SRAM 却要同时装 arena、堆、栈。把 21984 B 权重挪到 PSRAM，能释放约 21.5 KB 内部 SRAM（含堆开销）；不测就不知道代价是百分之几还是几倍。
3. **权重访问和 arena 访问的性质不同，必须分开测**：arena 存中间激活值，算子计算时高频读写；权重主要是顺序读取，两者放 PSRAM 的惩罚可能差很多。实验 2 只动权重、固定 arena 在内部 SRAM，就是把变量隔离，测“权重走慢速存储”的纯代价；混在一起测，结论没法归因。
4. **为端侧部署的存储层次决策提供数据**：实际部署时会被问“模型放哪、arena 放哪、为什么”。同时和 micro_speech 版实验 2 的结论（+6.17%）对照，看 PSRAM 惩罚是否随模型结构变化。

## 实验目的

测出把 MNIST 模型权重从内部 SRAM 移到 PSRAM 后，`Invoke()` 延迟增加多少、内部 SRAM 释放多少，量化“省 SRAM vs 增延迟”的权衡。

要回答三个问题：

1. 模型权重走 PSRAM，延迟代价是百分之几、还是几倍？
2. 释放出来的内部 SRAM 有多少，值不值得？
3. 在什么场景下应该选 PSRAM、什么场景下应该留 SRAM？

## 控制变量

| 组别 | 模型位置 | Arena 位置 | 测量 |
| --- | --- | --- | --- |
| 基线 | 内部 SRAM | 内部 SRAM（3.5KB） | 延迟基线 |
| 实验组 | PSRAM | 内部 SRAM（3.5KB） | 延迟变化 + SRAM 释放量 |

> Tips：本实验固定 arena 在内部 SRAM、只移动模型权重，测得延迟 +2.35%。arena 位置的影响未在本实验测量；但 arena 存放每层中间激活与临时缓冲，每次 Invoke 都要读写、属高频访问区域（实验 1 已确认它是静态规划的一次性内存），工程上应优先留在内部 SRAM。

## 前提动作

mnist 工程已内置本实验需要的全部配置（详见 `mnist/README.md`）：

1. PSRAM：`sdkconfig.defaults` 已含 OCT 80MHz 配置，首次构建自动生成 `sdkconfig`；boot 段应出现 `esp_psram: Found 8MB PSRAM device` 等行
2. 模型拷贝开关：`mnist/main/main.cc` 顶部 `#define MODEL_IN_PSRAM`（0 = 拷到内部 SRAM，1 = 拷到 PSRAM）
3. arena 固定：`constexpr int kTensorArenaSize = 3584;`（3.5KB，实验 1 的推荐配置）
4. Invoke 计时与堆打印：`Invoke OK, %d us`、`SRAM free before/after model`、`model @ %p` 已内置

## 实验过程

1. **基线组**：`MODEL_IN_PSRAM 0`（模型放内部 SRAM）、`kTensorArenaSize = 3584`
2. **实验组**：`MODEL_IN_PSRAM 1`（模型放 PSRAM）
3. **编译烧录**：两组各自改完后烧录（`COMx` 换成本机串口）：

   ```powershell
   idf.py -p COMx flash
   ```

4. **采样**：每组烧录后复位板子抓串口，连续采集 20 次 `Invoke OK, x us`
   - 板端循环喂 20 张内置 MNIST 测试图（每 500ms 一张、每张 1 次 Invoke），无需麦克风/外部输入
5. **统计**：逐次延迟排序后算中位数、Q1/Q3（线性插值）与 IQR
6. **内存数据**：
   - `model @ %p`：确认模型内存落点（内部 SRAM `0x3fc…` / PSRAM `0x3c04…`）
   - `SRAM free before/after model`：两行相减得模型占 SRAM
   - 模型数组大小：从 ELF 符号表查
7. **控制条件**：两组 arena 均固定 3584B（内部 SRAM）、同一块板、PSRAM 80MHz OCT、CPU 160MHz；两组 alloc 前 SRAM free 同为 372931，确认对照成立

## 实验结果

原始数据：[result/PSRAMvsSRAM-Results.csv](result/PSRAMvsSRAM-Results.csv)，汇总：[result/PSRAMvsSRAM-Summary.csv](result/PSRAMvsSRAM-Summary.csv)

**延迟统计（µs，每组 20 次 Invoke）**

| 组别 | 模型位置 | min–max | 中位数 | Q1–Q3 | IQR |
| --- | --- | --- | --- | --- | --- |
| 基线 | 内部 SRAM（model @ 0x3fca31c0） | 394–541 | 404.0 | 395.0–410.0 | 15.0 |
| 实验组 | PSRAM（model @ 0x3c040998） | 392–656 | 413.5 | 403.0–427.75 | 24.75 |

**内存占用**

| 组别 | SRAM free 前 (B) | SRAM free 后 (B) | 模型占 SRAM (B) | 内部 SRAM 释放量 |
| --- | --- | --- | --- | --- |
| 基线 | 372931 | 350911 | 22020 | — |
| 实验组 | 372931 | 372931 | 0 | 22020 B（21.5 KB） |

**模型与 arena**

- 模型数组大小：`g_model_int8` = 21984 B（size 0x55e0；与 `g_model_int8_len`、`models/mnist_int8.tflite` 一致），由编译产物符号表查得：

  ```powershell
  xtensa-esp32s3-elf-nm -S build/mnist.elf | Select-String g_model_int8
  3c02eb10 000055e0 D g_model_int8
  ```

- 两组 arena 均为配置 3584B（3.5KB，内部 SRAM）：`AllocateTensors OK`、`used=3068B`

<details>
<summary>逐次延迟（µs，20 次 × 两组）</summary>

| 序号 | 基线 SRAM | 实验组 PSRAM |
| --- | --- | --- |
| 1 | 541 | 656 |
| 2 | 403 | 408 |
| 3 | 418 | 438 |
| 4 | 395 | 399 |
| 5 | 405 | 426 |
| 6 | 398 | 401 |
| 7 | 411 | 424 |
| 8 | 395 | 395 |
| 9 | 410 | 412 |
| 10 | 400 | 409 |
| 11 | 409 | 427 |
| 12 | 394 | 404 |
| 13 | 410 | 432 |
| 14 | 394 | 415 |
| 15 | 409 | 423 |
| 16 | 394 | 392 |
| 17 | 411 | 437 |
| 18 | 395 | 403 |
| 19 | 406 | 430 |
| 20 | 399 | 403 |

</details>

## 数据分析

1. **延迟代价**：模型权重改走 PSRAM 后，中位延迟 404.0 → 413.5 µs，**+9.5 µs（+2.35%）**；去掉首次冷启动后稳态对比 401.5 → 410.5（+2.24%）一致。
   - 注意：绝对差值（~10 µs）与抖动（IQR 15.0 / 24.75 µs）同量级，信噪比弱于 micro_speech 实验（+271 µs / +6.17%，基数 4.4ms）；本模型 Invoke 只有 ~0.4ms，百分比更低、抖动相对更大。
2. **内存收益**：内部 SRAM 占用 22020 B → 0，**释放 21.5 KB**（21984 B 模型 + 36 B 堆开销）。
3. **权衡**：+2.35% 延迟换 21.5 KB 内部 SRAM——SRAM 紧张（要开缓冲/多模型共存）时值得，延迟敏感则留内部 SRAM。注：本实验只移动了模型权重，arena 固定在内部 SRAM，arena 放 PSRAM 的影响未测，结论不外推到 arena。
4. **与 micro_speech 版对比**：同为“小幅百分比”，但 +6.17% vs +2.35% 差了一倍多——PSRAM 惩罚占比随模型结构与延迟基数变化，不能跨模型直接套用。

## 实验总结

回扣实验目的的三个问题：

1. **延迟代价是百分之几、还是几倍？** 百分之几——Invoke 中位延迟 +9.5 µs（+2.35%）；但差值（~10 µs）与抖动（IQR 15/24.75 µs）同量级，信噪比弱于 micro_speech 实验。
2. **释放出来的内部 SRAM 有多少，值不值得？** 22020 B（21.5 KB）；如果这 21.5 KB 能换来缓冲或多一个模型，就值；延迟敏感且 SRAM 有余量时不值得。
3. **什么场景选 PSRAM、什么场景留 SRAM？** 内部 SRAM 紧张时把模型权重挪 PSRAM，延迟敏感或 SRAM 宽裕时留内部 SRAM；arena 无论哪种场景都留内部 SRAM（本实验未测 arena 放 PSRAM）。

实验 2 测得：模型放 PSRAM 相对内部 SRAM，Invoke 中位延迟 +9.5 µs（+2.35%），内部 SRAM 释放 22020 B（21.5 KB）。局限：只测了 MNIST（21984 B 模型）、PSRAM 80MHz OCT、20 张测试图轮换各 20 次，换模型/频率/缓存条件数值会变；延迟基数小导致差值接近抖动。

> 口径：中位数 = 排序中间两数均值；Q1/Q3 为线性插值法；IQR = Q3 − Q1。
