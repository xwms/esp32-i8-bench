# 实验 1 — Tensor Arena 临界值搜索（MNIST）

原理：Tensor Arena 是 TFLite Micro 解释器的工作内存，存放中间激活值、临时缓冲和量化参数。太小 `AllocateTensors()` 会返回 `kTfLiteError`，但不会告诉你差多少。

## 为什么做这个实验

1. 内存分配是推理的**前提**，`AllocateTensors()` 失败，`Invoke()` 根本不会执行，所以必须先确认“最小可用 arena 是多少”，把内存基线定下来，为后续延迟测量、PSRAM 对比、量化做铺垫。
2. 理解 TFLite Micro 的 arena 是**静态分配、一次性划走**的模型。这个认知是理解后面“模型放 PSRAM、arena 留 SRAM”的前提。
3. 保守配置不是最优值：MNIST 工程初始 16KB 配置里实际只用到约 3KB（余量 81%）；不测就不知道能省多少。
4. 静态占用 ≠ 运行时峰值。`arena_used_bytes()` 是初始化后的静态占用，`Invoke()` 期间可能还有临时缓冲。必须同时检查 `AllocateTensors()` 和 `Invoke()` 两个返回值，才能确认一个配置真正可用。
5. 沉淀可复用方法：把“临界值实测 + 10% 余量”的流程在 MNIST 模型上跑通，实验 2/3 的 arena 配置直接用它。

## 实验目的

测出 MNIST 模型（int8，MLP 784-24-10）在 ESP32-S3 上对 tensor arena 的真实最小需求，并验证 `arena_used_bytes()` 与实际分配临界值之间的关系。

我们需要回答三个问题：

1. 初始 16KB 配置里，有多少是真正被模型用掉的，多少是浪费的？
2. `AllocateTensors()` 的失败边界在哪里？和 `arena_used_bytes()` 报的静态占用差多少？
3. `Invoke()` 期间有没有额外临时峰值，导致“分配成功但推理失败”？

## 前提知识

1. **arena** 是一块连续内存。
2. `AllocateTensors()`：TFLite Micro 解释器在推理前的一次内存规划与分配——把传给 MicroInterpreter 的那块 tensor_arena 切分给模型运行所需的各个张量（输入、输出、每层的中间激活张量）；然后根据每个张量的生命周期是否重叠做一次静态内存规划，把能复用的张量叠在同一块空间上。`arena_used_bytes()` 就是这个规划结果的总占用（实测发现它会随配置值微调，见数据分析）。
3. `Invoke()` 是执行一次模型推理：按模型计算图的顺序，把网络里每一层的算子算一遍，结果写进输出张量。也就是跑一次前向传播。（`Invoke()` 不分配内存，而是利用已经分配好的内存做计算）

## 实验过程

1. 工程自带插桩（`mnist/main/main.cc`），打印 `AllocateTensors` 状态、`arena_used_bytes()` 与 `Invoke` 耗时：

   ```cpp
   // mnist/main/main.cc
   // 81 ~ 89
   TfLiteStatus allocate_status = interpreter->AllocateTensors();
   if (allocate_status != kTfLiteOk) {
     MicroPrintf("AllocateTensors() failed");
     return;
   } else {
     MicroPrintf("AllocateTensors() OK");
   }
   MicroPrintf("Arena used: %d bytes (configured: %d bytes)",
               (int)interpreter->arena_used_bytes(), kTensorArenaSize);
   // 122 ~ 130
   int64_t invoke_start_us = esp_timer_get_time();
   TfLiteStatus invoke_status = interpreter->Invoke();
   int64_t invoke_elapsed_us = esp_timer_get_time() - invoke_start_us;
   if (invoke_status != kTfLiteOk) {
     MicroPrintf("Invoke failed");
     return;
   } else {
     MicroPrintf("Invoke OK, %d us", (int)invoke_elapsed_us);
   }
   ```

2. 依次减小 `kTensorArenaSize` 的配置值试探，直到 `AllocateTensors()` 失败：

   ```cpp
   // 源码第 25 行，原始值
   constexpr int kTensorArenaSize = 16 * 1024;
   ```

   原始值 16KB 的来历：模型是自己定义的（MLP 784-24-10，19090 参数，int8 权重 21984 B），写工程时还没测过 arena 需求，先取一个保守起点——按参数量级和激活规模预计只要几 KB；取 2 的幂 16KB 既保证两版模型（含 fp32）都够分配，也正好当二分搜索区间的上界（0～16384）。它只是实验前的初始值，不是结论。

3. 每次改完编译烧录并抓串口（`COMx` 换成本机串口）：

   ```powershell
   idf.py -p COMx flash monitor
   ```

4. 串口判定：出现 `AllocateTensors() OK` 记 OK 并记录 `Arena used`；出现 `AllocateTensors() failed`（随后崩溃重启）记 FAIL
5. 在 0～16384 之间用二分法逐点夹逼（先试 8192、4096，再 2048、2560、2816……），直到 OK 与 FAIL 只差 1 字节
6. 对临界值做完整验证：改成 3064 后 `Invoke OK`、预测正确
7. 测量条件：PSRAM 未开启（`CONFIG_SPIRAM` 关）、模型副本在内部 SRAM（`MODEL_IN_PSRAM 0`）、CPU 160MHz、flash 80MHz QIO；另在 PSRAM 开启 + 模型副本放 PSRAM 的配置下复测过同组探点，结果完全一致（PSRAM 不参与本实验，本表数字对两种配置都成立）

## 实验结果

原始数据：[result/TACVS-Results.csv](result/TACVS-Results.csv)（表中余量 =（配置 − used）/ 配置）

**关键结果**

| 项目 | 结果 |
| --- | --- |
| 初始 16KB 配置的 used / 余量 | 3068B / 81.27% |
| 实测最小可用（临界值） | **3064B**（3064 OK / 3063 FAIL） |
| 临界处 used | 3060B（= 配置 − 4） |
| 推荐配置 | 3.5KB（3584B，临界 + 10% 余量），比 16KB 省约 12.5KB |

<details>
<summary>全部 15 组试探数据（Arena 配置 / AllocateTensors / used / 余量 / 备注）</summary>

| Arena 配置 | AllocateTensors | used | 余量 | 备注 |
| --- | --- | --- | --- | --- |
| 16384B (16KB) | OK | 3068B | 81.27% | 基线 |
| 8192B (8KB) | OK | 3068B | 62.55% | |
| 4096B (4KB) | OK | 3068B | 25.10% | |
| 3072B (3KB) | OK | 3068B | 0.13% | |
| 3064B | OK | 3060B | 0.13% | 临界值，完整验证 Invoke OK |
| 3063B | FAIL | | | 循环重启 |
| 3062B | FAIL | | | 循环重启 |
| 3060B | FAIL | | | 循环重启 |
| 3056B | FAIL | | | 循环重启 |
| 3040B | FAIL | | | 循环重启 |
| 3008B | FAIL | | | 循环重启 |
| 2944B | FAIL | | | 循环重启 |
| 2816B | FAIL | | | 循环重启 |
| 2560B | FAIL | | | 循环重启 |
| 2048B | FAIL | | | 循环重启 |

</details>

## 数据分析

1. **初始配置过于保守**：16KB 的余量高达 81.27%，默认值浪费严重。
2. **`arena_used_bytes()` 会浮动且不等于临界值**：
   - 大配置（3072～16384）稳定报 3068B，但实测最小可用是 3064B，比 used 少 4B。
   - 紧贴临界的 3064B 处 used 报 3060B，恰好等于「配置值 − 4」。
   - 推测与分配器从 arena 两端（头部非持久区 + 尾部持久区）按 16 字节对齐切分有关（具体 −4 的机制未深究）；`arena_used_bytes()` 只能当参考，精确下限还得靠实测。
3. **硬边界拒绝**：3063B 及以下全部 FAIL、3064B 刚好 OK——没有“部分分配”或者降级行为。
   - TFLite Micro 的 arena 不是 malloc 那种按需分配的堆，而是一块连续内存池，在 `AllocateTensors()` 时一次性把模型需要的所有张量空间规划好、划走。它不会在 `Invoke()` 时再动态申请，也不会在空间不够时“少分配一点先跑着”。
4. **临时峰值被复用**：临界配置 3064B 下 `Invoke()` 仍然正常。
   - 配置 3064B 时 `AllocateTensors OK`、`Invoke OK`（`used = 3060B`，只剩 4B 余量），预测正确。如果 `Invoke()` 需要额外临时空间（比如某个算子要一块 scratch buffer），这里 `Invoke()` 就会失败；它成功了，说明临时缓冲被复用进了已分配区域。
5. **保留余量**：工程上不能卡着 3064 配——对齐会让实际需求在几字节范围内浮动，加上换模型、换配置都会变化，保留 10% 余量是合理做法（3064 × 1.10 ≈ 3370 → 512 对齐 3584B）。

## 实验总结

回扣实验目的的三个问题：

1. **16KB 里有多少被用掉、多少浪费？** 真正需要的只有 3064B，其余约 13.0 KB（81.3%）是浪费的（used 报 3068B，余量 81.27%）。
2. **失败边界在哪？和 `arena_used_bytes()` 差多少？** 边界在 3064B（3064 OK / 3063 及以下 FAIL）；大配置 used 报 3068B（比临界多 4B），紧贴临界时 used 报「配置 − 4」，只能当参考。
3. **`Invoke()` 期间有没有额外临时峰值？** 没有——临界配置 3064B 下 `AllocateTensors OK` 且 `Invoke OK`、预测正确（used=3060B，只剩 4B 余量），临时缓冲被复用进已分配区域。

实验 1 用二分搜索把 MNIST 模型的 arena 临界值锁定在 3064B，`arena_used_bytes()` 随配置浮动（配置−4 现象）、分配器是硬边界拒绝、`Invoke()` 临时峰值被规划器复用。工程上推荐 3.5KB（3584B）配置，比 16KB 初始配置省约 12.5KB 内部 SRAM。局限是结论只对该模型和当前配置成立。
