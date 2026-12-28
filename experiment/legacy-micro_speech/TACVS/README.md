# 实验 1 — Tensor Arena 临界值搜索

原理：Tensor Arena 是 TFLite Micro 解释器的工作内存，存放中间激活值、临时缓冲和量化参数。太小 `AllocateTensors()` 会返回 `kTfLiteError`，但不会告诉你差多少。

## 为什么做这个实验

1. 内存分配是推理的**前提**，`AllocateTensors()` 失败，`Invoke()` 根本不会执行，所以必须先确认“最小可用 arena 是多少”，把内存基线定下来，为后续延迟测量、PSRAM 对比、量化做铺垫。
2. 理解 TFLite Micro 的 arena 是**静态分配、一次性划走**的模型。这个认知是理解后面“模型放 PSRAM、arena 留 SRAM”的前提。
3. 默认配置是保守值，不是最优值。`micro_speech` 示例的 30KB 是作者预留的保守值。内部 SRAM 是稀缺资源，浪费意味着少开一个音频缓冲、少做一层双缓冲流水线。不测就不知道能省多少。
4. 静态占用 ≠ 运行时峰值。`arena_used_bytes()` 是初始化后的静态占用，`Invoke()` 期间可能还有临时缓冲。必须同时检查 `AllocateTensors()` 和 `Invoke()` 两个返回值，才能确认一个配置真正可用。

## 实验目的

测出 `micro_speech` 模型在 ESP32-S3 上对 tensor arena 的真实最小需求，并验证 `arena_used_bytes()` 与实际分配临界值之间的关系。

我们需要回答三个问题：

1. 默认 30KB 配置里，有多少是真正被模型用掉的，多少是浪费的？
2. `AllocateTensors()` 的失败边界在哪里？和 `arena_used_bytes()` 报的静态占用差多少？
3. `Invoke()` 期间有没有额外临时峰值，导致“分配成功但推理失败”？

## 前提知识

1. **arena** 是一块连续内存。
2. `AllocateTensors()`：TFLite Micro 解释器在推理前的一次内存规划与分配——把传给 MicroInterpreter 的那块 tensor_arena 切分给模型运行所需的各个张量（输入、输出、每层的中间激活张量，如 `softmax` 的中间结果）；然后根据每个张量的生命周期是否重叠做一次静态内存规划，把能复用的张量叠在同一块空间上。`arena_used_bytes()` 就是这个规划结果的总占用（实测发现它会随配置值微调，见数据分析）。
3. `Invoke()` 是执行一次模型推理：按模型计算图的顺序，把网络里每一层的算子算一遍，结果写进输出张量。也就是跑一次前向传播。（`Invoke()` 不分配内存，而是利用已经分配好的内存做计算）

## 实验过程

1. 修改源代码，打印 `AllocateTensors` 与 `Invoke` 的状态以及 `arena_used_bytes()`：

   ```cpp
   // micro_speech/main/main_functions.cc
   // 94 ~ 101
   if (allocate_status != kTfLiteOk) {
       MicroPrintf("AllocateTensors() failed");
       return;
   } else {
       MicroPrintf("AllocateTensors() OK");
   }
   MicroPrintf("Arena used: %d bytes (configured: %d bytes)",
               interpreter->arena_used_bytes(), kTensorArenaSize);
   // 152 ~ 157
   if (invoke_status != kTfLiteOk) {
       MicroPrintf( "Invoke failed");
       return;
   } else {
       MicroPrintf("Invoke OK");
   }
   ```

2. 依次减小 `kTensorArenaSize` 的配置值试探，直到 `AllocateTensors()` 失败：

   ```cpp
   // 源码第 48 行，原始值
   constexpr int kTensorArenaSize = 30 * 1024;
   ```

3. 每次改完编译烧录并抓串口（`COMx` 换成本机串口）：

   ```powershell
   idf.py -p COMx flash
   ```

4. 记录每次的 Arena 配置、AllocateTensors、Invoke、识别结果，整理成表格分析
   - 无麦克风，`feature_provider.cc` 的测试音频分支循环内置 yes/no/noise/silence 四段 wav，每 500ms 轮换一轮、每轮 1 次 Invoke，表中的识别结果由此产生
5. 递减到 12032B（FAIL）后，在 12032～12059 之间用二分法补测（12045、12048、12050、12051 均 FAIL，12052 OK），把边界收敛到 1 字节精度
6. 测量条件：PSRAM 未开启（`CONFIG_SPIRAM` 关，到实验 2 才开启）、CPU 160MHz、flash 80MHz QIO——本表数字均在该配置下测得

## 实验结果

原始数据：[result/TACVS-Results.csv](result/TACVS-Results.csv)（表中余量 =（配置 − used）/ 配置）

**关键结果**

| 项目 | 结果 |
| --- | --- |
| 基线 30KB 的 used / 余量 | 12060B / 60.74% |
| 实测最小可用（临界值） | **12052B**（12052 OK / 12051 FAIL） |
| 临界处 used | 12048B（紧贴临界区间 used = 配置 − 4） |
| 推荐配置 | 13KB（13312B，临界 + 10% 余量），省约 17KB |

<details>
<summary>全部 21 组试探数据（Arena 配置 / AllocateTensors / Invoke / 识别结果 / 备注）</summary>

| Arena 配置 | AllocateTensors | Invoke | 识别结果 | 备注 |
| --- | --- | --- | --- | --- |
| 30720B (30KB) | OK | OK | yes = 1.00，no = 0.96，正常 | 基线，used=12060B，余量 60.74% |
| 28672B (28KB) | OK | OK | yes = 1.00，no = 0.96，正常 | used=12060B，余量 57.94% |
| 26624B (26KB) | OK | OK | yes = 1.00，no = 0.96，正常 | used=12060B，余量 54.70% |
| 24576B (24KB) | OK | OK | yes = 1.00，no = 0.96，正常 | used=12060B，余量 50.93% |
| 22528B (22KB) | OK | OK | yes = 1.00，no = 0.96，正常 | used=12060B，余量 46.47% |
| 20480B (20KB) | OK | OK | yes = 1.00，no = 0.96，正常 | used=12060B，余量 41.11% |
| 18432B (18KB) | OK | OK | yes = 1.00，no = 0.96，正常 | used=12060B，余量 34.57% |
| 16384B (16KB) | OK | OK | yes = 1.00，no = 0.96，正常 | used=12060B，余量 26.39% |
| 14336B (14KB) | OK | OK | yes = 1.00，no = 0.96，正常 | used=12060B，余量 15.88% |
| 13312B (13KB) | OK | OK | yes = 1.00，no = 0.96，正常 | used=12060B，余量 9.41% |
| 12288B (12KB) | OK | OK | yes = 1.00，no = 0.96，正常 | used=12060B，余量 1.86% |
| 12160B | OK | OK | yes = 1.00，no = 0.96，正常 | used=12060B，余量 0.82% |
| 12096B | OK | OK | yes = 1.00，no = 0.96，正常 | used=12060B，余量 0.30% |
| 12060B | OK | OK | yes = 1.00，no = 0.96，正常 | used=12056B，余量 0.03% |
| 12059B | OK | OK | yes = 1.00，no = 0.96，正常 | used=12055B，余量 0.03% |
| 12052B | OK | OK | yes = 1.00，no = 0.96，正常 | 临界值，used=12048B，余量 0.03% |
| 12051B | FAIL | | | 循环重启 |
| 12050B | FAIL | | | 循环重启 |
| 12048B | FAIL | | | 循环重启 |
| 12045B | FAIL | | | 循环重启 |
| 12032B | FAIL | | | 循环重启 |

</details>

## 数据分析

1. **默认配置过于保守**：30KB 的余量高达 60.74%，默认值浪费严重。
2. **`arena_used_bytes()` 会浮动且不等于临界值**：
   - 30KB 基线报 12060B，但实测最小可用配置是 12052B（12052 OK / 12051 FAIL），比基线 used 少 8B。
   - 紧贴临界的区间里，used 恰好等于「配置值 − 4」（12052→12048、12059→12055、12060→12056）；往上配置（12096 及以上实测点）则稳定报 12060B。
   - 推测与分配器从 arena 两端（头部非持久区 + 尾部持久区）按 16 字节对齐切分有关，配置大小变化会改变对齐填充量（具体 −4 的机制未深究）；所以 `arena_used_bytes()` 只能当参考，精确下限还得靠实测。
3. **硬边界拒绝**：12051 及以下全部 FAIL、12052 刚好 OK——没有“部分分配”或者降级行为。
   - TFLite Micro 的 arena 不是 malloc 那种按需分配的堆，而是一块连续内存池，在 `AllocateTensors()` 时一次性把模型需要的所有张量空间规划好、划走。它不会在 `Invoke()` 时再动态申请，也不会在空间不够时“少分配一点先跑着”。
4. **临时峰值被复用**：临界配置 12052B 下 `Invoke()` 仍然正常。
   - 配置 12052B 时 `AllocateTensors OK`、`Invoke OK`（`used = 12048B`，只剩 4B 余量）。如果 `Invoke()` 需要额外临时空间（比如某个算子要一块 scratch buffer），这里 `Invoke()` 就会失败。但它成功了，说明这个模型在 `Invoke()` 期间没有超出静态规划的空间需求，临时缓冲被复用进了已分配的区域。
5. **保留余量**：工程上不能卡着 12052 配——对齐会让实际需求在几字节范围内浮动，加上换模型、换配置都会变化，保留 10% 余量是合理做法。

## 实验总结

回扣实验目的的三个问题：

1. **30KB 里有多少被用掉、多少浪费？** 真正需要的只有 12052B，约 18.2 KB（60.8%）是浪费的（基线 used 报 12060B，余量 60.74%）。
2. **失败边界在哪？和 `arena_used_bytes()` 差多少？** 边界在 12052B（12052 OK / 12051 及以下 FAIL）；基线 used 报 12060B，比真实临界多 8B，且紧贴临界的区间 used 会报「配置 − 4」，所以 used 只能当参考。
3. **`Invoke()` 期间有没有额外临时峰值？** 没有——临界配置 12052B 下 `AllocateTensors OK` 且 `Invoke OK`、识别正常（used=12048B，只剩 4B 余量），说明临时缓冲被复用进已分配区域，不存在“分配成功但推理失败”。

实验 1 用递减 + 二分搜索把 `micro_speech` 的 arena 临界值锁定在 12052B（12052 OK / 12051 FAIL），验证了 `Invoke()` 临时峰值被规划器有效复用、分配器是硬边界拒绝；同时发现 `arena_used_bytes()` 随配置浮动（紧贴临界时报「配置−4」：12052→12048，基线才报 12060B），只能当参考、不能直接当临界值。工程上推荐 13KB 配置（12052 × 1.10 = 13257B，向上取整到 512B 对齐 13312B（13KB）），释放约 17KB 内部 SRAM，并沉淀出“实测临界值 + 10% headroom”的可复用方法。局限是结论只对该模型和当前配置成立，延迟与多模型场景留给后续实验。
