# 实验 2 — 模型放 PSRAM vs 内部 SRAM

## 为什么做这个实验

1. **实验 1 只解决了“arena 要多大”，没解决“内存怎么分层用”**：实验 1 定出 arena 最小 12052B、推荐 13KB，但 ESP32-S3 的内存不止 arena 一块——内部 SRAM 512KB、PSRAM 8MB。模型权重 18800 B（约 18.4 KB）默认放在 flash DROM、运行时读；`heap_caps_malloc` 可以把它拷到内部 SRAM 或 PSRAM。实验 1 没碰这个维度，实验 2 补上。
2. **内部 SRAM 是稀缺资源，PSRAM 是富余资源**：板子上的 8MB PSRAM 几乎闲置，内部 SRAM 却要同时装 arena、音频缓冲、堆、栈。把 18800 B 权重挪到 PSRAM，能释放约 18.5 KB 内部 SRAM（含堆开销），这对“开双缓冲”“多模型共存”是实打实的容量；不测就不知道代价是 6% 还是 60%。
3. **权重访问和 arena 访问的性质不同，必须分开测**：arena 存中间激活值，算子计算时高频读写；权重主要是顺序读取，两者放 PSRAM 的惩罚可能差很多。实验 2 只动权重、固定 arena 在内部 SRAM，就是把变量隔离，测“权重走慢速存储”的纯代价；混在一起测，结论没法归因。
4. **为端侧部署的存储层次决策提供数据**：实际部署时会被问“模型放哪、arena 放哪、为什么”。实验 2 给出自己测的数字：+6.17% 延迟换 18.5 KB SRAM，比背结论有说服力。

## 实验目的

测出把 `micro_speech` 模型权重从内部 SRAM 移到 PSRAM 后，`Invoke()` 延迟增加多少、内部 SRAM 释放多少，量化“省 SRAM vs 增延迟”的权衡。

要回答三个问题：

1. 模型权重走 PSRAM，延迟代价是百分之几、还是几倍？
2. 释放出来的内部 SRAM 有多少，值不值得？
3. 在什么场景下应该选 PSRAM、什么场景下应该留 SRAM？

## 控制变量

| 组别 | 模型位置 | Arena 位置 | 测量 |
| --- | --- | --- | --- |
| 基线 | 内部 SRAM | 内部 SRAM（13KB） | 延迟基线 |
| 实验组 | PSRAM | 内部 SRAM（13KB） | 延迟变化 + SRAM 释放量 |

> Tips：本实验固定 arena 在内部 SRAM、只移动模型权重，测得延迟 +6.17%。arena 位置的影响未在本实验测量；但 arena 存放每层中间激活与临时缓冲，每次 Invoke 都要读写、属高频访问区域（实验 1 已确认它是静态规划的一次性内存），工程上应优先留在内部 SRAM。

## 前提动作

### 1. 开启 ESP PSRAM

1. 进入配置菜单：

   ```bash
   idf.py menuconfig
   ```

2. 进 Component config → ESP PSRAM，勾上 `[*] Support for external, SPI-connected RAM`
3. 在出现的 SPI RAM config 子菜单，改两个关键项：
   - `Mode (QUAD/OCT) of SPI RAM chip in use` → 选 Octal Mode PSRAM（默认是 QUAD，N16R8 是 8MB Octal，选错会初始化失败）
   - `Set RAM clock speed` → 80MHz（S3 默认 40M）
4. 验证。编译后检查 micro_speech/sdkconfig，应出现这几个键：

   ```txt
   CONFIG_SPIRAM=y
   CONFIG_SPIRAM_MODE_OCT=y
   CONFIG_SPIRAM_TYPE_AUTO=y
   CONFIG_SPIRAM_SPEED_80M=y
   CONFIG_SPIRAM_USE_MALLOC=y
   ```

   烧录后串口 boot 段应出现这几行，出现即 PSRAM 可用：

   ```txt
   I (XX) boot.esp32s3: Boot SPI Speed : 80MHz
   I (XX) esp_psram: Found 8MB PSRAM device
   I (XX) esp_psram: Speed: 80MHz
   I (XX) esp_psram: SPI SRAM memory test OK
   I (XX) heap_init: Initializing. RAM available for dynamic allocation:
   I (XX) esp_psram: Adding pool of 8192K of PSRAM memory to heap allocator
   ```

### 2. 模型放 PSRAM

1. 头文件区增加 `#include <cstring>`、`#include "esp_heap_caps.h"`
2. `setup()` 里把 `model = tflite::GetModel(g_model);` 换成“启动时拷到 PSRAM 再映射”：

   ```cpp
     // micro_speech/main/main_functions.cc
     // 把模型拷一份到 PSRAM，再从 PSRAM 映射
     static unsigned char* model_buf = nullptr;
     if (model_buf == nullptr) {
       MicroPrintf("SRAM free before model: %d", (int)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
       model_buf = (unsigned char*)heap_caps_malloc(g_model_len, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
       if (model_buf == nullptr) {
         MicroPrintf("PSRAM model alloc failed");
         return;
       }
       memcpy(model_buf, g_model, g_model_len);
       MicroPrintf("model @ %p (%d bytes)", (void*)model_buf, g_model_len);
       MicroPrintf("SRAM free after model: %d", (int)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
     }
     model = tflite::GetModel(model_buf);
   ```

3. 验证：烧录后串口应出现 `model @ 0x3cXXXXXX (18800 bytes)` 和两行 `SRAM free before/after model: ...`（模型分配前后的内部 SRAM 堆剩余量，相减得模型占 SRAM：实验组前后相同，基线组约差 18948 B；地址实验组 `0x3c…` 开头 = PSRAM，基线组 `0x3fc…` 开头 = 内部 SRAM）

> 基线组（模型放内部 SRAM）只需把 `MALLOC_CAP_SPIRAM` 换成 `MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT`，其余代码不变。

### 3. `Invoke()` 计时

1. 头文件区增加 `#include "esp_timer.h"`
2. `loop()` 里给 `interpreter->Invoke();` 加计时并打印耗时：

   ```cpp
     // micro_speech/main/main_functions.cc
     int64_t invoke_start_us = esp_timer_get_time();
     TfLiteStatus invoke_status = interpreter->Invoke();
     int64_t invoke_elapsed_us = esp_timer_get_time() - invoke_start_us;
     if (invoke_status != kTfLiteOk) {
       MicroPrintf( "Invoke failed");
       return;
     } else {
       MicroPrintf("Invoke OK, %d us", (int)invoke_elapsed_us);
     }
   ```

3. 验证：烧录后串口每轮输出 `Invoke OK, xxxxx us` + `Detected ...`

## 实验过程

1. **基线组**：把 `setup()` 里 `heap_caps_malloc` 的 caps 改成 `MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT`（模型放内部 SRAM）
2. **实验组**：caps 改回 `MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT`（模型放 PSRAM）
3. **编译烧录**：两组各自改完后烧录（`COMx` 换成本机串口）：

   ```powershell
   idf.py -p COMx flash
   ```

4. **采样**：每组烧录后复位板子抓串口，连续采集 20 次 `Invoke OK, x us`
   - 无麦克风，`feature_provider.cc` 的测试音频分支循环内置 yes/no/noise/silence 四段 wav，每 500ms 轮换一轮、每轮 1 次 Invoke
   - 计时只包 `interpreter->Invoke()`（`esp_timer_get_time()` 前后相减，µs 精度）
5. **统计**：逐次延迟排序后算中位数、Q1/Q3（线性插值）与 IQR
6. **内存数据**：
   - `model @ %p`：确认模型内存落点（内部 SRAM `0x3fc…` / PSRAM `0x3c09…`）
   - `SRAM free before/after model`：两行相减得模型占 SRAM
   - 模型数组大小：从 ELF 符号表查
7. **控制条件**：两组 arena 均固定 `kTensorArenaSize = 13 * 1024`（内部 SRAM）、同一块板、PSRAM 80MHz OCT、CPU 160MHz；两组 alloc 前 SRAM free 同为 340875，确认对照成立

## 实验结果

原始数据：[result/PSRAMvsSRAM-Results.csv](result/PSRAMvsSRAM-Results.csv)，汇总：[result/PSRAMvsSRAM-Summary.csv](result/PSRAMvsSRAM-Summary.csv)

**延迟统计（µs，每组 20 次 Invoke）**

| 组别 | 模型位置 | min–max | 中位数 | Q1–Q3 | IQR |
| --- | --- | --- | --- | --- | --- |
| 基线 | 内部 SRAM（model @ 0x3fcaaef8） | 4390–4398 | 4393.5 | 4392.0–4395.0 | 3.0 |
| 实验组 | PSRAM（model @ 0x3c090998） | 4661–4671 | 4664.5 | 4662.0–4667.25 | 5.25 |

**内存占用**

| 组别 | SRAM free 前 (B) | SRAM free 后 (B) | 模型占 SRAM (B) | 内部 SRAM 释放量 |
| --- | --- | --- | --- | --- |
| 基线 | 340875 | 321927 | 18948 | — |
| 实验组 | 340875 | 340875 | 0 | 18948 B（18.5 KB） |

**模型与 arena**

- 模型数组大小：`g_model` = 18800 B（size 0x4970；地址在 flash DROM 只读区，不占 RAM；与 `model.cc` 的 `g_model_len = 18800` 一致），由编译产物符号表查得：

  ```powershell
  xtensa-esp32s3-elf-nm -S build/micro_speech.elf | Select-String g_model
  3c05ca18 00004970 D g_model
  ```

- 地址区分：S3 的 flash DROM 与 PSRAM 同在 0x3C 窗口（DROM 在 `0x3c05…`，PSRAM 堆从 `0x3c08…` 起），所以 `0x3c` 开头不全是 PSRAM
- 两组 arena 均为配置 13312B（13KB，内部 SRAM）：`AllocateTensors OK`、`used=12056B`、识别正常

<details>
<summary>逐次延迟（µs，20 次 × 两组）</summary>

| 序号 | 基线 SRAM | 实验组 PSRAM |
| --- | --- | --- |
| 1 | 4398 | 4668 |
| 2 | 4393 | 4667 |
| 3 | 4393 | 4664 |
| 4 | 4390 | 4662 |
| 5 | 4395 | 4662 |
| 6 | 4396 | 4670 |
| 7 | 4395 | 4667 |
| 8 | 4394 | 4665 |
| 9 | 4392 | 4661 |
| 10 | 4398 | 4671 |
| 11 | 4392 | 4664 |
| 12 | 4390 | 4662 |
| 13 | 4393 | 4661 |
| 14 | 4394 | 4669 |
| 15 | 4394 | 4665 |
| 16 | 4394 | 4665 |
| 17 | 4392 | 4661 |
| 18 | 4398 | 4671 |
| 19 | 4392 | 4663 |
| 20 | 4392 | 4664 |

</details>

## 数据分析

1. **延迟代价**：模型权重读取改走 PSRAM 后，中位延迟 4393.5 → 4664.5 µs，**+271 µs（+6.17%）**；两组 IQR 仅 3.0 / 5.25 µs，差异远超抖动。
2. **内存收益**：内部 SRAM 占用 18948 B → 0，**释放 18.5 KB**（18800 B 模型 + 148 B 堆开销）。
3. **权衡**：+6.2% 延迟换 18.5 KB 内部 SRAM——SRAM 紧张（要开音频缓冲/多模型）时值得，延迟敏感则留内部 SRAM。注：本实验只移动了模型权重，arena 固定在内部 SRAM，arena 放 PSRAM 的影响未测，结论不外推到 arena。
4. **附加观察**：开 PSRAM 后 `arena_used_bytes()` 报 12056 B（实验 1 里 13312 配置时是 12060 B），推测与全局布局/对齐变化有关（具体机制未深究），与实验 1 “used 会随配置和布局浮动”的结论一致。

## 实验总结

回扣实验目的的三个问题：

1. **延迟代价是百分之几、还是几倍？** 百分之几——Invoke 中位延迟 +271 µs（+6.17%），是 6% 量级的小代价，不是数量级劣化。
2. **释放出来的内部 SRAM 有多少，值不值得？** 18948 B（18.5 KB）；如果这 18.5 KB 能换来音频双缓冲或多一个模型，就值；延迟敏感且 SRAM 有余量时不值得。
3. **什么场景选 PSRAM、什么场景留 SRAM？** 内部 SRAM 紧张（开缓冲、多模型共存）时把模型权重挪 PSRAM，延迟敏感或 SRAM 宽裕时留内部 SRAM；arena 无论哪种场景都留内部 SRAM（本实验未测 arena 放 PSRAM）。

实验 2 测得：模型放 PSRAM 相对内部 SRAM，Invoke 中位延迟 +271 µs（+6.17%），内部 SRAM 释放 18948 B（18.5 KB）。局限：只测了 micro_speech（18800 B 模型）、PSRAM 80MHz OCT、四类 wav 轮换各 20 次，换模型/频率/缓存条件数值会变。

> 口径：中位数 = 排序中间两数均值；Q1/Q3 为线性插值法；IQR = Q3 − Q1。
