# esp32s3-i8-bench
ESP32-S3 上的 int8 推理内存与延迟权衡分析

## 硬件配置
- ESP32-S3 N16R8 (16MB Flash, 8MB PSRAM)
- ESP-IDF v5.x, esp-tflite-micro v1.x
## 实验 1: Tensor Arena 临界值
[表格 + 结论]
## 实验 2: PSRAM vs SRAM
[表格 + 结论]
## 实验 3: fp32 vs int8
[表格 + 结论]
## 总结: 端侧推理的内存规划原则
1. Arena 留 10% headroom
2. 模型可放 PSRAM，Arena 必须留 SRAM
3. int8 是端侧默认选择