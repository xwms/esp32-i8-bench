#include <cstdint>
#include <cstring>

#include "esp_heap_caps.h"
#include "esp_timer.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "tensorflow/lite/micro/schema/schema_generated.h"
#include "tensorflow/lite/micro/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

#include "model_fp32.h"
#include "model_int8.h"
#include "test_images.h"

// ===== 实验开关 =====
#define USE_FP32_MODEL 0  // 1 = fp32 模型（实验 3），0 = int8 模型
#define MODEL_IN_PSRAM 1  // 1 = 模型副本放 PSRAM（实验 2 实验组），0 = 内部 SRAM（基线）

// ===== 实验 1 待测常量 =====
constexpr int kTensorArenaSize = 16 * 1024;  // 初始保守值（部署前未测）；实验 1 实测：int8 临界 3064B / 推荐 3584B，fp32 临界 3880B

#if USE_FP32_MODEL
#define MODEL_DATA g_model_fp32
#define MODEL_LEN g_model_fp32_len
#else
#define MODEL_DATA g_model_int8
#define MODEL_LEN g_model_int8_len
#endif

namespace {
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* model_input = nullptr;
TfLiteTensor* model_output = nullptr;
alignas(16) uint8_t tensor_arena[kTensorArenaSize];
int test_idx = 0;
int pass_correct = 0;
}  // namespace

static void setup() {
  MicroPrintf("mnist %s model, arena=%d bytes, model copy in %s",
              USE_FP32_MODEL ? "fp32" : "int8", kTensorArenaSize,
              MODEL_IN_PSRAM ? "PSRAM" : "internal SRAM");

  // 把模型拷一份到 PSRAM / 内部 SRAM，再从该副本映射
  static unsigned char* model_buf = nullptr;
  if (model_buf == nullptr) {
    MicroPrintf("SRAM free before model: %d", (int)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
    model_buf = (unsigned char*)heap_caps_malloc(
        MODEL_LEN, MODEL_IN_PSRAM ? (MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)
                                  : (MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT));
    if (model_buf == nullptr) {
      MicroPrintf("model alloc failed");
      return;
    }
    memcpy(model_buf, MODEL_DATA, MODEL_LEN);
    MicroPrintf("model @ %p (%d bytes)", (void*)model_buf, MODEL_LEN);
    MicroPrintf("SRAM free after model: %d", (int)heap_caps_get_free_size(MALLOC_CAP_INTERNAL));
  }

  model = tflite::GetModel(model_buf);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    MicroPrintf("Model provided is schema version %d not equal to supported version %d.",
                model->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

  static tflite::MicroMutableOpResolver<3> resolver;
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddReshape();

  static tflite::MicroInterpreter static_interpreter(model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    MicroPrintf("AllocateTensors() failed");
    return;
  } else {
    MicroPrintf("AllocateTensors() OK");
  }
  MicroPrintf("Arena used: %d bytes (configured: %d bytes)",
              (int)interpreter->arena_used_bytes(), kTensorArenaSize);

  model_input = interpreter->input(0);
  model_output = interpreter->output(0);
  MicroPrintf("input: type=%d bytes=%d | output: type=%d bytes=%d",
              (int)model_input->type, (int)model_input->bytes,
              (int)model_output->type, (int)model_output->bytes);
}

static void feed_image(int idx) {
  const uint8_t* px = kTestImages[idx];
  if (model_input->type == kTfLiteInt8) {
    int8_t* dst = tflite::GetTensorData<int8_t>(model_input);
    const float scale = model_input->params.scale;
    const int zp = model_input->params.zero_point;
    for (int i = 0; i < kTestImagePixels; ++i) {
      int q = (int)((px[i] / 255.0f) / scale + 0.5f) + zp;
      if (q > 127) q = 127;
      if (q < -128) q = -128;
      dst[i] = (int8_t)q;
    }
  } else {
    float* dst = tflite::GetTensorData<float>(model_input);
    for (int i = 0; i < kTestImagePixels; ++i) {
      dst[i] = px[i] / 255.0f;
    }
  }
}

static void loop() {
  const int idx = test_idx;
  feed_image(idx);

  int64_t invoke_start_us = esp_timer_get_time();
  TfLiteStatus invoke_status = interpreter->Invoke();
  int64_t invoke_elapsed_us = esp_timer_get_time() - invoke_start_us;
  if (invoke_status != kTfLiteOk) {
    MicroPrintf("Invoke failed");
    return;
  }
  MicroPrintf("Invoke OK, %d us", (int)invoke_elapsed_us);

  int best = 0;
  float best_score = -1.0f;
  if (model_output->type == kTfLiteInt8) {
    const float scale = model_output->params.scale;
    const int zp = model_output->params.zero_point;
    const int8_t* out = tflite::GetTensorData<int8_t>(model_output);
    for (int i = 0; i < 10; ++i) {
      float v = (out[i] - zp) * scale;
      if (v > best_score) {
        best_score = v;
        best = i;
      }
    }
  } else {
    const float* out = tflite::GetTensorData<float>(model_output);
    for (int i = 0; i < 10; ++i) {
      if (out[i] > best_score) {
        best_score = out[i];
        best = i;
      }
    }
  }

  const int label = kTestLabels[idx];
  pass_correct += (best == label) ? 1 : 0;
  MicroPrintf("Pred %d, label %d, score %.2f", best, label, best_score);

  test_idx = (test_idx + 1) % kTestImageCount;
  if (test_idx == 0) {
    MicroPrintf("Pass done: %d/%d correct", pass_correct, kTestImageCount);
    pass_correct = 0;
  }
  vTaskDelay(pdMS_TO_TICKS(500));
}

static void tf_main(void) {
  setup();
  while (true) {
    loop();
  }
}

extern "C" void app_main() {
  xTaskCreate((TaskFunction_t)&tf_main, "tensorflow", 8 * 1024, NULL, 8, NULL);
  vTaskDelete(NULL);
}
