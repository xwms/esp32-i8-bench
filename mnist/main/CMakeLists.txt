idf_component_register(
    SRCS "main.cc" "model_int8.cc" "model_fp32.cc"
    PRIV_REQUIRES esp_timer
    INCLUDE_DIRS "")
