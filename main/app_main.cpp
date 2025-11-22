#include "esp_log.h"
#include "dl_model_base.hpp"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

extern const uint8_t espdl_model[] asm("_binary_birdiary_v5_squeezenet_layerwise_equalization_2_10_2_espdl_start");
static const char *model_path = (const char *)espdl_model;

static const char *TAG = "PROFILE_EXAMPLE";

static dl::Model *create_model() {
    char dir[64];
    snprintf(dir, sizeof(dir), "%s/espdl_models", CONFIG_BSP_SD_MOUNT_POINT);

    dl::Model *model = nullptr;

    model = new dl::Model(model_path, dir, static_cast<fbs::model_location_type_t>(0));
    if (!model) {
        ESP_LOGE(TAG, "Failed to create model");
        return nullptr;
    }
    model->minimize();

    return model;
}

extern "C" void app_main(void) {
    ESP_LOGI(TAG, "Starting ESP-DL profiling example");

    dl::Model *model = create_model();
    if (!model) {
        ESP_LOGE(TAG, "Model creation failed, aborting");
        return;
    }

    // requires that the .espdl file was exported with test input/output!
    ESP_LOGI(TAG, "Running model->test() ...");
    esp_err_t test_ret = model->test();
    if (test_ret != ESP_OK) {
        ESP_LOGE(TAG, "model->test() failed: %s", esp_err_to_name(test_ret));
    } else {
        ESP_LOGI(TAG, "model->test() OK (on-board inference matches reference)");
    }

    ESP_LOGI(TAG, "Profiling memory usage (model->profile_memory()) ...");
    model->profile_memory();

    ESP_LOGI(TAG, "Profiling per-module latency in topo order ...");
    model->profile_module();

    //vTaskDelay(pdMS_TO_TICKS(10)); // Break for watchdog
    ESP_LOGI(TAG, "Profiling per-module latency sorted by latency ...");
    model->profile_module(true);

    delete model;
    model = nullptr;

    ESP_LOGI(TAG, "Profiling complete!");
}
