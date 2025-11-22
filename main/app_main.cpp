#include "esp_log.h"
#include "dl_model_base.hpp"
#include "dl_image_define.hpp"
#include "dl_image_preprocessor.hpp"
#include "dl_cls_postprocessor.hpp"
#include "dl_image_jpeg.hpp"
#include "bsp/esp-bsp.h"
#include <esp_system.h>
#include <string.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "include/ClassificationPostProcessor.hpp"
#include "include/classification_category_name.hpp"

#include "sd_card.hpp"

#include <dirent.h>
#include <vector>
#include <limits>
#include <cstdio>     // FILE, fopen, fprintf, etc.
#include <cstdlib>    // malloc, free
#include <cstdint>    // uint8_t

// Support IDF 5.x
#ifndef portTICK_RATE_MS
#define portTICK_RATE_MS portTICK_PERIOD_MS
#endif

extern const uint8_t espdl_model[] asm("_binary_birdiary_v5_squeezenet_layerwise_equalization_2_10_2_espdl_start");
static const char *model_path = (const char *)espdl_model;


static const dl::cls::result_t run_inference(dl::image::img_t &input_img) {
    char dir[64];
    snprintf(dir, sizeof(dir), "%s/espdl_models", CONFIG_BSP_SD_MOUNT_POINT);

    dl::Model *model = nullptr;
    dl::image::ImagePreprocessor *m_image_preprocessor = nullptr;

    model = new dl::Model(model_path, dir, static_cast<fbs::model_location_type_t>(0));
    if (!model) {
        ESP_LOGE("MODEL", "Failed to create model");
        return {};
    }
    model->minimize();

    // Add a small delay to ensure model is properly initialized
    vTaskDelay(pdMS_TO_TICKS(10));

    uint32_t t0, t1;
    float delta;
    t0 = esp_timer_get_time();

    m_image_preprocessor = new dl::image::ImagePreprocessor(model, {123.675f, 116.28f, 103.53f}, {58.395f, 57.12f, 57.375f}, DL_IMAGE_CAP_RGB565_BIG_ENDIAN);

    if (!m_image_preprocessor) {
        ESP_LOGE("PREPROCESSOR", "Failed to create image preprocessor");
        delete model;
        return {};
    }

    m_image_preprocessor->preprocess(input_img);

    model->run(dl::RUNTIME_MODE_MULTI_CORE);
    const int check = 5;
    ClassificationPostProcessor m_postprocessor(model, check, std::numeric_limits<float>::lowest(), true);
    std::vector<dl::cls::result_t> &results = m_postprocessor.postprocess();

    t1 = esp_timer_get_time();
    delta = t1 - t0;
    printf("Inference in %8.0f us.\n", delta);

    dl::cls::result_t best_result = {};
    bool found_result = false;

    for (auto &res : results) {
        ESP_LOGI("CLS", "category: %s, score: %f\n", res.cat_name, res.score);
        if (!found_result || res.score > best_result.score) {
            best_result = res; // Copy the result
            found_result = true;
        }
    }

    delete m_image_preprocessor;
    delete model;

    return best_result;
}


static std::vector<int> predict_sd_card_folder(const char *folder_path, const char *output_folder_name) {
    int num_classes = sizeof(classification_cat_names) / sizeof(classification_cat_names[0]);
    std::vector<int> class_counts(num_classes, 0);

    DIR *dir = opendir(folder_path);
    if (!dir) {
        ESP_LOGE("SD", "Failed to open folder: %s", folder_path);
        return class_counts;
    }

    // Output directory for classified images of this true class:
    //   /sdcard/classified/<output_folder_name>
    char out_dir_full[256];
    snprintf(out_dir_full, sizeof(out_dir_full), "/sdcard/classified/%s", output_folder_name);
    sdcard::create_dir("/sdcard/classified");
    sdcard::create_dir(out_dir_full);

    struct dirent *entry;
    while ((entry = readdir(dir)) != nullptr) {
        ESP_LOGI("HEAP", "Free heap at loop start: %lu bytes",
                 esp_get_free_heap_size());

        // Skip current and parent directory entries
        if (strcmp(entry->d_name, ".") == 0 || strcmp(entry->d_name, "..") == 0) {
            continue;
        }

        // Build full file path
        char input_filepath[512];
        int ret = snprintf(input_filepath, sizeof(input_filepath), "%s/%s", folder_path, entry->d_name);
        if (ret >= (int)sizeof(input_filepath)) {
            ESP_LOGE("SD", "Filepath too long for: %s", entry->d_name);
            continue;
        }

        // Check if it's a JPEG file
        const char *ext = strrchr(entry->d_name, '.');
        if (!ext || (strcasecmp(ext, ".jpg") != 0 && strcasecmp(ext, ".jpeg") != 0)) {
            ESP_LOGW("SD", "Skipping non-JPEG file: %s", entry->d_name);
            continue;
        }

        ESP_LOGI("SD", "Processing image: %s", entry->d_name);

        // Read JPEG file manually
        FILE *file = fopen(input_filepath, "rb");
        if (!file) {
            ESP_LOGE("SD", "Failed to open JPEG file: %s", entry->d_name);
            continue;
        }

        // Get file size
        fseek(file, 0, SEEK_END);
        long file_size = ftell(file);
        fseek(file, 0, SEEK_SET);

        if (file_size <= 0) {
            ESP_LOGE("SD", "Invalid file size for: %s", entry->d_name);
            fclose(file);
            continue;
        }

        // Allocate memory and read file
        uint8_t *jpeg_data = static_cast<uint8_t*>(malloc(file_size));
        if (!jpeg_data) {
            ESP_LOGE("SD", "Failed to allocate memory for JPEG data: %s", entry->d_name);
            fclose(file);
            continue;
        }

        size_t bytes_read = fread(jpeg_data, 1, file_size, file);
        fclose(file);

        if (bytes_read != (size_t)file_size) {
            ESP_LOGE("SD", "Failed to read complete JPEG file: %s", entry->d_name);
            free(jpeg_data);
            continue;
        }

        // Create JPEG structure
        dl::image::jpeg_img_t jpeg_img;
        jpeg_img.data = jpeg_data;
        jpeg_img.width = 224;
        jpeg_img.height = 224;
        jpeg_img.data_size = file_size;

        // Convert JPEG to RGB888
        dl::image::img_t img{};
        img.pix_type = dl::image::DL_IMAGE_PIX_TYPE_RGB888;

        esp_err_t decode_err = dl::image::sw_decode_jpeg(jpeg_img, img, true);


        // Free JPEG data
        free(jpeg_img.data);
        jpeg_img.data = nullptr;

        if (decode_err != ESP_OK) {
            ESP_LOGE("SD", "Failed to decode JPEG: %s", entry->d_name);
            continue;
        }

        // Run inference on image
        const auto best = run_inference(img);
        if (best.cat_name) {
            ESP_LOGI("CLS", "Best: %s (score: %f) for image: %s", best.cat_name, best.score, entry->d_name);
        }

        // Find predicted class index
        int pred_idx = -1;
        for (int i = 0; i < num_classes; ++i) {
            if (best.cat_name &&
                strcmp(best.cat_name, classification_cat_names[i]) == 0) {
                pred_idx = i;
                break;
            }
        }
        if (pred_idx >= 0) {
            class_counts[pred_idx]++;
        }

        // Save classified JPEG to /sdcard/classified/<output_folder_name>
        if (!sdcard::save_classified_jpeg(img, best, out_dir_full)) {
            ESP_LOGE("SD", "Failed to save classified JPEG for %s", entry->d_name);
        }

        // Free decoded image data
        if (img.data) {
            free(img.data);
            img.data = nullptr;
        }
        vTaskDelay(pdMS_TO_TICKS(1)); // Yield for watchdog to do other stuff
    }

    closedir(dir);
    return class_counts;
}


static void classification_task(void *pvParameters) {
    ESP_LOGI("SD", "Mounting SD card...");
    bool mounted = sdcard::init();
    if (!mounted) {
        ESP_LOGE("SD", "SD card init/mount failed");
        vTaskDelete(nullptr);
        return;
    }

    // Check if there is a folder called "to_classify" on the SD card (also make sure to add classes folders here)
    const char *to_classify_path = "/sdcard/to_classify";

    DIR *root_dir = opendir(to_classify_path);
    if (!root_dir) {
        ESP_LOGI("SD", "No to_classify folder found, skipping batch processing");
        vTaskDelete(nullptr);
        return;
    }
    closedir(root_dir);

    ESP_LOGI("SD", "Found to_classify folder, processing images...");

    sdcard::create_dir("/sdcard/classified");

    int num_classes = sizeof(classification_cat_names) / sizeof(classification_cat_names[0]);
    std::vector<std::vector<int>> confusion_matrix(num_classes, std::vector<int>(num_classes, 0));

    for (int true_idx = 0; true_idx < num_classes; ++true_idx) {
        const char *cat_name = classification_cat_names[true_idx];

        char class_path[256];
        snprintf(class_path, sizeof(class_path), "%s/%s", to_classify_path, cat_name);

        DIR *class_dir = opendir(class_path);
        if (class_dir) {
            closedir(class_dir);
            std::vector<int> predictions = predict_sd_card_folder(class_path, cat_name);

            ESP_LOGI("CLS", "Predictions for class %s:", cat_name);
            for (int pred_idx = 0; pred_idx < num_classes; ++pred_idx) {
                ESP_LOGI("CLS", "  %s: %d", classification_cat_names[pred_idx], predictions[pred_idx]);
                confusion_matrix[true_idx][pred_idx] = predictions[pred_idx];
            }
        } else {
            ESP_LOGW("SD", "No directory for class %s (path: %s)", cat_name, class_path);
        }
    }

    ESP_LOGI("SD", "Finished processing all folders in to_classify folder");

    // Write confusion matrix to txt file
    FILE *cm_file = fopen("/sdcard/confusion_matrix.txt", "w");
    if (cm_file) {
        fprintf(cm_file, "Confusion Matrix\n\n");
        fprintf(cm_file, "                  Predicted\n");
        fprintf(cm_file, "                  ");
        for (int i = 0; i < num_classes; ++i)
            fprintf(cm_file, "%12s", classification_cat_names[i]);
        fprintf(cm_file, "\n");
        for (int i = 0; i < num_classes; ++i) {
            fprintf(cm_file, "Actual %13s", classification_cat_names[i]);
            for (int j = 0; j < num_classes; ++j) {
                fprintf(cm_file, "%12d", confusion_matrix[i][j]);
            }
            fprintf(cm_file, "\n");
        }
        // overall accuracy
        int total = 0, correct = 0;
        for (int i = 0; i < num_classes; ++i) {
            for (int j = 0; j < num_classes; ++j) {
                total += confusion_matrix[i][j];
                if (i == j)
                    correct += confusion_matrix[i][j];
            }
        }
        float accuracy = (total > 0) ? ((float)correct / total) : 0.0f;
        fprintf(cm_file, "\nOverall Accuracy: %.2f%%\n", accuracy * 100.0f);
        fclose(cm_file);
        ESP_LOGI("SD", "Confusion matrix written to /sdcard/confusion_matrix.txt");
    } else {
        ESP_LOGE("SD", "Failed to write confusion matrix to /sdcard/confusion_matrix.txt");
    }

    ESP_LOGI("APP", "Classification finished!");
    vTaskDelay(pdMS_TO_TICKS(5000));
}

extern "C" void app_main(void) {
    const uint32_t stack_words = 8192;

    BaseType_t ok = xTaskCreate(
        classification_task,
        "cls_task",
        stack_words,
        nullptr,
        5,          // priority
        nullptr
    );

    if (ok != pdPASS) {
        ESP_LOGE("APP", "Failed to create classification_task");
    }
}
