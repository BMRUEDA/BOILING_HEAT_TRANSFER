#include <stdio.h>
#include <math.h>

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "driver/adc.h"

#include "model.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

// =====================================================
// NTC PARAMETERS
// =====================================================

#define SERIES_RESISTOR       10000.0f
#define NOMINAL_RESISTANCE    10000.0f
#define NOMINAL_TEMPERATURE   25.0f
#define BETA_COEFFICIENT      3950.0f

#define ADC_MAX               4095.0f
#define VCC                   3.3f

// =====================================================
// NORMALIZATION PARAMETERS
// FROM PYTHON TRAINING
// =====================================================

const float x1_min = 5.95851f;
const float x1_max = 9.27734f;

const float x2_min = 0.0f;
const float x2_max = 12.0f;

const float y_min = 1.628048f;
const float y_max = 47.90169f;

// =====================================================
// TENSORFLOW
// =====================================================

constexpr int kTensorArenaSize = 16 * 1024;

static uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* model = nullptr;

tflite::MicroInterpreter* interpreter = nullptr;

TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// =====================================================
// TEMPERATURE FUNCTION
// =====================================================

float read_temperature(adc1_channel_t channel)
{
    int adc_raw = adc1_get_raw(channel);

    // ADC -> Voltage
    float voltage =
        ((float)adc_raw / ADC_MAX) * VCC;

    if (voltage <= 0.01f)
        voltage = 0.01f;

    // Voltage Divider -> Resistance
    float resistance =
        SERIES_RESISTOR *
        voltage /
        (VCC - voltage);

    // Steinhart-Hart
    float steinhart;

    steinhart = resistance / NOMINAL_RESISTANCE;

    steinhart = log(steinhart);

    steinhart /= BETA_COEFFICIENT;

    steinhart +=
        1.0f /
        (NOMINAL_TEMPERATURE + 273.15f);

    steinhart = 1.0f / steinhart;

    steinhart -= 273.15f;

    return steinhart;
}

// =====================================================
// MAIN
// =====================================================

extern "C" void app_main(void)
{
    printf("\n");
    printf("=========== NEW ADC CODE ===========\n");

    // =================================================
    // ADC CONFIG
    // =================================================

    adc1_config_width(ADC_WIDTH_BIT_12);

    adc1_config_channel_atten(
        ADC1_CHANNEL_3,
        ADC_ATTEN_DB_11
    );

    adc1_config_channel_atten(
        ADC1_CHANNEL_6,
        ADC_ATTEN_DB_11
    );

    // =================================================
    // TFLITE MODEL
    // =================================================

    model = tflite::GetModel(g_model);

    static tflite::MicroMutableOpResolver<3> resolver;

    resolver.AddFullyConnected();
    resolver.AddRelu();
    resolver.AddReshape();

    static tflite::MicroInterpreter static_interpreter(
        model,
        resolver,
        tensor_arena,
        kTensorArenaSize
    );

    interpreter = &static_interpreter;

    interpreter->AllocateTensors();

    printf("AllocateTensors OK\n");

    input = interpreter->input(0);

    printf("Input tensor OK\n");

    output = interpreter->output(0);

    printf("Output tensor OK\n");

    // =================================================
    // TIME INDEX
    // =================================================

    int time_index = 13;

    // =================================================
    // LOOP
    // =================================================

    while (1)
    {
        // =============================================
        // SENSOR READ
        // =============================================

        float T1 =
            read_temperature(ADC1_CHANNEL_3);

        float T2 =
            read_temperature(ADC1_CHANNEL_6);

        float deltaT = T1 - T2;

        // =============================================
        // NORMALIZATION
        // =============================================

        float deltaT_norm =
            (deltaT - x1_min) /
            (x1_max - x1_min);

        float time_norm =
            ((float)time_index - x2_min) /
            (x2_max - x2_min);

        // =============================================
        // INPUT FLOAT
        // =============================================

        input->data.f[0] = deltaT_norm;

        input->data.f[1] = time_norm;

        // =============================================
        // INFERENCE
        // =============================================

        interpreter->Invoke();

        // =============================================
        // OUTPUT
        // =============================================

        float y_norm =
            output->data.f[0];

        float q21 =
            y_norm *
            (y_max - y_min)
            + y_min;

        // =============================================
        // SERIAL OUTPUT
        // =============================================

        printf("\n");

        printf("T1 = %.2f C\n", T1);

        printf("T2 = %.2f C\n", T2);

        printf("DeltaT = %.2f C\n", deltaT);

        printf("q''21 = %.2f\n", q21);

        // =============================================
        // DELAY
        // =============================================

        vTaskDelay(pdMS_TO_TICKS(1000));
    }
}