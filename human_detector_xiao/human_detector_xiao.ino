/* Human Detector Prototype: XIAO ESP32-S3 Sense

Runs the person detection model on the board, then uses the same tracking logic as tracking_logic.py
*/

#include <esp_camera.h>       // Camera driver from the esp32 boards package
#include <SSCMA_Micro_Core.h> // Seeed's library for running the SenseCraft model

SET_LOOP_TASK_STACK_SIZE(40 * 1024); // Increase working memory for the AI model

// Tracking settings
const float SCORE_MIN = 0.5; // Minimum score a detection must have to verify as a person
const int SECTIONS = 3;      // Number of vertical sections the frame will be partitioned into
const char *const SECTION_NAMES[SECTIONS] = {"Left", "Centre", "Right"};
const int SECTION_ANGLES[SECTIONS] = {135, 90, 45}; // Servo angles to point to related to the sections
const int FRAMES_TO_SWITCH = 2;                     // How many frames a section needs to detect a human for before switching

// Frame settings
const int MODEL_WIDTH = 192; // Width of the models input in pixels

// One detected person: top-left corner, width and height in pixels, and the detections score
struct Box
{
    int x, y, w, h;
    float score;
};

// Detections for the current frame
const int MAX_BOXES = 5; // Max amount of people kept from one frame
Box boxes[MAX_BOXES];
int boxCount = 0;
unsigned long modelMS = 0; // How long the model took on this frame

SSCMAMicroCore ai;                    // Runs the model flashed on the chip
SSCMAMicroCore::VideoCapture capture; // Gets frames from the camera

// Convert a model box
void addModelBox(float cx, float cy, float w, float h, float score)
{
    if (boxCount >= MAX_BOXES)
        return; // Return early if the box count list is already full

    // Add a box to the list with the formatted values
    boxes[boxCount++] = {(int)lroundf((cx - w / 2) * MODEL_WIDTH),
                         (int)lroundf((cy - h / 2) * MODEL_WIDTH),
                         (int)lroundf(w * MODEL_WIDTH),
                         (int)lroundf(h * MODEL_WIDTH), score};
}

// Fill boxes[] with this frame's detections. Returns false if the camera or model failed
bool readCamera()
{
    boxCount = 0;
    modelMS = 0;

    // Get a frame from the camera
    auto frame = capture.getManagedFrame();
    if (!frame)
    {
        Serial.println("# no camera frame");
        return false;
    }

    // Run the model on the frame and time it
    unsigned long start = millis();
    auto result = ai.invoke(frame);
    modelMS = millis() - start;
    if (!result.success)
    {
        Serial.printf("# invoke failed: %s\n", result.message.c_str());
        return false;
    }

    // Keep every box the model labelled as a person
    for (const auto &b : ai.getBoxes())
    {
        if (b.target == 0)
            addModelBox(b.x, b.y, b.w, b.h, b.score);
    }
    return true;
}

void setup()
{
    Serial.begin(115200);
    delay(1500);

    // Start the camera and model
    auto camera = capture.begin(SSCMAMicroCore::VideoCapture::DefaultCameraConfigXIAOS3);
    auto model = ai.begin(SSCMAMicroCore::Config::DefaultConfig);
    Serial.printf("# camera: %s, model: %s\n", camera.success ? "ok" : camera.message.c_str(), model.success ? "ok" : model.message.c_str());
}

void loop()
{
    // Get this frames detections, skipping the frame if the camera or model has failed setup
    if (!readCamera())
        return;

    // Print the box detections
    Serial.printf("boxes: %d, model: %lu ms\n", boxCount, modelMS);
    for (int i = 0; i < boxCount; i++)
    {
        Serial.printf(" [%d, %d, %d, %d, %.3f]\n", boxes[i].x, boxes[i].y, boxes[i].w, boxes[i].h, boxes[i].score);
    }
}
