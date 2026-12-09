/* Human Detector Prototype: XIAO ESP32-S3 Sense

Runs the person detection model on the board, then uses the same tracking logic as tracking_logic.py
*/

// Tracking settings
const float SCORE_MIN = 0.5; // Minimum score a detection must have to verify as a person
const int SECTIONS = 3;      // Number of vertical sections the frame will be partitioned into
const char *const SECTION_NAMES[SECTIONS] = {"Left", "Centre", "Right"};
const int SECTION_ANGLES[SECTIONS] = {135, 90, 45}; // Servo angles to point to related to the sections
const int FRAMES_TO_SWITCH = 2;                     // How many frames a section needs to detect a human for before switching

// Frame settings
const int MODEL_WIDTH = 192; // Width of the models input in pixels

void setup()
{
    Serial.begin(115200);
    delay(1500);

    Serial.printf("# mode: camera, frame_W: %d, score_min: %.2f, frames_to_switch: %d\n", MODEL_WIDTH, SCORE_MIN, FRAMES_TO_SWITCH);
}

void loop()
{
}
