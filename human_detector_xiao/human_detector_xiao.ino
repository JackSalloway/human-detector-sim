/* Human Detector Prototype: XIAO ESP32-S3 Sense

Runs the person detection model on the board, then uses the same tracking logic as tracking_logic.py
*/

#include <esp_camera.h>       // Camera driver from the esp32 boards package
#include <ESP32Servo.h>       // Servo control for ESP32 boards
#include <SSCMA_Micro_Core.h> // Seeed's library for running the SenseCraft model

SET_LOOP_TASK_STACK_SIZE(40 * 1024); // Increase working memory for the AI model

// Pins
const int PIN_SERVO = D0;        // Servo signal
const int PIN_LED = LED_BUILTIN; // The built in LED on the XIAO chip. Used to display when a person is seen

// Tracking settings
const float SCORE_MIN = 0.55; // Minimum score a detection must have to verify as a person
const int SECTIONS = 3;       // Number of vertical sections the frame will be partitioned into
const char *const SECTION_NAMES[SECTIONS] = {"Left", "Centre", "Right"};
const int SECTION_ANGLES[SECTIONS] = {45, 90, 135}; // Servo angles to point to related to the sections
const int FRAMES_TO_SWITCH = 1;                     // How many frames a section needs to detect a human for before switching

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

// Tracker state
int facing = 1;          // Section the servo is facing, 1 = centre
int candidate = -1;      // Section that potentially has more of a human detection area, -1 = no section
int candidateFrames = 0; // How many frames in a row the candidate has won

SSCMAMicroCore ai;                    // Runs the model flashed on the chip
SSCMAMicroCore::VideoCapture capture; // Gets frames from the camera

Servo servo; // Create a new Servo object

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

// How many pixels of the span x to x + w fall in the span of left to right
int overlapPixels(int x, int w, int left, int right)
{
    int a = max(x, left);         // Get the start of the overlap
    int b = min(x + w, right);    // Get the end of the overlap
    return (b > a) ? (b - a) : 0; // Return the overlap, or 0 if there is none
}

// Count the detections that score at least the minimum score (valid detection)
int keptCount()
{
    int n = 0;

    // Increment n for each box with a score higher that the minimum scorve value
    for (int i = 0; i < boxCount; i++)
    {
        if (boxes[i].score >= SCORE_MIN)
            n++;
    }

    return n;
}

// Get the section containing the largest total area of confident boxes inside it, or -1 if nobody was confidently detected
int bestSection()
{
    int totals[SECTIONS] = {0}; // Total area in each section
    bool detection = false;     // Becomes true when a confident detection is found

    // Skip models that do not meet the minimum score threshold (weak detections)
    for (int i = 0; i < boxCount; i++)
    {
        if (boxes[i].score < SCORE_MIN)
            continue;

        detection = true;

        // Add the detected box overlap width * height to each section it touches
        for (int s = 0; s < SECTIONS; s++)
        {
            int left = s * MODEL_WIDTH / SECTIONS;        // Left edge of this section in pixels
            int right = (s + 1) * MODEL_WIDTH / SECTIONS; // Right edge of this section in pixels

            // Add the overlap to the section total
            totals[s] += overlapPixels(boxes[i].x, boxes[i].w, left, right) * boxes[i].h;
        }
    }

    // Early return on no confident detections
    if (!detection)
        return -1;

    // Pick the section with the biggest total
    int best = 0;

    // Loop over section totals, updating the value of best to the larger of the two
    for (int s = 1; s < SECTIONS; s++)
    {
        if (totals[s] > totals[best])
            best = s;
    }

    return best;
}

// Only change the facing section after a new section wins FRAMES_TO_SWITCH frames in a row
void updateFacing(int seen)
{
    // Nobody is seen or the servo is already facing the detected person, so reset the candidate
    if (seen < 0 || seen == facing)
    {
        candidate = -1;
        candidateFrames = 0;
        return;
    }

    // Check if the detection is in the same section as the last time
    if (seen == candidate)
    {
        candidateFrames++;
    }
    else
    {
        candidate = seen;
        candidateFrames = 1;
    }

    // Update the section the servo should point to if a candidate has won enough frames in a row
    if (candidateFrames >= FRAMES_TO_SWITCH)
    {
        facing = seen;
        candidate = -1;
        candidateFrames = 0;
    }
}

// Print one line per frame: F, ms, detections, kept, seen, facing
void logFrame(int seen)
{
    Serial.printf("F,%lu,%d,%d,%s,%s,%d,%lu,[",
                  millis(),
                  boxCount,
                  keptCount(),
                  seen >= 0 ? SECTION_NAMES[seen] : "",
                  SECTION_NAMES[facing],
                  SECTION_ANGLES[facing],
                  modelMS);

    // Print each box's values
    for (int i = 0; i < boxCount; i++)
    {
        Serial.printf("%s[%d, %d, %d, %d, %.3f]", i ? ", " : "", boxes[i].x,
                      boxes[i].y,
                      boxes[i].w,
                      boxes[i].h,
                      boxes[i].score);
    }

    Serial.println("]");
}

void setup()
{
    Serial.begin(115200);
    delay(1500);

    // Set up the LED pin
    pinMode(PIN_LED, OUTPUT);
    digitalWrite(PIN_LED, HIGH); // LED is off when set to HIGH

    // Start the camera and model
    auto camera = capture.begin(SSCMAMicroCore::VideoCapture::DefaultCameraConfigXIAOS3);
    auto model = ai.begin(SSCMAMicroCore::Config::DefaultConfig);

    // Setup and start the servo
    // Keep the servo off timer 0 so it can't change the cameras clock, it can use timers 1, 2, or 3 instead
    ESP32PWM::allocateTimer(1);
    ESP32PWM::allocateTimer(2);
    ESP32PWM::allocateTimer(3);
    servo.setPeriodHertz(50);           // Set according to specification for SpringRC SM-S2309S servo
    servo.attach(PIN_SERVO, 900, 2100); // Set according to specification for SpringRC SM-S2309S servo

    // Check ther servo is working, move left, centre, right
    Serial.println("# servo check: Left, Centre, Right, Centre");
    for (int s = 0; s < SECTIONS; s++)
    {
        servo.write(SECTION_ANGLES[s]);
        delay(500);
    }
    servo.write(SECTION_ANGLES[facing]);

    // Print initial messages to the serial console
    Serial.printf("# camera: %s, model: %s\n", camera.success ? "ok" : camera.message.c_str(), model.success ? "ok" : model.message.c_str());
    Serial.printf("# mode: camera, frame_w: %d, score_min: %.2f, frames_to_switch: %d\n", MODEL_WIDTH, SCORE_MIN, FRAMES_TO_SWITCH);
    Serial.println("# F, ms, detections, kept, seen, facing, angle, model_ms, boxes");
}

void loop()
{
    // Get this frames detections, skipping the frame if the camera or model has failed setup
    if (!readCamera())
        return;

    // Run tracking logic
    int seen = bestSection();
    int previous = facing;
    updateFacing(seen);

    // Only turn the servo when the facing section changes
    if (facing != previous)
    {
        servo.write(SECTION_ANGLES[facing]);
    }

    // Light the LED while a person is seen
    digitalWrite(PIN_LED, seen >= 0 ? LOW : HIGH);

    // Log results to the console
    logFrame(seen);
}
