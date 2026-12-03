""" Simulates a camera component intended for use on an Arduino or XIAO board

Run with: python person_detector_sim.py
Press q in the preview window to quit.
"""

import argparse # Reads options typed after the file name
import csv # Writes results for each frame to a CSV file
import json # Turns the list of boxes into text for CSV results
import time # Clock used to measure FPS
from datetime import datetime # Used for naming each results files
from pathlib import Path # Builds file and folder paths

import cv2 # OpenCV: used for camera capture
import numpy as np # NumPy: array handling for detection scores and indices

import tracking_logic as tl

DETECT_W = 640 # Value to resize the width of frame
RESULTS_DIR = Path(__file__).parent / "results" # Location to save results when the program is ran

class HogPersonDetector:
    """OpenCV's built in HOG pedestrian detector
    
    HOG (Histogram of Oriented Gradientse) looks for the outline of a standing person. It was trained on upright people, so the whole body needs to fit in the frame.
    """

    def __init__(self, nms_threshold=0.4):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        self.nms_threshold = nms_threshold

    def detect(self, frame):
        """Find people in one frame
        
        Input: frame, BGR image (640px wide)
        Output: list of (x, y, w, h, score) tuples, one per person. The list is empty if nobody is found
        """

        # Slide the window over the image to find candiadate boxes
        # winStride: how many pixels to move per step on both axes
        # padding: padding around each potential candidate box
        # scale: window growth per pass
        rects, weights = self.hog.detectMultiScale(
            frame, winStride= (8, 8), padding= (16, 16), scale = 1.05)

        # Return if nothing is detected
        if len(rects) == 0:
            return []

        # Convert the results into plain Python values
        # rects: each box as [x, y, w, h]
        # scores: each scores as a plain float
        rects = [[int(v) for v in r] for r in rects]
        scores = [float(s) for s in np.ravel(weights)]

        # Remove duplicate boxes
        keep = cv2.dnn.NMSBoxes(
            rects, scores, score_threshold=0.0, nms_threshold=self.nms_threshold)

        # Return each kept scores box values and rounded score 
        return [(*rects[i], round(scores[i], 3)) for i in np.ravel(keep)]

def draw_overlay(frame, boxes, score_min, seen, facing, fps):
    """Draw an overlay over the application to help visualise tracking logic"""
    h, w = frame.shape[:2]

    # Shade the current section the servo should point to
    left, right = tl.section_bounds(facing, w)
    shade = frame.copy()
    cv2.rectangle(shade, (left, 0), (right, h), (255, 160, 0), -1)
    cv2.addWeighted(shade, 0.25, frame, 0.75, 0, frame)

    # Add dividers to each section
    for s in range(1, tl.SECTIONS):
        x = tl.section_bounds(s, w)[0]
        cv2.line(frame, (x, 0), (x, h), (255, 255, 255), 1)

    # Colour detected boxes depending on their score value (above score_min = green, below score_min = red)
    for (x, y, bw, bh, score) in boxes:
        colour = (0, 200, 0) if score >= score_min else (0, 0, 225)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), colour, 2)
        cv2.circle(frame, (x + bw // 2, y + bh // 2), 4, colour, -1)
        cv2.putText(frame, f"{score:.2f}", (x, max(12, y - 4)), cv2.FONT_HERSHEY_COMPLEX, 0.45, colour, 1)

    # Display the status on the screen
    seen_name = tl.SECTION_NAMES[seen] if seen is not None else "nobody"
    status = (f"Seen: {seen_name}   Facing: {tl.SECTION_NAMES[facing]} "
                f"({tl.SECTION_ANGLES[facing]} deg)   FPS: {fps:.1f}")
    cv2.rectangle(frame, (0, h -24), (w, h), (0, 0, 0), -1)
    cv2.putText(frame, status, (6, h - 7), cv2.FONT_HERSHEY_COMPLEX, 0.5, (255, 255, 255), 1)

def parse_args():
    p = argparse.ArgumentParser(description="Person Detection Simulation")
    p.add_argument("--source", default="0", help="webcam index value (0, 1, ...) or a video file path")
    p.add_argument("--score-min", type=float, default=tl.SCORE_MIN, help="ignore detections below this score")
    p.add_argument("--video", action="store_true", help="save a recording program running in the results folder")
    return p.parse_args()
    
def main():
    args = parse_args()

    # Assign the values for storing results using the time the program started
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = RESULTS_DIR / f"results_{stamp}.csv"
    RESULTS_DIR.mkdir(exist_ok=True) # Create the results directory if it doesn't exist

    detector = HogPersonDetector()

    # Create a Video Capture class using the source argument
    source = int(args.source) if args.source.isdigit() else args.source
    videoCapture = cv2.VideoCapture(source)

    # Close the window if the source was not found
    if not videoCapture.isOpened():
        # Show the source value in " " to help spot with incorrect file paths
        raise SystemExit(f"Could not open source {args.source!r}.")

    tracker = tl.SectionTracker()

    # Create the video path
    video_path = results_path.with_suffix(".mp4")
    writer = None # Created on the first frame during the while loop

    # Create variables to track the result of the simulation
    frames = frames_with_person = servo_moves = 0
    seen_counts = [0] * tl.SECTIONS
    fps = 0.0
    start = last = time.perf_counter()

    # Open the CSV for writing
    with open(results_path, "w", newline="") as f:
        log = csv.writer(f)
        # Write an initial row of headers for each value
        log.writerow(["time_s",
                      "frame",
                      "fps",
                      "detections",
                      "kept",
                      "seen_section",
                      "facing_section",
                      "servo_angle",
                      "boxes"])

        try: 
            print("Detector non-maximum suppression threshold" + str({detector.nms_threshold}))

            while True:
                # videoCaptureFeed = False if no frame is detected
                videoCaptureFeed, frame = videoCapture.read()

                if not videoCaptureFeed:
                    print("No more frames from the source.")
                    break

                # Scale the height by the same factor as the width 
                # frame.shape = [height, width, colours]
                scale = DETECT_W / frame.shape[1]
                frame = cv2.resize(frame, (DETECT_W, int(frame.shape[0] * scale)))

                boxes = detector.detect(frame)

                # Add tracking logic
                kept = tl.keep_confident(boxes, args.score_min)
                seen = tl.best_section(kept, DETECT_W, score_min=args.score_min)
                previous = tracker.current
                facing = tracker.update(seen)
                angle = tl.SECTION_ANGLES[facing]

                # Smooth the FPS variable for easier readability
                now = time.perf_counter()
                dt, last = now - last, now
                if dt > 0:
                    fps = 1 / dt if frames == 0 else 0.9 * fps + 0.1 / dt
                frames += 1

                # Write a line to the CSV per frame
                log.writerow([f"{now - start:.3f}",
                              frames,
                              f"{fps:.1f}",
                              len(boxes),
                              len(kept),
                              "" if seen is None else tl.SECTION_NAMES[seen],
                              tl.SECTION_NAMES[facing], angle, json.dumps(boxes)])

                # Update the summary values
                if seen is not None:
                    frames_with_person += 1
                    seen_counts[seen] += 1
                if facing != previous:
                    servo_moves += 1

                # Display status values
                draw_overlay(frame, boxes, args.score_min, seen, facing, fps)

                # Save the current frame to a video
                if args.video:
                    if writer is None:
                        # Use the cameras reported frame rate, or 10 if it reports 0
                        out_fps = videoCapture.get(cv2.CAP_PROP_FPS) or 10
                        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                                 out_fps, (frame.shape[1], frame.shape[0]))
                    writer.write(frame)

                # Add a message to the frame
                cv2.imshow("Person detector simulation (q = quit)", frame)

                # Wait 1ms and break the loop when q is pressed
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
        finally:
            # Release the capture
            videoCapture.release()
            if writer is not None:
                writer.release()
            cv2.destroyAllWindows()

    # Create a concise summary report
    duration = time.perf_counter() - start
    lines = [
        f"Detector: Full Body Detection   score_min: {args.score_min}   source: {args.source}",
        f"Frames: {frames} in {duration:.1f} s (average {frames / duration if duration else 0:.1f} FPS)",
        f"Frames with a person: {frames_with_person} ({100 * frames_with_person / max(frames, 1):.0f}%)",
        "Frames per section: " + ", ".join(f"{n} {c}" for n, c in zip(tl.SECTION_NAMES, seen_counts)),
        f"Servo moves: {servo_moves}",
        f"Per-frame log: {results_path}"
    ]
    summary = "\n".join(lines)
    print(summary)
    results_path.with_name(results_path.stem + "_summary.txt").write_text(summary + "\n")

if __name__ == "__main__":
    main()