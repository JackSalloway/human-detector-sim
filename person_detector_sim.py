""" Simulates a camera component intended for use on an Arduino or XIAO board

Run with: python person_detector_sim.py
Press q in the preview window to quit.
"""

import argparse # Reads options typed after the file name

import cv2 # OpenCV: used for camera capture
import numpy as np # NumPy: array handling for detection scores and indices

import tracking_logic as tl

DETECT_W = 640 # Value to resize the width of frame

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
        

def parse_args():
    p = argparse.ArgumentParser(description="Person Detection Simulation")
    p.add_argument("--source", default="0", help="webcam index value (0, 1, ...) or a video file path")
    p.add_argument("--score-min", type=float, default=tl.SCORE_MIN, help="ignore detections below this score")
    return p.parse_args()
    
def main():
    args = parse_args()

    detector = HogPersonDetector()

    # Create a Video Capture class using the source argument
    source = int(args.source) if args.source.isdigit() else args.source
    videoCapture = cv2.VideoCapture(source)

    # Close the window if the source was not found
    if not videoCapture.isOpened():
        # Show the source value in " " to help spot with incorrect file paths
        raise SystemExit(f"Could not open source {args.source!r}.")

    tracker = tl.SectionTracker()

    try: 
        print("Detector non-maximum suppression threshold" + str({detector.nms_threshold}))

        while True:
            # videoCaptureFeed = False if no frame is detected
            videoCaptureFeed, frame = videoCapture.read()

            if not videoCaptureFeed:
                print("No more frames from the source.")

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

            for (x, y, bw, bh, score) in boxes:
                cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 200, 0), 2)
            if facing != previous:
                print(f"Display turns {tl.SECTION_NAMES[facing]} ({angle} deg)")

            # Add a message to the frame
            cv2.imshow("Person detector simulation (q = quit)", frame)

            # Wait 1ms and break the loop when q is pressed
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
    finally:
        # Release the capture
        videoCapture.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()