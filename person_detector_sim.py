""" Simulates a camera component intended for use on an Arduino or XIAO board

Run with: python person_detector_sim.py
Press q in the preview window to quit.
"""

import argparse # Reads options typed after the file name

import cv2 # OpenCV: used for camera capture

DETECT_W = 640 # Value to resize the width of frame

def parse_args():
    # 
    p = argparse.ArgumentParser(description="Person Detection Simulation")
    p.add_argument("--source", default="0", help="webcam index value (0, 1, ...) or a video file path")
    return p.parse_args()
    
def main():
    args = parse_args()

    # Create a Video Capture class using the source argument
    source = int(args.source) if args.source.isdigit() else args.source
    videoCapture = cv2.VideoCapture(source)

    # Close the window if the source was not found
    if not videoCapture.isOpened():
        # Show the source value in " " to help spot with incorrect file paths
        raise SystemExit(f"Could not open source {args.source!r}.")

    try: 
        while True:
            # videoCaptureFeed = False if no frame is detected
            videoCaptureFeed, frame = videoCapture.read()

            if not videoCaptureFeed:
                print("No more frames from the source.")

            # Scale the height by the same factor as the width 
            # frame.shape = [height, width, colours]
            scale = DETECT_W / frame.shape[1]
            frame = cv2.resize(frame, (DETECT_W, int(frame.shape[0] * scale)))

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