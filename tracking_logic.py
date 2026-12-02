"""Tracking logic for the human detector prototype

This file uses no external libraries so it can easily be translated to C++
when testing human detection on an Arduino/XIAO
"""

SCORE_MIN = 0.5 # The minimum a detection must score to be kept
SECTIONS = 3 # How many vertical sections the frame will be split into
SECTION_NAMES = ["Left", "Centre", "Right"]
SECTION_ANGLES = [135, 90, 45] # Servo angles for each vertical section
FRAMES_TO_SWITCH = 2 # How many frames a section is required to detect a human before switching

def keep_confident(boxes, score_min=SCORE_MIN):
    """Drop detections the model is not confident about"""
    return [b for b in boxes if b[4] >= score_min]

def overlap(x, w, left, right):
    """How many pixels of the span x to x + w fall inside the span of left to right"""
    return max(0, min(x + w, right) - max(x, left))

def section_bounds(s, frame_w, sections=SECTIONS):
    """Get the left and right pixel edges of section s"""
    return s * frame_w // sections, (s + 1) * frame_w // sections

def section_totals(boxes, frame_w, sections=SECTIONS):
    """Get the area of a person (box area) that falls inside each section"""
    totals = [0] * sections
    for x, y, w, h, score in boxes:
        for s in range(sections):
            left, right = section_bounds(s, frame_w, sections)
            totals[s] += overlap(x, w, left, right) * h
    return totals

def best_section(boxes, frame_w, score_min=SCORE_MIN, sections=SECTIONS):
    """Get the section containing the most valid detections, or none if there are none"""
    boxes = keep_confident(boxes, score_min)
    if not boxes:
        return None
    totals = section_totals(boxes, frame_w, sections)
    return totals.index(max(totals))

class SectionTracker:
    """Decides which section the display should face
    
    The display only moves after a new section has won FRAMES_TO_SWITCH frames in a row.
    This should prevent the servo from switching erratically.
    """

    def __init__(self, start=1, frames_to_switch=FRAMES_TO_SWITCH):
        self.current = start
        self.candidate = None
        self.count = 0
        self.frames_to_switch = frames_to_switch

    def update(self, section):
        # Check if there is a new detection outside of the current section the camera is looking at
        if section is None or section == self.current:
            self.candidate, self.count = None, 0
            return self.current

        # Check if the detection is in the same section as last time
        if section == self.candidate:
            self.count += 1
        else:
            self.candidate, self.count = section, 1

        # Check if a detection has been detected enough times to beat the frames to switch requirement
        if self.count >= self.frames_to_switch:
            self.current, self.candidate, self.count = section, None, 0

        return self.current
