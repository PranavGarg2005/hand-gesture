"""
Hand Gesture Recognizer using OpenCV
--------------------------------------
Intermediate-level computer vision project.

How it works:
1. Capture webcam frames and define a Region of Interest (ROI) box.
2. Segment skin color in the ROI using the YCrCb color space (robust to
   lighting changes compared to plain HSV skin detection).
3. Clean up the mask with morphological operations.
4. Find the largest contour (assumed to be the hand).
5. Compute the convex hull and convexity defects of that contour.
6. Count "defects" that look like the valleys between fingers using
   the law of cosines to filter by angle -> finger count.
7. Map finger count to a gesture label and display it live.

Controls:
- Place your hand inside the green ROI box.
- Press 'b' to (re)capture the background/calibrate skin sampling area.
- Press 'q' to quit.

Requirements:
    pip install opencv-python numpy
"""

import cv2
import numpy as np
import math

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ROI_TOP, ROI_BOTTOM = 50, 350
ROI_LEFT, ROI_RIGHT = 350, 650

GESTURE_NAMES = {
    0: "Fist",
    1: "One",
    2: "Two",
    3: "Three",
    4: "Four",
    5: "Open Palm",
}


def get_skin_mask(roi):
    """Segment skin-colored pixels in the ROI using YCrCb thresholds."""
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)

    # Typical skin range in YCrCb. Works reasonably across skin tones and
    # is more lighting-invariant than raw HSV/RGB thresholds.
    lower = np.array([0, 135, 85], dtype=np.uint8)
    upper = np.array([255, 180, 135], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)

    # Clean up noise
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.erode(mask, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=2)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    return mask


def largest_contour(mask):
    """Return the largest contour in the mask, or None if nothing found."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 3000:  # ignore tiny noise blobs
        return None
    return contour


def count_fingers(contour, roi):
    """
    Count raised fingers using convexity defects.

    For each defect (a 'valley' between two fingers), we compute the
    triangle formed by the start point, end point, and the defect's
    farthest point. If the angle at the farthest point is <= 90 degrees,
    it's likely a valley between two fingers (not just hand-contour noise).
    """
    hull_indices = cv2.convexHull(contour, returnPoints=False)
    if hull_indices is None or len(hull_indices) < 3:
        return 0

    defects = cv2.convexityDefects(contour, hull_indices)
    if defects is None:
        return 0

    finger_gaps = 0
    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]
        start = tuple(contour[s][0])
        end = tuple(contour[e][0])
        far = tuple(contour[f][0])

        # Triangle side lengths
        a = math.dist(start, end)
        b = math.dist(start, far)
        c = math.dist(end, far)

        if b * c == 0:
            continue

        # Law of cosines -> angle at the "far" (valley) point
        angle = math.acos(max(-1.0, min(1.0, (b ** 2 + c ** 2 - a ** 2) / (2 * b * c))))
        angle_deg = math.degrees(angle)

        # A real finger-valley is a sharp angle and reasonably deep
        if angle_deg <= 90 and d > 10000:
            finger_gaps += 1
            cv2.circle(roi, far, 5, (0, 0, 255), -1)

    # N valleys between fingers roughly corresponds to N+1 raised fingers
    fingers = finger_gaps + 1 if finger_gaps > 0 else 0
    return min(fingers, 5)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open webcam. Check your camera connection/permissions.")
        return

    print("Press 'q' to quit. Place your hand inside the green box.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)  # mirror for natural interaction
        cv2.rectangle(frame, (ROI_LEFT, ROI_TOP), (ROI_RIGHT, ROI_BOTTOM), (0, 255, 0), 2)
        roi = frame[ROI_TOP:ROI_BOTTOM, ROI_LEFT:ROI_RIGHT]

        mask = get_skin_mask(roi)
        contour = largest_contour(mask)

        gesture_text = "No hand detected"
        finger_count = -1

        if contour is not None:
            hull = cv2.convexHull(contour)
            cv2.drawContours(roi, [contour], -1, (255, 0, 0), 2)
            cv2.drawContours(roi, [hull], -1, (0, 255, 255), 2)

            finger_count = count_fingers(contour, roi)
            gesture_text = GESTURE_NAMES.get(finger_count, f"{finger_count} fingers")

        # Overlay results
        cv2.putText(frame, f"Gesture: {gesture_text}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        if finger_count >= 0:
            cv2.putText(frame, f"Fingers: {finger_count}", (10, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow("Hand Gesture Recognizer - Frame", frame)
        cv2.imshow("Skin Mask (ROI)", mask)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()