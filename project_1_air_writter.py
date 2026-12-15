import cv2
import numpy as np
import trimesh
from collections import deque

# ---------------- CONFIG ----------------
LOWER_COLOR = np.array([100, 150, 50])   # Blue object
UPPER_COLOR = np.array([140, 255, 255])
DRAW_BUFFER = 1000

points = deque(maxlen=DRAW_BUFFER)
rotation = 0

cap = cv2.VideoCapture(0)

def generate_mesh(pts):
    if len(pts) < 20:
        return None
    arr = np.array(pts)
    arr = np.hstack((arr, np.zeros((arr.shape[0], 1))))
    return trimesh.points.PointCloud(arr).convex_hull

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    mask = cv2.inRange(hsv, LOWER_COLOR, UPPER_COLOR)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) > 500:
            (x, y), radius = cv2.minEnclosingCircle(c)
            points.append((x / frame.shape[1], y / frame.shape[0]))
            cv2.circle(frame, (int(x), int(y)), int(radius), (0, 255, 255), 2)

    for i in range(1, len(points)):
        p1 = (int(points[i-1][0]*frame.shape[1]), int(points[i-1][1]*frame.shape[0]))
        p2 = (int(points[i][0]*frame.shape[1]), int(points[i][1]*frame.shape[0]))
        cv2.line(frame, p1, p2, (0, 255, 255), 2)

    cv2.putText(frame, "Move blue object to draw | E=Export | C=Clear | ESC=Exit",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

    cv2.imshow("Iron Man Air Holo-Modeler (CV Mode)", frame)

    key = cv2.waitKey(1)
    if key == ord('e'):
        mesh = generate_mesh(points)
        if mesh:
            mesh.export("ironman_armor.stl")
            print("STL exported")
    elif key == ord('c'):
        points.clear()
    elif key == 27:
        break

cap.release()
cv2.destroyAllWindows()
