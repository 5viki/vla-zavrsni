import cv2

cap = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"GBRG"))
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 30)
cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)  # Return raw 8-bit Bayer array

while True:
    ok, raw = cap.read()
    if not ok:
        print("Frame grab failed")
        break
    # OpenCV's Bayer naming is inverted relative to V4L2; if red/blue look swapped, use COLOR_BayerGB2BGR
    bgr = cv2.cvtColor(raw, cv2.COLOR_BayerGR2BGR)
    cv2.imshow("DFK AFUX178-M12", bgr)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()