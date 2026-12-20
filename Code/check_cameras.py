"""Camera bring-up and checks (see README)."""
import argparse
import os
import time

import cv2
import numpy as np

import config as C
from cameras import close_all, open_all


def list_devices():
    print("== RealSense ==")
    try:
        from lerobot.cameras.realsense import RealSenseCamera
        for c in RealSenseCamera.find_cameras():
            print(" ", c.get("name"), "serial:", c.get("id"), "usb_type:", c.get("usb_type_descriptor"))
    except Exception as exc:
        print("  pyrealsense2 not available:", exc)
    print("== Imaging Source (IC4) ==")
    try:
        import imagingcontrol4 as ic4
        ic4.Library.init()
        for d in ic4.DeviceEnum.devices():
            print(f"  {d.model_name} serial: {d.serial}")
    except Exception as exc:
        print("  imagingcontrol4 not available:", exc)
    print("== OpenCV / V4L2 (UVC devices; RealSense also show up here, ignore them) ==")
    try:
        from lerobot.cameras.opencv import OpenCVCamera
        for c in OpenCVCamera.find_cameras():
            print(" ", c.get("id"), c.get("name"))
    except Exception as exc:
        print("  ", exc)


def tile(frames):
    imgs = [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in frames.values()]
    for img, name in zip(imgs, frames):
        cv2.putText(img, name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    return np.hstack(imgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--snap", action="store_true")
    ap.add_argument("--fps", type=float, default=0.0, help="seconds of fps measurement")
    a = ap.parse_args()

    if a.list:
        list_devices()
        return

    cams = open_all()
    try:
        if a.snap:
            os.makedirs("camera_snaps", exist_ok=True)
            for name, cam in cams.items():
                cv2.imwrite(f"camera_snaps/{name}.png", cv2.cvtColor(cam.read_latest(), cv2.COLOR_RGB2BGR))
            print("saved to camera_snaps/")
        if a.fps > 0:
            last = {n: None for n in cams}
            count = {n: 0 for n in cams}
            t0 = time.monotonic()
            while time.monotonic() - t0 < a.fps:
                for n, cam in cams.items():
                    f = cam.read_latest(max_age_ms=1000)
                    if last[n] is None or f is not last[n]:
                        count[n] += 1
                        last[n] = f
                time.sleep(0.002)
            for n in cams:
                fps = count[n] / a.fps
                flag = "OK" if fps >= 0.9 * C.CAMERA_FPS else "LOW - check USB controller / cable"
                print(f"{n:6s}: {fps:5.1f} fps  {flag}")
        if a.preview:
            print("press q in the window to quit")
            while True:
                frames = {n: cam.read_latest(max_age_ms=1000) for n, cam in cams.items()}
                cv2.imshow("cameras", tile(frames))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            cv2.destroyAllWindows()
    finally:
        close_all(cams)


if __name__ == "__main__":
    main()
