"""Demonstration recorder GUI writing a LeRobotDataset (see README)."""
import argparse
import threading
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

import config as C
from cameras import close_all, open_all
from teleop_core import build_teleop, shutdown
from ur3_common import DigitalInputEdges

JOINTS = [f"joint_{i}" for i in range(6)]


def dataset_features(cam_names):
    feats = {
        "observation.state": {"dtype": "float32", "shape": (7,), "names": JOINTS + ["gripper"]},
        "action": {"dtype": "float32", "shape": (7,), "names": JOINTS + ["gripper"]},
        "tcp_pose": {"dtype": "float32", "shape": (6,), "names": ["x", "y", "z", "rx", "ry", "rz"]},
        "target_tcp_pose": {"dtype": "float32", "shape": (6,), "names": ["x", "y", "z", "rx", "ry", "rz"]},
        "droid_action": {"dtype": "float32", "shape": (7,),
                         "names": ["vx", "vy", "vz", "wx", "wy", "wz", "gripper"]},
    }
    for n in cam_names:
        feats[f"observation.images.{n}"] = {
            "dtype": "video", "shape": (C.CAMERA_HEIGHT, C.CAMERA_WIDTH, 3),
            "names": ["height", "width", "channels"],
        }
    return feats


def open_dataset(args, cam_names):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    threads = C.IMAGE_WRITER_THREADS_PER_CAMERA * len(cam_names)
    if args.resume:
        ds = LeRobotDataset.resume(args.repo_id, root=C.DATASET_ROOT, image_writer_threads=threads,
                                   streaming_encoding=args.streaming)
    else:
        ds = LeRobotDataset.create(args.repo_id, fps=C.DATASET_FPS, features=dataset_features(cam_names),
                                   root=C.DATASET_ROOT, robot_type=C.ROBOT_TYPE, use_videos=True,
                                   image_writer_threads=threads, streaming_encoding=args.streaming)
    return ds


class Recorder:
    IDLE, RECORDING, SAVING = "idle", "recording", "saving"

    def __init__(self, teleop, cams, dataset, task):
        self.teleop, self.cams, self.ds = teleop, cams, dataset
        self.task = task
        self.state = self.IDLE
        self.n_frames = 0
        self.ep_t0 = 0.0
        self.stale_frames = 0
        self.saved = dataset.meta.total_episodes
        self.message = "ready"
        self.latest = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._cmd = []

    # --- commands from any thread
    def command(self, c):
        with self._lock:
            self._cmd.append(c)

    def stop(self):
        self._stop.set()

    # --- recording thread
    def run(self):
        period = 1.0 / C.DATASET_FPS
        next_t = time.perf_counter()
        di = DigitalInputEdges(self.teleop.rtde_r)
        while not self._stop.is_set():
            self._handle_inputs(di)
            try:
                frames = {n: cam.read_latest(max_age_ms=int(3 * 1000 / C.CAMERA_FPS)) for n, cam in self.cams.items()}
                self.latest = frames
            except TimeoutError:
                frames = None
                if self.state == self.RECORDING:
                    self.stale_frames += 1
            if self.state == self.RECORDING and frames is not None:
                self._add_frame(frames)
                if time.monotonic() - self.ep_t0 > C.MAX_EPISODE_S:
                    self.message = "max episode length reached - saving"
                    self._save()
            next_t += period
            sleep = next_t - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                next_t = time.perf_counter()     # fell behind, do not try to catch up

    def _handle_inputs(self, di):
        fired = di.poll()
        events = set(self.teleop.pop_events())
        with self._lock:
            cmds, self._cmd = self._cmd, []
        if C.DI_START in fired or C.START_BUTTON in events:
            cmds.append("start")
        if C.DI_SAVE in fired or C.SUCCESS_BUTTON in events:
            cmds.append("save")
        if C.DI_ABORT in fired:
            cmds.append("abort")
        if C.FAILURE_BUTTON in events:
            cmds.append("discard")
        for c in cmds:
            if c == "start" and self.state == self.IDLE:
                self.teleop.enable()
                self.n_frames, self.stale_frames = 0, 0
                self.ep_t0 = time.monotonic()
                self.state = self.RECORDING
                self.message = f"recording episode {self.saved}"
            elif c == "save" and self.state == self.RECORDING:
                self._save()
            elif c in ("discard", "abort") and self.state == self.RECORDING:
                self.ds.clear_episode_buffer()
                self.state = self.IDLE
                self.message = "episode discarded"
                if c == "abort":
                    self.teleop.disable()
                self._after_episode()
            elif c == "abort":
                self.teleop.disable()
                self.message = "aborted - teleop disabled"
            elif c == "toggle_enable":
                s = self.teleop.get_status()
                self.teleop.disable() if s.get("enabled") else self.teleop.enable()
            elif c == "home" and self.state != self.RECORDING:
                self.teleop.request_home()

    def _add_frame(self, frames):
        s = self.teleop.get_status()
        if not s:
            return
        target_q = np.array(self.teleop.rtde_r.getTargetQ(), dtype=np.float32)
        grip = np.float32(1.0 if s["gripper_closed"] else 0.0)
        frame = {
            "observation.state": np.append(s["q"].astype(np.float32), grip),
            "action": np.append(target_q, grip),
            "tcp_pose": s["tcp"].astype(np.float32),
            "target_tcp_pose": s["cmd_tcp"].astype(np.float32),
            "droid_action": s["extra_action"].astype(np.float32),
            "task": self.task,
        }
        for n, img in frames.items():
            frame[f"observation.images.{n}"] = img
        self.ds.add_frame(frame)
        self.n_frames += 1

    def _save(self):
        if self.n_frames < 2:
            self.ds.clear_episode_buffer()
            self.state = self.IDLE
            self.message = "episode too short - discarded"
            return
        self.state = self.SAVING
        self.message = f"saving episode {self.saved} ({self.n_frames} frames)..."
        self.teleop.disable()
        self.ds.save_episode()          # encodes video; blocks this thread only
        self.saved += 1
        self.state = self.IDLE
        warn = f" | {self.stale_frames} stale camera ticks skipped" if self.stale_frames else ""
        self.message = f"saved episode {self.saved - 1}{warn}"
        self._after_episode()

    def _after_episode(self):
        if C.AUTO_HOME_AFTER_EPISODE:
            self.teleop.request_home()


class RecorderGUI:
    def __init__(self, rec: Recorder):
        self.rec = rec
        self.root = tk.Tk()
        self.root.title("UR3 demo recorder")
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

        top = ttk.Frame(self.root, padding=6)
        top.pack(fill="x")
        ttk.Label(top, text="Task:").pack(side="left")
        self.task_var = tk.StringVar(value=rec.task)
        e = ttk.Entry(top, textvariable=self.task_var, width=70)
        e.pack(side="left", padx=4)
        e.bind("<Return>", lambda _: self.root.focus())
        ttk.Button(top, text="Set task", command=self._set_task).pack(side="left")

        cams = ttk.Frame(self.root, padding=6)
        cams.pack()
        self.cam_labels = {}
        for n in rec.cams:
            f = ttk.Frame(cams)
            f.pack(side="left", padx=3)
            ttk.Label(f, text=n).pack()
            lbl = ttk.Label(f)
            lbl.pack()
            self.cam_labels[n] = lbl

        btns = ttk.Frame(self.root, padding=6)
        btns.pack()
        for text, cmd in (("Enable/Disable [e]", "toggle_enable"), ("Start [Space]", "start"),
                          ("Save [s]", "save"), ("Discard [d]", "discard"),
                          ("Home [h]", "home"), ("ABORT [Esc]", "abort")):
            ttk.Button(btns, text=text, command=lambda c=cmd: rec.command(c)).pack(side="left", padx=3)

        self.status = tk.StringVar()
        self.big = tk.StringVar()
        self.big_label = tk.Label(self.root, textvariable=self.big, font=("Helvetica", 20, "bold"))
        self.big_label.pack()
        ttk.Label(self.root, textvariable=self.status, font=("Courier", 11)).pack(pady=4)

        keymap = {"<space>": "start", "s": "save", "d": "discard", "e": "toggle_enable", "h": "home",
                  "<Escape>": "abort"}
        for k, c in keymap.items():
            self.root.bind(k, lambda ev, c=c: self._key(ev, c))
        self.root.bind("p", lambda ev: self._key(ev, "precision"))
        self.root.after(100, self._tick)

    def _key(self, ev, c):
        if isinstance(ev.widget, (tk.Entry, ttk.Entry)):
            return                      # typing in the task box
        if c == "precision":
            self.rec.teleop.quest.precision = not self.rec.teleop.quest.precision
        else:
            self.rec.command(c)

    def _set_task(self):
        if self.rec.state != Recorder.RECORDING:
            self.rec.task = self.task_var.get().strip() or self.rec.task
            self.rec.message = f"task set: {self.rec.task}"
        self.root.focus()

    def _tick(self):
        for n, img in list(self.rec.latest.items()):
            small = cv2.resize(img, (320, 240), interpolation=cv2.INTER_AREA)
            photo = ImageTk.PhotoImage(Image.fromarray(small))
            self.cam_labels[n].configure(image=photo)
            self.cam_labels[n].image = photo
        s = self.rec.teleop.get_status()
        r = self.rec
        colour = {"idle": "black", "recording": "red", "saving": "orange"}[r.state]
        dur = time.monotonic() - r.ep_t0 if r.state == Recorder.RECORDING else 0.0
        self.big.set(f"{r.state.upper()}  ep {r.saved}  {dur:5.1f}s  {r.n_frames if r.state != 'idle' else 0} fr")
        self.big_label.configure(fg=colour)
        if s:
            self.status.set(
                f"{s['method']} | teleop {'ON ' if s['enabled'] else 'OFF'} | clutch {int(s['engaged'])} | "
                f"tracked {int(s['tracked'])} | {'PRECISION' if s['precision'] else 'normal'} x{s['scale']:.2f} | "
                f"limit {s['limit']} | gripper {'closed' if s['gripper_closed'] else 'open'} | "
                f"loop {s.get('loop_hz', 0):.0f} Hz | robot prog {'OK' if s['prog_running'] else 'STOPPED'}\n"
                f"{r.message}")
        self.root.after(int(1000 / C.PREVIEW_HZ), self._tick)

    def quit(self):
        self.rec.stop()
        self.root.quit()

    def mainloop(self):
        self.root.mainloop()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["position", "droid"], default="position")
    ap.add_argument("--task", default=C.DEFAULT_TASK)
    ap.add_argument("--repo-id", default=C.DATASET_REPO_ID)
    ap.add_argument("--resume", action="store_true", help="append to an existing dataset")
    ap.add_argument("--streaming", action="store_true", help="encode video while recording (faster saves)")
    args = ap.parse_args()

    if C.DATASET_FPS != C.CAMERA_FPS:
        raise SystemExit("DATASET_FPS must equal CAMERA_FPS")
    if args.method == "position":
        from teleop_ur3_quest3 import PositionTeleop as Teleop
    else:
        from teleop_droid_ur3 import DroidTeleop as Teleop

    cams = open_all()
    teleop = oculus = ds = None
    stop_teleop = threading.Event()
    try:
        ds = open_dataset(args, list(cams))
        teleop, oculus = build_teleop(Teleop)
        th_tel = threading.Thread(target=teleop.run, args=(stop_teleop,), daemon=True)
        th_tel.start()
        rec = Recorder(teleop, cams, ds, args.task)
        th_rec = threading.Thread(target=rec.run, daemon=True)
        th_rec.start()
        RecorderGUI(rec).mainloop()
        rec.stop()
        th_rec.join(timeout=60.0)        # lets a running save finish
        if rec.state == Recorder.RECORDING:
            ds.clear_episode_buffer()
    finally:
        stop_teleop.set()
        time.sleep(0.2)
        if ds is not None:
            ds.finalize()                # required, otherwise the parquet files are invalid
        if teleop is not None:
            shutdown(teleop, oculus)
        close_all(cams)
        print("Recorder closed.")


if __name__ == "__main__":
    main()
