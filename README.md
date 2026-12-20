# Empirical Evaluation of Vision-Language-Action Policies for Mechanical Assembly

## Primary Goals:
 - Train and/or Fine-Tune numerous Vision-Language-Action policies (SmolVLA, Pi0.5, OpenVLA+OFT, BitVLA) on sequential mechanical assembly tasks not present in pre-training data.
 - Design and fabricate a testing environment that enables a single manipulator to perform positioning, orientation and insertion, with the spirit of the tasks intact.
 - Choose, implement and tune teleoperation methods and camera placement for demonstration recording.
 - Record clean LeRobot Datasets with a sufficient number of demonstration episodes. Expand with simulated demonstrations and evaluate effects.
 - Measure task completion (success rate), out-of-domain capabilities (working with similar but unseen test subjects, completing two sets of tasks while being trained for one) and identify failure modes.

### Secondary goals / Expansions
 - Simulated data in datasets
 - Less-adapted tasks (with more precision necesarry)
 - Multi-embodiment training & evaluation (+ KUKA iiwa)


## Hardware

PC: Ubuntu 22.04 with RTX Quadro 5000 (Turing, 16GB VRAM)
Robot: UR3 CB3.1, Polyscope 3.12.1.
Cameras: 
 - 1x Imaging Source DFK (Top-down)
 - 2x Intel Realsense D435i (Wrist, Side)

SCHUNK PGP-Plus-P-64 Pneumatic Parallel Gripper
Custom Fingers (GripperRigid.SLDPRT)

...

