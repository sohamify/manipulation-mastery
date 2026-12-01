# Module 5 — Hand-eye calibration (code kit)

Your code: `handeye.py` (TODO 1–6). Everything else is given.

From Module 4, copy into this folder (your versions):
    cp ../module4_perception/{perception.py,detect.py,perceive.py,moveit_client.py} .
(`scene_sim.py` here replaces Module 4's: it can now render from any camera pose.)

| file | what it is |
|---|---|
| handeye.py | YOUR solvers: log map, Kabsch, shortcut, motion pairs, AX = XB, marker, residuals |
| test_handeye.py | 18 tests: `python3 -m pytest test_handeye.py -v` |
| ur5e_fk.py | UR5e FK (same chain as Module 1) |
| calib_sim.py | the simulated cell: hidden camera error, marker, pose sampling, noisy measurements |
| run_calibration.py | experiments + writes calibration.json |
| perception_check.py | Module 4 detection before vs after calibration (no ROS) |
| collect_samples.py | ROS: moves the simulated UR5e through calibration poses, records TF |
| fake_camera_m5.py | ROS: badly mounted camera; publishes nominal or calibrated TF |
