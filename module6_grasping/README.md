# Module 6 — Grasping (code kit)

Your code: `grasping.py` (TODO 1–8). Everything else is given.

Copy your earlier modules' files into this folder:
    cp ../module4_perception/{perception.py,detect.py,perceive.py,moveit_client.py,cell_scene.py} .
(`scene_sim.py` here is the Module 5 version: it can render from any camera pose.)

| file | what it is |
|---|---|
| grasping.py | YOUR code: grasp frame, box/cylinder grasps, antipodal test, 2.5-D sampler, collision count, score, suction check, tool0 targets |
| test_grasping.py | 14 tests: `python3 -m pytest test_grasping.py -v` |
| grasp_planner.py | the pipeline: detect -> candidates -> collision filter -> rank -> suction |
| grasp_scene.py | one scene: ranked grasps printed + drawn to a PNG |
| evaluate_grasps.py | 20 scenes: is the best grasp actually good, checked against the true geometry |
| plan_grasp.py | ROS: camera -> grasps -> gripper model in MoveIt -> IK -> pick into bin A |
