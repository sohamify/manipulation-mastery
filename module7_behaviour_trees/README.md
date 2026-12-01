# Module 7 — Behaviour trees (code kit)

Your code: `bt_core.py` (TODO 1–4: the tick rules) and `order_tree.py` (TODO 5: the tree).

| file | what it is |
|---|---|
| bt_core.py | YOUR engine: Sequence, ReactiveSequence, Fallback, Retry, Timeout, Inverter (+ given Node, Action, Condition, RepeatUntil, Tree) |
| order_tree.py | YOUR order-fulfilment tree (`build_tree`); `build_script` = the Module 3–6 way, for comparison |
| leaves.py | the leaves: Perceive, ChooseTarget, PlanGrasps, GraspJaw/Suction, Holding?, PlaceInBin, ... |
| cell_sim.py | a simulated cell + fault injector (slips, drops, failed grasps, merged blobs, missing items) |
| run_order.py | run orders on the simulated cell: one traced, or hundreds for statistics |
| test_bt.py | 16 tests: `python3 -m pytest test_bt.py -v` |
| ros_cell.py, run_order_ros.py | the SAME tree on your simulated UR5e |
| fake_camera_m7.py | Module 5's camera, but picked items leave the tote |

For the ROS step, copy into this folder:
    cp ../module6_grasping/{grasping.py,grasp_planner.py,plan_grasp.py,scene_sim.py} .
    cp ../module4_perception/{perception.py,detect.py,perceive.py,moveit_client.py,cell_scene.py} .
    cp ../module5_handeye/{fake_camera_m5.py,calib_sim.py,ur5e_fk.py,calibration.json} .
