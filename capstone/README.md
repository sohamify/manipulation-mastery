# Order-fulfilment picking cell (UR5e, ROS 2 Jazzy, MoveIt 2)

*Capstone of a 9-module manipulation course. Fill this in as you go: it is deliverable C5.*

## What it does
A simulated UR5e picks catalogue items (boxes, cylinders) from a cluttered tote into per-order
bins, from an order queue. Each order ends FULFILLED, PARTIAL (shortage reported) or FAILED
(escalated). Every decision is logged; `report.py` turns the log into the numbers below.

## Architecture
(Your diagram: order queue -> behaviour tree -> perceive / plan grasp / move -> UR5e + camera.)

## Results (my laptop: WSL2, 8 GB, GTX 1650)
| Metric | Module 7 | Capstone | Target |
|---|---|---|---|
| Time per picked item, separated tote | | | <= 15 s |
| Grasp planning per item | | | <= 1.5 s |
| Items found correctly, touching totes | | | >= 98 % |
| Robot's count != bin | | | 0 |
| Orders with the right outcome label | | | 100 % |

## How to run
    ros2 launch ./cell.launch.py
    python3 run_queue.py --cell ros --log run.jsonl
    python3 report.py run.jsonl

## What broke, and what I learned
(The part readers remember.)

## Code kit (course files)
| file | what it is |
|---|---|
| split.py | YOUR C3 code: count items, k-means, validate a split |
| heightmap.py | YOUR C2 code: height map, collision check |
| capstone_tree.py | YOUR C1/C2 code: the tuned order tree, outcome labels |
| fast_planner.py | the Module 6 planner with your height map and a grid de-duplication |
| capstone_leaves.py | leaves that changed: cached Perceive, per-order bin, no return to READY |
| cap_cell_sim.py, tote.py | simulated cell with two bins; fuller totes |
| run_queue.py, report.py | run an order queue (sim or ROS) and report on its log |
| check_split.py, evaluate_capstone.py | offline checks for C3 and the grasp planner |
| cap_ros_cell.py, fake_camera_m8.py, cell.launch.py | the ROS side: cell, camera with drops, one-command launch |
| detect.py | Module 4's detect(), now also returning point colours (replaces yours) |
| test_capstone.py | 11 tests |
