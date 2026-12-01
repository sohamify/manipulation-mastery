# Manipulation Mastery: a UR5e order-picking cell built from first principles

**ROS 2 Jazzy · MoveIt 2 · Gazebo · Python / NumPy · C++ (ros2_control)**, running on Windows 11 + WSL2 (Ubuntu 24.04)

This repository is the whole path from "what is a rotation matrix?" to a **simulated robot cell that fulfils customer orders on its own**.
A UR5e arm looks into a cluttered tote with a (simulated) RGB‑D camera, finds the catalogue items, plans grasps, picks them with a jaw gripper or a suction cup, drops them into the right order bin, and recovers when things go wrong: slips, drops, missing stock, touching items.

I built it in nine stages: seven modules, a capstone, and a final module that puts the arm on a **mobile base**. The base drives to a station, parks (never exactly), finds the tote again with a wrist camera, picks, and delivers. Each stage adds one layer of the robotics stack, and I wrote the core maths myself (NumPy only, no `scipy.spatial.transform`, no `tf_transformations`) before handing it to ROS.

![Capstone cell in RViz: UR5e, tote, bins A and B](docs/images/Screenshot%202026-12-01%20124729.png)
*The finished capstone cell in RViz: UR5e on the table, the tote in front, order bins A and B left and right.*

> 🎥 **Capstone demo video:** [`docs/videos/capstone_order_queue.mp4`](docs/videos/capstone_order_queue.mp4): a full order queue running on the simulated UR5e.

---

## Table of contents

1. [Results at a glance](#1-results-at-a-glance)
2. [System architecture](#2-system-architecture)
3. [Setting up the environment](#3-setting-up-the-environment)
4. [Repository layout](#4-repository-layout)
5. [Module 1: Kinematics](#5-module-1-kinematics-transforms-fk-jacobian-ik)
6. [Module 2: Control](#6-module-2-control-trajectories-pid-and-a-real-time-controller)
7. [Module 3: Motion planning](#7-module-3-motion-planning-with-moveit-2)
8. [Module 4: Perception](#8-module-4-perception-rgb-d-to-object-poses)
9. [Module 5: Hand-eye calibration](#9-module-5-hand-eye-calibration)
10. [Module 6: Grasping](#10-module-6-grasp-planning)
11. [Module 7: Behaviour trees](#11-module-7-behaviour-trees)
12. [Capstone: the order-fulfilment cell](#12-capstone-the-order-fulfilment-cell)
13. [Module 9: Mobile manipulation](#13-module-9-mobile-manipulation-park-look-pick-deliver)
14. [Testing](#14-testing)
15. [What broke, and what I learned](#15-what-broke-and-what-i-learned)
16. [Media index](#16-media-index)

---

## 1. Results at a glance

| What | Result |
|---|---|
| Unit tests (9 suites, all written against worked examples) | **150 / 150 passing** |
| IK success on 100 random reachable UR5e poses | 72 % single seed → **97 %** with random restarts |
| MoveIt planning success (50 random collision-free goals, cell scene loaded) | OMPL RRTstar **100 %**, STOMP 98 %, Pilz PTP 96 % |
| Object position error from the depth camera (50 noisy scenes, 150 items) | median **0.55 mm**, 95th pct 0.91 mm, yaw 0.21° mean |
| Touching items found, Module 4 detector → capstone splitter (234 items) | 59–78 % → **100 %**, 0 wrong detections |
| Camera mis-mount recovered by hand-eye calibration (hidden 20 mm, 3°) | to **1.50 mm, 0.16°** |
| Perception error before → after calibration | **45.8 mm → 1.7 mm** median |
| Orders correctly fulfilled with realistic faults: scripted pipeline vs behaviour tree | **29 % → 97.5 %**, 0 bookkeeping errors |
| Capstone throughput (simulated cell, realistic faults) | 19.9 s → **12.4 s per item** (183 → **292 picks/hour**) |
| Capstone: robot's count disagrees with the bin | **0 / 100** order queues |
| Module 9: wrist-camera calibration on the Gazebo arm (hidden 4 mm, 1.5°) | to **2.2 mm, 0.03–0.05°** (wrong pair order: 784 mm) |
| Module 9: picks after parking with 1.5 cm / 1° error, Gazebo UR5e | **9 / 10** GOOD with the camera-corrected tote vs 6 / 10 without |
| Module 9: tote re-found by the wrist camera after parking (10 parks, Gazebo) | median **1.4 mm / 0.2°** off the true tote, worst 6.4 mm / 4.5° |
| Module 9: fetch mission, batching 5 items per trip vs 1 | 107 s → **26 s per item** |

All numbers come from the scripts in this repo; section by section below shows exactly which command produced each one.

---

## 2. System architecture

![Capstone architecture](docs/images/capstone_cell_architecture.png)

The capstone is literally the seven modules stacked:

| Layer | Question it answers | Module |
|---|---|---|
| **Order queue** | What should be in which bin? | Capstone |
| **Order tree** (behaviour tree) | What do I do next, and what if that fails? | 7 |
| **Perceive** | Where are the items, in the robot's frame? | 4 (detection) + 5 (calibrated camera) |
| **Plan grasp** | Where do I put the fingers / the cup? | 6 |
| **Move** | How do I get there without hitting anything, smoothly? | 1 (kinematics), 2 (control), 3 (planning) |
| **Cell** | Simulated UR5e (Gazebo + ros2_control), MoveIt 2, a simulated RGB-D camera, tote, bins A and B | all |

Every behaviour-tree leaf talks to the cell through one small interface (`start_perceive / start_plan / start_grasp / start_place / start_recover / poll / cancel / holding`).
That interface has two implementations: a pure-Python **simulated cell with a fault injector** (thousands of orders in seconds, for statistics) and the **ROS cell** that drives the real Gazebo UR5e through MoveIt. **The same tree runs on both.**

---

## 3. Setting up the environment

I developed everything on a Windows 11 laptop (8 GB RAM, GTX 1650) inside **WSL2**, editing in VS Code connected to WSL.

### 3.1 WSL2 + Ubuntu 24.04

```powershell
# Windows PowerShell (admin)
wsl --install -d Ubuntu-24.04
```

WSLg gives Linux GUI apps (RViz, Gazebo) a window on the Windows desktop, so nothing else is needed for graphics.

### 3.2 ROS 2 Jazzy, the UR stack and MoveIt 2

```bash
# inside Ubuntu 24.04: ROS 2 Jazzy from the official apt repository (docs.ros.org/en/jazzy/Installation)
sudo apt install ros-jazzy-desktop ros-dev-tools

# Universal Robots description/driver, the Gazebo simulation, and MoveIt 2
sudo apt install ros-jazzy-ur ros-jazzy-ur-simulation-gz ros-jazzy-ur-moveit-config ros-jazzy-moveit

echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc
```

### 3.3 Python dependencies

```bash
sudo apt install python3-numpy python3-scipy python3-matplotlib python3-pytest
```

The maths modules use **only NumPy** (SciPy appears in two places: `ndimage.maximum_filter` for the height map and an HSV conversion for colours).

### 3.4 The three terminals I used for every ROS step

```bash
# T1: simulated UR5e in Gazebo with ros2_control
ros2 launch ur_simulation_gz ur_sim_control.launch.py ur_type:=ur5e

# T2: MoveIt 2 + RViz (MotionPlanning panel)
ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true launch_rviz:=true

# T3: the module's script, run from inside the module folder
cd ~/manipulation-mastery/moduleN_xxx && python3 <script>.py
```

In the capstone these are folded into one launch file (`capstone/cell.launch.py`).

![VS Code with three WSL terminals: Gazebo controller, move_group, and the fake camera](docs/images/Screenshot%202026-12-01%20083033.png)
*My working setup: VS Code on Windows, connected to WSL. Left terminal: Gazebo's `scaled_joint_trajectory_controller` accepting goals; middle: MoveIt `move_group` executing trajectories; right: the fake camera reporting items leaving the tote.*

---

## 4. Repository layout

```
manipulation-mastery/
├── module1_kinematics/       transforms, URDF parsing, FK, Jacobian, damped-least-squares IK
├── module2_control/          trajectories, PID simulator, tracking analysis, C++ ros2_control plugin
│   └── quintic_goal_controller/   the C++ controller package
├── module3_planning/         RRT-Connect toy planner, MoveIt client, planner benchmark, pick sequence
├── module4_perception/       synthetic RGB-D camera, RANSAC / PCA / min-area-rect / Kabsch, detect()
├── module5_handeye/          AX = XB and Kabsch calibration, simulated mis-mounted camera
├── module6_grasping/         gripper model, analytic + antipodal grasps, collision filter, suction
├── module7_behaviour_trees/  BT engine, order tree, simulated cell with fault injection, ROS cell
├── capstone/                 order queue, tuned tree, item splitting, height-map planner, reports
├── module9_mobile/           mobile base maths, wrist camera, reach map, park-look-pick, fetch missions
├── ros2_ws/                  colcon workspace (src/ links to module2's C++ controller)
└── docs/
    ├── images/               screenshots + architecture diagram used in this README
    └── videos/               screen recordings of each ROS milestone
```

Each module folder is self-contained: later modules **copy** the earlier module's files they need (e.g. Module 6 copies `perception.py`, `detect.py`, `perceive.py`, `moveit_client.py` from Module 4), so any module can be run on its own.

---

## 5. Module 1: Kinematics (transforms, FK, Jacobian, IK)

**Goal:** be able to answer "where is the tool?" (forward kinematics) and "what joint angles put the tool there?" (inverse kinematics) for the UR5e, with code I wrote and can verify against ROS.

### Step 1: Rigid-body transforms from scratch (`transforms.py`)

Using only NumPy, I implemented:

- elementary rotations `rot_x`, `rot_y`, `rot_z` (watching the classic sign trap in `rot_y`: the minus sign is bottom-left),
- `rpy_to_matrix` / `matrix_to_rpy` in the URDF convention (fixed-axis X‑Y‑Z, i.e. `R = Rz(yaw) · Ry(pitch) · Rx(roll)`), derived by writing out the product symbolically,
- `skew(v)` (so that `skew(a) @ b == a × b`) and **Rodrigues' formula** `axis_angle_to_matrix`,
- 4×4 homogeneous transforms: `make_transform`, `invert_transform` (`[Rᵀ, −Rᵀp]`, never `np.linalg.inv`), `transform_point`,
- `urdf_origin_to_transform(xyz, rpy)` to turn a URDF `<origin>` tag into a 4×4 matrix.

`test_transforms.py` checks every one (quarter turns, round trips, chaining cancels inner frames, …).

### Step 2: Parse the URDF (`urdf_chain.py`)

A standard-library XML parser walks the URDF from `base_link` to `tool0` and returns the ordered list of joints (origin transform, axis, limits). It works both on a tiny kinematics-only `ur5e_kinematic.urdf` and on the full URDF I generated with xacro:

```bash
xacro /opt/ros/jazzy/share/ur_description/urdf/ur.urdf.xacro ur_type:=ur5e name:=ur5e > ur5e.urdf
```

`planar2.urdf` is a 2-link planar arm I used to check the maths by hand.

### Step 3: FK, Jacobian, manipulability and IK (`kinematics.py`)

| Function | What it does |
|---|---|
| `fk_with_axes(q)` | chains `T_origin · Rot(axis, q)` joint by joint; also returns every joint's axis and position in the base frame |
| `jacobian(q)` | geometric 6×n Jacobian: column i = `[zᵢ × (p_tool − pᵢ); zᵢ]` |
| `manipulability(q)` | Yoshikawa `√det(J Jᵀ)`, zero at singularities (wrist, elbow, shoulder) |
| `orientation_error` | rotation vector taking current → target, robust near θ = π |
| `ik(T, q0, …)` | **damped least squares**: `Δq = Jᵀ (J Jᵀ + λ² I)⁻¹ e`, clamped to joint limits, with optional **random restarts** |

The Jacobian is tested against finite differences, singular poses are tested to give zero manipulability, and IK is tested for success rate and limit compliance.

### Step 4: Verify against ROS live (`check_fk_vs_tf.py`)

```bash
ros2 launch ur_description view_ur.launch.py ur_type:=ur5e     # sliders for every joint
python3 check_fk_vs_tf.py                                       # my FK vs tf2, same timestamp
```

The checker reads the URDF from `/robot_description`, computes FK for every `/joint_states` message, and asks `tf2` for `base_link → tool0` **at the same timestamp**, so the comparison is exact even while dragging sliders. Pass mark: **< 1 mm and < 1e‑3 rad** over the whole session; the checker prints a summary on Ctrl‑C.

### Step 5: IK benchmark (`ik_benchmark.py` → `ik_benchmark.csv`)

100 random reachable targets (FK of random joint vectors), solved from the UR "home" seed. `ik_benchmark.csv` has one row per attempt with the columns `mode, i, success, iterations, restarts, pos_err_m, rot_err_rad, time_s`. The numbers below are computed from that file:

| Mode | Success | Iterations median / p95 / max | Restarts used (mean / max) | Position error, successes (median / max) | Rotation error, successes (median / max) | Time median / p95 / max |
|---|---|---|---|---|---|---|
| single seed | 72 / 100 | 39 / 200 / 200 | 0 / 0 | 0.065 / 0.099 mm | 7.9e‑6 / 4.1e‑4 rad | 38 / 190 / 198 ms |
| random restarts | **97 / 100** | 39 / 986 / 2200 | 0.82 / 10 | 0.068 / 0.099 mm | 7.3e‑6 / 4.1e‑4 rad | 37 / 932 / 2109 ms |

What the rows show:

- **Restarts rescued 25 of the 28 single-seed failures.** Of the 97 successes, 72 needed no restart, 12 needed one, 6 needed two, and 7 needed 3–5.
- **A failure is not a near miss.** The 28 single-seed failures ended between 0.1 mm and **312 mm** (0.6 rad) from the target. Half of them were more than 30 mm off, which is the solver sitting in a local minimum on the wrong arm branch.
- **The 3 targets that restarts could not solve** (goals 12, 80 and 83) still ended 37–146 mm away after all 10 restarts. A smarter seed (or MoveIt's IK) would be needed for those.
- **The median cost doesn't change** (≈ 38 ms either way). Restarts only cost time on the hard targets, which is where the p95 jumps from 190 ms to 932 ms.
- Every success is accurate to **< 0.1 mm and < 4e‑4 rad**.

**Lesson:** DLS is a local method. Most failures are the solver converging to the wrong "branch" (elbow up/down, wrist flip). Restarts are cheap and fix almost all of them. I also swept the damping `λ` (`--lam`): too small and it explodes near singularities, too large and it crawls.

---

## 6. Module 2: Control (trajectories, PID, and a real-time controller)

**Goal:** understand what happens *between* "here is a path" and "the motors move": trajectory timing, feedback control, and the real-time rules of `ros2_control`.

### Step 1: Trajectory maths (`trajectory.py`)

- `quintic_coeffs`: solves the 6×6 boundary-condition system (position, velocity, acceleration at both ends),
- `cubic_rest_to_rest` vs `quintic_rest_to_rest`: the cubic has an **acceleration jump at t = 0** (jerk spike), the quintic does not,
- `quintic_min_duration(Δ, v_max, a_max)`: the shortest T that respects both limits, from the quintic's peak factors (peak velocity `15/8 · Δ/T`, peak acceleration `10/√3 · Δ/T²`),
- `trapezoid_duration` for the bang-coast-bang profile,
- `sync_duration`: all joints share one T, so **the slowest joint sets the pace** and every joint arrives together.

### Step 2: A discrete PID on a simulated joint (`pid_sim.py`)

PID with clamped integral (anti-windup), derivative zeroed on the first call, and velocity feed-forward. `test_pid.py` reproduces the theory:

- P-only on a 2 ms loop converges by a factor 0.9 per step at Kp = 50; stable up to Kp ≈ 1000, unstable above,
- a ramp leaves a lag of exactly `v / Kp`, and **feed-forward removes it**,
- a constant disturbance needs the integral term,
- **one cycle of delay halves the stable gain**:

![Delay makes high gain unstable](module2_control/delay_stability.png)
*With one step of delay: Kp = 200 settles, Kp = 450 rings, Kp = 550 diverges.*

### Step 3: Track a real trajectory on the simulated UR5e

```bash
python3 record_tracking.py run_posvelacc.csv --seconds 8      # records JTC reference / actual / error at 100 Hz
python3 send_trajectory.py --fields posvelacc                 # synchronised quintic to the JTC
python3 analyze_tracking.py run_pos.csv run_posvel.csv run_posvelacc.csv
```

`send_trajectory.py` sends the same quintic three ways. What a waypoint carries decides how the `joint_trajectory_controller` interpolates between waypoints:

Each `run_*.csv` is the JTC's `controller_state` sampled at **500 Hz**. The columns are `t`, then `<joint>_ref`, `<joint>_act` and `<joint>_err` for each of the six joints. Wrist 3 doesn't move in these runs, so it is left out below.

| `--fields` | JTC interpolation | Samples | Reference moving | Max error (any joint) | RMS error (all joints) |
|---|---|---|---|---|---|
| `pos` | linear segments | 1630 | 0.27 → 2.73 s (2.46 s) | 23.7 mrad | 6.66 mrad |
| `posvel` | cubic | 1633 | 0.69 → 3.12 s (2.43 s) | 26.1 mrad | 6.76 mrad |
| `posvelacc` | **quintic** | 1958 | 1.14 → 3.56 s (2.42 s) | 23.8 mrad | **6.22 mrad** |

Per joint, from the CSVs (RMS / max error in mrad; the final error was **0.000 mrad for every joint in every run**):

| Joint | Motion (rad) | `pos` RMS / max | `posvel` RMS / max | `posvelacc` RMS / max |
|---|---|---|---|---|
| shoulder_pan | 0.50 | 3.70 / 7.55 | 3.76 / 8.36 | **3.45** / 7.58 |
| shoulder_lift | 0.37 | 2.80 / 6.25 | 2.83 / 6.94 | **2.62** / 5.93 |
| elbow | 1.40 | 10.36 / 21.18 | 10.53 / 23.54 | **9.68** / 21.22 |
| wrist_1 | 0.20 | 1.48 / 3.02 | 1.50 / 3.33 | **1.38** / 3.03 |
| wrist_2 | 1.57 | 11.61 / 23.71 | 11.80 / 26.15 | **10.85** / 23.79 |

| Positions only (linear) | + velocities (cubic) | + velocities + accelerations (quintic) |
|---|---|---|
| ![run_pos](module2_control/run_pos.png) | ![run_posvel](module2_control/run_posvel.png) | ![run_posvelacc](module2_control/run_posvelacc.png) |

*Top: reference (dashed) and actual angle. Bottom: tracking error in mrad. The `posvel` run moves the other way, from the start pose to the target, so its error signs are flipped.*

What the data shows:

- With positions only, the error is a **staircase**. The reference is piecewise-linear, so velocity jumps at every waypoint and the error jumps with it.
- With velocities, or with velocities and accelerations, the error becomes a **smooth bell that follows the velocity profile**. The quintic run has the lowest RMS error on every joint.
- **The error is proportional to speed.** Dividing each joint's peak error by its peak quintic velocity (`15/8 · motion / 2.42 s`) gives the same **≈ 19.5 ms** for every joint: shoulder_pan 7.58 / 0.387 rad/s, elbow 21.2 / 1.085 rad/s, wrist_2 23.8 / 1.217 rad/s. The JTC simply runs about 20 ms behind. That's why Module 5 waits for the arm to settle before capturing a calibration sample.
- **The error goes to zero at rest.** Every joint finishes with 0.000 mrad error, so the controller's steady-state is exact.

### Step 4: My own real-time controller in C++ (`quintic_goal_controller/`)

A `ros2_control` **ControllerInterface plugin** that takes a joint goal on `~/goal` (`std_msgs/Float64MultiArray`) and drives all six joints there along a synchronised quintic:

- `on_init`: declare parameters only (`joints`, `v_max`, `a_max`),
- `on_configure`: **all memory allocated here**; the goal subscriber validates size and finiteness on the normal ROS thread and hands the goal over through a real-time-safe buffer,
- `update()` (the real-time loop): **no allocation, no blocking, no logging**. It `try_get`s a new goal without ever waiting for a lock, computes T from the slowest joint, evaluates the blend `10s³ − 15s⁴ + 6s⁵`, and writes the position commands every cycle.

Build and load:

```bash
cd ~/manipulation-mastery/ros2_ws
ln -s ../../module2_control/quintic_goal_controller src/quintic_goal_controller   # already in the repo
colcon build --symlink-install
source install/setup.bash
# then load it into the controller_manager with quintic_goal_controller.yaml (the JTC must be
# inactive first: both claim the same position command interfaces) and publish a goal on
#   /quintic_goal_controller/goal
```

---

## 7. Module 3: Motion planning with MoveIt 2

**Goal:** move between arbitrary poses **without collisions**, understand *how* sampling planners work and where they fail, and assemble a full pick-and-place.

### Step 1: Planning maths (`planning_maths.py`)

`wrap_angle`, a weighted joint-space distance (shoulder motions count more than wrist motions), `rrt_steer`, **how many collision checks a segment needs** so that no point of the arm moves more than δ between checks (`checks_needed`, from joint lever arms), how many samples you need to hit a narrow passage with 95 % confidence, `path_length`, random **shortcutting**, and the curvature speed limit `v ≤ √(a_max / κ)`.

### Step 2: See C-space with a toy RRT-Connect (`toy_planner.py`)

A 2-link arm has a 2-D configuration space you can draw. The script grows two RRT trees (start and goal) towards each other and shortcuts the result, all with my functions:

![Workspace and C-space for gap 0.30 m](module3_planning/toy_gap_0.30.png)
*Left: two round obstacles in the workspace. Right: the same obstacles in C-space become bands; orange/purple are the two trees, black the raw path (7.30 rad), blue the shortcut path (6.12 rad).*

```bash
for g in 0.40 0.30 0.20 0.15; do python3 toy_planner.py --gap $g --runs 20; done
python3 toy_planner.py --gap 0.30 --runs 20 --eps 1.0 --delta 0.5    # coarse collision checking
```

| Gap | Success | Median iterations | Raw → shortcut length |
|---|---|---|---|
| 0.40 m | 20/20 | 170 | 5.04 → 4.14 rad |
| 0.30 m | 20/20 | 217 | 5.23 → 4.26 rad |
| 0.20 m | 20/20 | 331 | 7.10 → 6.08 rad |
| 0.15 m | **0/20** (5000 iterations, 22 s) | n/a | n/a |

![Narrow passage, gap 0.12 m: no path found](module3_planning/toy_gap_0.12.png)
*Gap 0.12 m: the passage between the two obstacles is so thin in C-space that the start tree (orange) fills the whole free space without ever finding the way through, and the goal tree (purple) barely grows. "NO PATH FOUND" after 5000 iterations. This is the narrow-passage problem `samples_for_confidence` predicts.*

And with coarse collision checking (`eps 1.0`, `delta 0.5 m`): all 20 plans "succeed", but **re-checked at 2 mm, 2 of them pass straight through an obstacle**. A planner is only as safe as its collision-check resolution.

### Step 3: The cell as collision objects (`cell_scene.py`, `moveit_client.py`)

`cell_scene.py add` puts 17 collision objects into MoveIt's planning scene: table, tote (0.30 × 0.40 inside, 15 cm walls), bin A at (0, +0.55), bin B at (0, −0.55), and a 6 cm box. `moveit_client.py` is a small client over `move_group`'s standard services (`/plan_kinematic_path`, `/compute_cartesian_path`, `/compute_ik`, `/check_state_validity`, `/apply_planning_scene`, `/execute_trajectory`), so no extra MoveIt configuration is needed.

### Step 4: Benchmark the planners (`plan_benchmark.py`)

```bash
python3 plan_benchmark.py --list      # stomp: STOMP | pilz: CIRC, LIN, PTP | ompl | chomp
python3 plan_benchmark.py -n 50
python3 plan_benchmark.py -n 50 --planner RRTstarkConfigDefault --time 2.0
python3 plan_benchmark.py -n 50 --pipeline pilz_industrial_motion_planner --planner PTP
python3 plan_benchmark.py -n 50 --pipeline stomp --planner STOMP
python3 plan_benchmark.py -n 50 --time 0.005          # starve OMPL of time
```

50 random goals that pass `/check_state_validity` (only **60 %** of random configurations are collision-free in this cell), planned from the current state:

Each run writes `plan_<pipeline>_<planner>.csv` with one row per goal and the columns `i, success, code, planning_time, wall_time, path_length, straight_line, duration`. Every planner got the **same 50 goals** (same seed), so the rows can be compared one to one. The numbers below are computed from the CSVs:

| Pipeline / planner (CSV) | Success | Planning time median / p95 / max | Wall time median | Path length ÷ straight line, median / max | Trajectory duration median / max |
|---|---|---|---|---|---|
| OMPL RRTstar, 2 s budget (`plan_ompl_RRTstarkConfigDefault.csv`) | **50 / 50** | 25.7 / 40.7 / 49.6 ms | 48 ms | 0.9999 / **1.373** | 3.59 / 6.91 s |
| Pilz PTP (`plan_pilz_industrial_motion_planner_PTP.csv`) | 48 / 50 | **1.2** / 9.2 / 52.0 ms | 21 ms | 1.0000 / 1.0000 | 3.57 / 5.59 s |
| STOMP (`plan_stomp_STOMP.csv`) | 49 / 50 | 99.6 / 169.9 / **1368.7** ms | 124 ms | 1.0001 / 1.0035 | 3.59 / 5.59 s |
| OMPL default, **5 ms budget** (`plan_ompl_default.csv`) | **15 / 50** | 14.6 / 24.8 / 26.7 ms | 18 ms | 1.0000 / 1.0004 | 3.50 / 5.59 s |
| OMPL default, normal budget (from `logs.txt`) | 49–50 / 50 | 32 ms median, 61 ms p95 | | 1.00 median | 3.59 s median |

(`plan_ompl_default.csv` was overwritten by the last run, the 5 ms experiment. The normal-budget OMPL numbers come from the console log.)

The first ten goals, side by side (path length in rad / trajectory duration in s, at 30 % speed):

| Goal | Straight line | OMPL, 5 ms | OMPL RRTstar | Pilz PTP | STOMP |
|---|---|---|---|---|---|
| 0 | 5.77 | fail | 5.77 / 5.20 | 5.77 / 5.19 | 5.77 / 5.19 |
| 1 | 3.84 | fail | 3.84 / 3.05 | 3.84 / 3.05 | 3.84 / 3.06 |
| 2 | 4.12 | 4.12 / 3.77 | 4.12 / 3.77 | 4.12 / 3.77 | 4.12 / 3.77 |
| 3 | 4.56 | fail | 4.56 / 4.90 | 4.56 / 4.90 | 4.56 / 4.90 |
| 4 | 4.99 | fail | 4.99 / 4.27 | 4.99 / 4.27 | 4.99 / 4.27 |
| 5 | 3.87 | 3.87 / 3.36 | 3.86 / 3.36 | 3.87 / 3.36 | 3.87 / 3.36 |
| 6 | 3.86 | fail | 3.86 / 3.48 | 3.86 / 3.48 | 3.86 / 3.48 |
| 7 | 4.03 | fail | 4.03 / 3.62 | 4.03 / 3.62 | 4.03 / 3.62 |
| 8 | 5.37 | fail | 5.37 / 5.17 | 5.37 / 5.17 | 5.37 / 5.18 |
| 9 | 4.28 | 4.28 / 3.50 | 4.28 / 3.50 | 4.28 / 3.50 | 4.28 / 3.50 |

What the CSVs show:

- **48 of the 50 goals have a straight joint-space path.** On those goals every planner returns exactly the straight line (ratio 1.0000), because this cell is mostly open space.
- **Goals 14 and 17 are the two hard ones,** where the straight line goes through the tote or a bin. They explain every outlier in the tables:

  | Goal | OMPL RRTstar | Pilz PTP | STOMP |
  |---|---|---|---|
  | 14 | ✅ detour **1.37×** the straight line, 41 ms | ❌ | ✅ but took **1.37 s** |
  | 17 | ✅ detour 1.09×, 50 ms | ❌ | ❌ after **5.0 s** |

- **Pilz PTP is the fastest planner (median 1.2 ms) but can't go around anything.** It only interpolates, so it fails as soon as the straight line collides.
- **STOMP optimises a straight-line guess.** It is slow and unreliable exactly where a detour is needed.
- **Only the sampling planner solved both blocked goals, and it did so in under 50 ms.** That's why the pick sequence uses OMPL for transport moves and saves straight lines (via `/compute_cartesian_path`) for the short approach and retreat moves, where a straight line is exactly what you want.
- **Planning time is not the cycle-time bottleneck.** Wall time (service round trip) is 20–120 ms, while the motion itself takes 3–7 s.
- **OMPL starved of time (5 ms) failed on 35 of 50 goals, including easy straight-line ones.** Failed goals averaged 4.29 rad against 3.84 rad for the successes, so longer moves fail more often, but goal 1 (3.84 rad) failed while goal 2 (4.12 rad) succeeded. Below the planner's minimum time, success is close to random.

### Step 5: The first full pick-and-place (`pick_sequence.py`)

Eight stages, each timed:

```
0 ready      (OMPL)       current -> READY (a healthy elbow-up pose; "home" and "up" are singular)
1 transport  (OMPL)       READY -> pre-grasp, 18 cm above the box
2 approach   (Cartesian)  straight down
3 grasp      (scene)      attach the box to tool0
4 retreat    (Cartesian)  straight up, clear of the tote walls
5 transport  (OMPL)       -> above bin A, box attached
6 lower      (Cartesian)  straight down into the bin
7 release    (scene)      detach
8 retreat    (Cartesian)  straight up
```

My first runs stopped at stage 1 (`transport -> pre-grasp`): first `NO_IK_SOLUTION`, then `plan FAILURE` (both are in `module3_planning/logs.txt`). After reworking `moveit_client.py` the sequence ran end to end:

> 🎥 [Module 3: full pick-and-place in RViz (2026-11-30 14:02)](docs/videos/module3_pick_sequence.mp4)
>
> 🎥 [Module 3: a longer run of the sequence (2026-11-30 15:23)](docs/videos/module3_pick_sequence_long.mp4)

---

## 8. Module 4: Perception (RGB-D to object poses)

**Goal:** replace the hand-placed box with **what a camera actually sees**: one RGB‑D frame in, a pose for every item in the robot's frame out.

### Step 1: A synthetic depth camera (`scene_sim.py`)

There is no camera in the Gazebo world, so I render one: a 640×480 pinhole (f = 525 px) 1 m above the tote looking straight down, **ray-cast per pixel** against the table, the tote and the items (red boxes, blue cylinders). It adds the faults of a real stereo camera: depth noise that grows with distance², **holes**, and **flying pixels** at edges. It returns ground truth for evaluation.

![Synthetic RGB-D frame](module4_perception/scene_000.png)
*`scene_000`: the colour image (left) and the 16-bit depth image (right, in mm; holes in white). The tote floor is ~1000 mm from the camera, item tops 920–960 mm, and the tote walls ~850 mm. Notice the random holes everywhere, the larger dropouts, and the blurred depth at the wall edges: the detector has to survive all of these.*

### Step 2: The perception maths (`perception.py`)

| Function | Used for |
|---|---|
| `project`, `backproject` | pinhole model; 16UC1 millimetre depth → 3-D points, skipping holes |
| `transform_points`, `crop_box` | optical frame → `base_link`; keep only the inside of the tote |
| `fit_plane`, `ransac_plane`, `ransac_iterations` | find and remove the tote floor robustly (`N = log(1−p)/log(1−wˢ)`) |
| `cluster` | radius-based Euclidean clustering of what's left |
| `pca`, `min_area_rect`, `fit_circle` | box yaw and size (rotating calipers on the convex hull); cylinder centre and radius |
| `kabsch` | best rotation between point sets, **never a reflection** (det check) |
| `yaw_error`, `axis_error` | symmetry-aware errors (a box looks the same after 180°) |

### Step 3: The pipeline (`detect.py`)

```
depth + K → back-project → base frame → crop to tote → RANSAC floor → remove floor
         → cluster → colour class (HSV) → top face → pose + size check (flag "merged?")
```

```bash
python3 scene_sim.py --seed 0      # scene_000.npz + scene_000.png
python3 detect.py scene_000.npz    # detections + scene_000_det.png
```

![Detections vs truth](module4_perception/scene_000_det.png)
*Clusters (colour), detections (+, arrow = yaw), ground truth (red circles). The scattered blue dots are flying pixels that survive cropping but never form a cluster.*

### Step 4: Measure it (`evaluate.py`)

```bash
python3 evaluate.py --n 50 --clean      # perfect depth: what remains is method error
python3 evaluate.py --n 50              # realistic noise
python3 evaluate.py --n 50 --yaw pca    # orientation from PCA instead of min-area rectangle
python3 evaluate.py --n 50 --touching   # items pushed against each other
```

| Condition (150 items) | Found | Median position error | 95th pct | Mean yaw error |
|---|---|---|---|---|
| clean depth, min-area rect | 150 | 0.06 mm | 0.62 mm | 0.06° |
| noisy depth, min-area rect | 150 | **0.55 mm** | 0.91 mm | **0.21°** |
| noisy depth, PCA | 150 | 0.50 mm | 0.88 mm | 0.43° |
| noisy, **touching** items | **122** | 0.60 mm | 2.41 mm | 0.32° |

Each `eval_*.csv` has one row per ground-truth item, with the columns `seed, cls, found, pos_mm, z_mm, yaw_deg, flag, time_s`. Split by class (50 scenes, so 100 red boxes and 50 blue cylinders per condition):

| Condition | Class | Found | Position error median / p95 / max | Height error median / max abs | Yaw error median / max abs |
|---|---|---|---|---|---|
| clean depth, rect | red_box | 100/100 | 0.04 / 0.25 / 0.41 mm | −0.00 / 0.01 mm | 0.02° / 1.32° |
| clean depth, rect | blue_cylinder | 50/50 | 0.40 / 0.75 / 0.89 mm | −0.00 / 0.01 mm | (round: no yaw) |
| noisy, rect | red_box | 100/100 | 0.62 / 0.93 / 1.19 mm | −0.03 / 0.33 mm | **0.13° / 0.97°** |
| noisy, rect | blue_cylinder | 50/50 | 0.43 / 0.85 / 1.17 mm | −0.04 / 0.33 mm | n/a |
| noisy, PCA | red_box | 100/100 | 0.53 / 0.90 / **6.10** mm | −0.03 / 0.33 mm | 0.23° / **12.78°** |
| noisy, PCA | blue_cylinder | 50/50 | 0.43 / 0.85 / 1.17 mm | −0.04 / 0.33 mm | n/a |
| noisy, touching | red_box | **74/100** | 0.69 / 4.28 / 7.21 mm | −0.05 / 0.29 mm | 0.22° / 1.29° |
| noisy, touching | blue_cylinder | 48/50 | 0.43 / 0.81 / 1.03 mm | −0.04 / 0.37 mm | n/a |

Detection time per scene (the `time_s` column): median **0.39–0.51 s**, max 0.57 s.

What the per-class data shows:

- **The cylinder's error barely moves with noise** (0.40 → 0.43 mm median). A circle fit averages over the whole rim. The box's error grows from 0.04 to 0.62 mm, because its pose comes from the hull corners, which noise and flying pixels push around.
- **Height is essentially exact** (median within 0.05 mm, max 0.37 mm). The RANSAC floor plane gives a very good reference.
- **PCA has a fat tail.** Its median yaw error (0.23°) looks fine, but one box was off by **12.8°** and 6.1 mm. When holes eat one side of the box, the principal axis swings. Min-area rect never exceeded 1°, so it is the default.
- **Touching items are the weak spot.** 26 red boxes and 2 cylinders were `missed` because two items merged into one blob. The size check refuses to report a pose for a blob that doesn't match the catalogue, which is better than a confident wrong pose, but those items are not found. The boxes that were found are also worse (p95 of 4.3 mm against 0.9 mm) when a neighbour shaves points off their hull. The capstone's splitter fixes this.

### Step 5: Into ROS and MoveIt (`fake_camera.py`, `perceive.py`)

`fake_camera.py` publishes the synthetic scene **exactly like a RealSense driver**: `/camera/color/image_raw` (rgb8), `/camera/depth/image_raw` (16UC1, aligned), `/camera/color/camera_info`, and the static TF `base_link → camera_color_optical_frame`, all with one timestamp. `perceive.py` waits for a matched triple, looks up the camera pose with `tf2`, runs `detect()`, and **replaces the Module 3 box with one collision object per detection** (also written to `detections.json`).

```bash
python3 fake_camera.py --seed 7
python3 perceive.py
```

> 🎥 [Module 4: detected objects appear in MoveIt's planning scene (2026-11-30 16:39)](docs/videos/module4_perception_to_planning_scene.mp4)

---

## 9. Module 5: Hand-eye calibration

**Goal:** perception is only as good as the camera's pose in the robot frame. A real camera is never mounted exactly where the CAD model says. Find out where it really is.

### Step 1: The problem

Eye-to-hand setup: fixed camera, marker on the tool. For every robot pose *i*:

```
X · Cᵢ = Bᵢ · Y        X  = camera in base_link   (unknown, what we want)
                       Y  = marker in tool0        (roughly known from CAD)
                       Bᵢ = tool0 in base_link     (FK / TF)
                       Cᵢ = marker in camera       (the detector)
```

`calib_sim.py` hides a **20 mm / 3° mounting error** in the camera, samples robot poses where the marker is visible, and measures `Cᵢ` with noise (1 mm, 0.2°).

### Step 2: The solvers (`handeye.py`)

- `rotvec`: the SO(3) log map, stable near 0 and π,
- **Kabsch shortcut**: trust the CAD marker offset `Y`, then `X` is a point-set registration between `Bᵢ Y` and `Cᵢ`,
- `motion_pairs`: relative motions `Aᵢⱼ = Bᵢ⁻¹Bⱼ`, `Bᵢⱼ = Cᵢ Cⱼ⁻¹` turn `XC = BY` into the classic **`A X = X B`**,
- `angle_consistent`: a rigid motion has the same rotation angle seen from the robot and from the camera, so a capture taken while the arm was still moving is rejected,
- `calibrate_axxb`: rotation from aligning the rotation axes (Kabsch on the log-map vectors), translation by least squares,
- `axxb_conditioning`: smallest singular value of the stacked `(R_A − I)`. If the motions don't rotate about **different axes**, the problem is unsolvable,
- `solve_marker`, `residuals_mm`: recover `Y` and validate on **held-out poses**.

### Step 3: Run it (`run_calibration.py`)

```bash
python3 run_calibration.py                  # 16 wide poses, realistic noise
python3 run_calibration.py --mode wrist     # degenerate: only wrist_3 rotates
```

```
poses: 16 collected, 4 held out, 0 rejected by the angle check
AX = XB conditioning: smallest singular value 5.112 (OK)
Kabsch shortcut  held-out residual: median 2.02 mm
AX = XB          held-out residual: median 2.24 mm
hidden mounting error: 20.0 mm, 3.00 deg
Kabsch shortcut recovered camera within:  1.59 mm, 0.172 deg
AX = XB         recovered camera within:  1.50 mm, 0.164 deg
```

The degenerate case is the most important lesson of the module:

```
--mode wrist:  smallest singular value 0.000 (ILL-CONDITIONED)
               held-out residual: median 2.47 mm        ← looks fine!
               recovered camera within: 976 mm, 93.7°   ← completely wrong
```

**Low residuals do not mean a correct calibration.** Only the conditioning number tells you whether the poses constrain the answer. `run_calibration.py` picks its answer by conditioning, *never* by the hidden truth, and writes `calibration.json`.

### Step 4: Collect samples by moving the real (simulated) arm (`collect_samples.py`)

For each calibration pose: plan and execute with MoveIt, **wait for the arm to settle** (Module 2's tracking lag), read `Bᵢ` from TF, and measure `Cᵢ` with a virtual detector. Saved to `samples.npz` and fed to `run_calibration.py --samples samples.npz`. `--no-settle` shows what capturing while still moving does to the result.

> 🎥 [Module 5: the UR5e moving through calibration poses (2026-11-30 18:12)](docs/videos/module5_calibration_poses.mp4)

### Step 5: Does it fix perception? (`perception_check.py`, `fake_camera_m5.py`)

Scenes rendered from the camera's **true** pose, detected with the nominal vs the calibrated TF:

| TF used | Items found | Median xy error | Max |
|---|---|---|---|
| nominal (CAD) | 60/60 | **45.8 mm** | 49.9 mm |
| calibrated (`calibration.json`) | 60/60 | **1.7 mm** | 2.4 mm |

A 3° tilt at 1 m is ~5 cm on the tote floor, which is enough to miss every grasp. In ROS, `fake_camera_m5.py --calib calibration.json` renders from the true pose but publishes the calibrated TF: the same situation as on a real cell.

---

## 10. Module 6: Grasp planning

**Goal:** given a detected item and the scene point cloud, choose **where to put the fingers** (or the suction cup) so the grasp is stable, fits the gripper, and doesn't hit anything.

### Step 1: The gripper and the grasp frame (`grasping.py`)

A Robotiq 2F‑85-like parallel-jaw gripper as boxes in the grasp frame (max opening 85 mm, 45 mm fingers, TCP 150 mm from `tool0`). A grasp frame has **z = approach** (straight down) and **x = closing direction** at yaw φ.

### Step 2: Candidates

- **Analytic**: from the Module 4 pose: boxes are grasped across the short side and, if it fits the 85 mm opening, the long side, from both directions, 2 cm below the top; cylinders at 24 angles around the axis,
- **Sampled (2.5‑D antipodal)**: from the object's top-view silhouette and its edge normals, keep finger pairs whose contact normals lie inside the **friction cone** (μ = 0.5). This works for shapes the catalogue doesn't know,
- `dedupe` to drop near-identical grasps.

### Step 3: Filter, rank, suction

- `collision_count`: points of the scene cloud (target removed) inside the gripper boxes, at the grasp **and along the approach corridor** (2, 5, 10 cm back). Up to 5 hits are tolerated (flying pixels),
- `score`: a weighted sum of four terms: contact normals aligned with the closing line (friction cone), the line passing close to the centre of mass (less twist), a width near the ideal 45 mm, and **a closing yaw close to the wrist's READY yaw** (less wrist rotation, faster),
- `suction_check`: a cup-sized disk on the top face must be **flat** (residual vs depth noise), **covered** (≥ 90 % of expected points), and tilted < 20°,
- `tool0_targets`: grasp → pre-grasp and grasp poses for `tool0`.

```bash
python3 grasp_scene.py --seed 5 --touching     # ranked grasps printed + drawn
```

![Ranked grasps on a touching scene](module6_grasping/grasps_005_touching.png)
*Best jaw grasp per item in red, other collision-free grasps grey, suction spot white. The grasps close across the short side and avoid the neighbouring item.*

### Step 4: Would the grasp actually work? (`evaluate_grasps.py`)

The planner's best grasp is checked against the **true** geometry it never saw: does the true object fit, are the true contact normals antipodal, does the finger span cross only one object, and is it centred within 10 mm?

```bash
python3 evaluate_grasps.py              # 20 separated scenes
python3 evaluate_grasps.py --touching   # 20 scenes with items against each other
```

| Scenes | Detected objects | Best jaw grasp GOOD | Best suction GOOD | Either |
|---|---|---|---|---|
| 20 separated | 60 | **60/60 (100 %)** | 60/60 | **100 %** |
| 20 touching | 50 | 47/50 (94 %) | 48/50 | 96 % |

On separated scenes the winning grasp came from the analytic box grasps 33 times, cylinder grasps 13 times and the antipodal sampler 14 times. On touching scenes, all 3 jaw failures were on blobs flagged `merged?`: the sampler found a collision-free grasp, but it was off-centre on the real item. Only 50 of the 60 true items were even detected there, which is the Module 4 merging problem again. It was also **slow**: ~16 s of planning per scene on my laptop, mostly in point-in-box collision counting.

### Step 5: Pick with the gripper in MoveIt (`plan_grasp.py`)

Camera → grasps → the **gripper added to MoveIt as boxes attached to `tool0`** (so planning knows its shape) → IK at pre-grasp, then IK at grasp **seeded from the pre-grasp** (rejected if any joint jumps > 0.6 rad, so it stays on the same arm branch) → READY → pre-grasp → straight down → attach → up to 40 cm → bin A → release. The top 5 grasps are tried in order until one is reachable.

```bash
python3 plan_grasp.py                    # first red box with a reachable grasp
python3 plan_grasp.py --cls blue_cylinder
```

> 🎥 [Module 6: grasp-planned pick, part 1 (2026-11-30 19:49)](docs/videos/module6_grasp_pick_part1.mp4)
>
> 🎥 [Module 6: grasp-planned pick, part 2 (2026-11-30 19:52)](docs/videos/module6_grasp_pick_part2.mp4)

---

## 11. Module 7: Behaviour trees

**Goal:** Modules 3–6 were a **script**: one path, stop at the first failure. Real cells see slips, drops, failed grasps and missing stock all day. Turn the script into a system that **decides what to do next**.

### Step 1: A behaviour-tree engine (`bt_core.py`)

Same semantics as `py_trees` / BehaviorTree.CPP, in a few hundred readable lines. Every node's `tick()` returns `SUCCESS`, `FAILURE` or `RUNNING`; `halt()` stops a running node.

| Node | Rule I implemented |
|---|---|
| `Sequence` | tick children in order; resume at the RUNNING child; fail on the first failure |
| `ReactiveSequence` | **re-tick from the first child every tick**, halting a running child if an earlier condition fails |
| `Fallback` | try children until one succeeds |
| `Retry(n)` | re-run a failing child up to n times |
| `Timeout(t)` | fail (and halt the child) if it runs longer than t |
| `Inverter` | swap success/failure |

### Step 2: The order tree (`order_tree.py`)

```
RepeatUntil FulfilOrder  (until every class is picked or marked unavailable)
└── Sequence PickOne
    ├── Fallback ReadyArm       [ArmClean? | Recover]
    ├── Perceive
    ├── Fallback GetTarget      [ChooseTarget | (MarkUnavailable, Fail)]   ← shortage
    ├── PlanGrasps
    └── Fallback PickTarget
        ├── Retry TryGrasps (×3)
        │   └── Sequence Attempt
        │       ├── ReadyArm                     each retry starts clean…
        │       ├── NextGrasp                    …and DIFFERENT
        │       ├── Fallback GraspIt [Timeout(GraspJaw) | GraspSuction]
        │       ├── Holding?                     gripper sensor catches slips
        │       ├── ReactiveSequence Transport [Holding? , PlaceInBin]   halt on a drop
        │       ├── Verify                       re-perceive: trust the camera, not the arm
        │       ├── TargetGone?
        │       └── MarkPicked
        └── Sequence GiveUp [NoteFailure, Fail]
```

Leaves (`leaves.py`) share state only through a **blackboard** (order, target, plan, grasp index, failures, picked).

### Step 3: Statistics on the simulated cell (`cell_sim.py`, `run_order.py`)

`cell_sim.py` implements the cell interface in pure Python with a **fault injector**: failed grasps, slips, drops in transport, missing items, and **merged pairs** whose plan is simply wrong (jaw *and* suction *and* every grasp from that plan fail together; only a fresh perceive + plan helps).

```bash
python3 run_order.py --faults realistic --runs 200 --script    # the Module 3-6 way
python3 run_order.py --faults realistic --runs 200             # the tree
for n in 1 2 3; do python3 run_order.py --faults realistic --runs 200 --retries $n; done
```

| 200 orders, realistic faults | Correctly fulfilled | Robot's count ≠ bin | Mean time per good order |
|---|---|---|---|
| Script (Modules 3–6) | **58 (29 %)** | **36 orders** | 38.9 s |
| Behaviour tree | **195 (97.5 %)** | **0** | 79.8 s |
| Tree, with my laptop's real grasp-planning time | 195 (97.5 %) | 0 | 155.0 s |

The tree is slower per order but **correct**: it never believes it picked something that isn't in the bin. Retries were a surprise:

![More retries don't help](docs/images/Screenshot%202026-12-01%20083454.png)
*Retries 1, 2, 3: success stays at 195/200 while time per order grows 62.7 → 70.7 → 79.8 s. The 5 failures are correlated (merged blobs), so retrying the same plan is wasted time. Re-perceiving is what helps.*

### Step 4: The same tree on the simulated UR5e (`ros_cell.py`, `run_order_ros.py`)

`ros_cell.py` implements the same interface over ROS: every job runs in a worker thread so the tree keeps ticking (RUNNING) while MoveIt works. `fake_camera_m7.py` is the calibrated Module 5 camera, but **picked items leave the tote**.

```bash
python3 fake_camera_m7.py --scene 7 --calib calibration.json
python3 run_order_ros.py
```

![Tree trace on the real simulated arm](docs/images/Screenshot%202026-12-01%20083027.png)
*The tree on the Gazebo UR5e: two red boxes picked, then `ChooseTarget` fails because the tote has no third red box, so `MarkUnavailable` reports a shortage instead of looping forever. `tree: SUCCESS after 45.3 s`.*

![Module 7 cell in RViz](docs/images/Screenshot%202026-12-01%20083006.png)
*The Module 7 cell in RViz: tote and bin A as collision objects.*

> 🎥 [Module 7: the order tree driving the UR5e (2026-12-01 08:24)](docs/videos/module7_order_tree_ur5e.mp4)

---

## 12. Capstone: the order-fulfilment cell

**The task:** a simulated UR5e picks catalogue items (red boxes, blue cylinders) from a cluttered tote into **per-order bins**, from an **order queue**. Each order ends **FULFILLED**, **PARTIAL** (shortage reported) or **FAILED** (escalated). Every decision is logged; `report.py` turns the log into numbers.

```json
[
  {"id": "order-1", "bin": "A", "items": {"red_box": 2, "blue_cylinder": 1}},
  {"id": "order-2", "bin": "B", "items": {"red_box": 2, "blue_cylinder": 1}},
  {"id": "order-3", "bin": "A", "items": {"blue_cylinder": 1}}
]
```

![Capstone cell in RViz with bins A and B](docs/images/Screenshot%202026-12-01%20124729.png)

### C1: Make it fast: the tuned tree (`capstone_tree.py`, `capstone_leaves.py`)

I profiled where the time went and changed the tree:

- **Verify's frame is the next pick's Perceive.** Nothing moved in between, so `perceive_if_stale` skips the camera when the last frame is still fresh,
- **No return to READY after placing.** The arm stays "clean" above the bin and goes straight to the next pre-grasp,
- **Suction first** (it is faster and works on every flat top), jaw as fallback,
- **`retries=1`**. Module 7 showed extra retries only add time on correlated failures,
- `place()` goes to **the order's bin** (A or B), and `outcome()` labels each order.

### C2: Fast, safe collision checks: the height map (`heightmap.py`, `fast_planner.py`)

Module 6 counted cloud points inside gripper boxes, which was too slow on my laptop (~16 s per plan). Instead:

- `HeightMap`: a 4 mm grid holding the highest point per cell, **grown by one cell** (3×3 max filter) so a depth hole next to an object can never hide it,
- `collides(G, hm, …)`: the gripper's footprint against the height map (one lookup per cell),
- with a vertical approach in 2.5‑D, **the grasp pose is the lowest the gripper ever gets**, so the separate corridor checks go away,
- profiling showed `dedupe()` was O(n²), so I replaced it with an **O(n) grid de-duplication**.

### C3: Split touching items (`split.py`)

Module 4 lost 28 of 150 touching items to merged blobs. For each same-colour blob:

1. `count_items`: how many items is this? Compare the blob's top-face pixel count with the catalogue top area **at that height** (`n ≈ pixels · (Z/f)² / area`) and only trust the count if it is within 0.25 of an integer,
2. `kmeans(xy, k)` splits the top-face points into n groups,
3. `fit_item` refits each group (min-area rect / circle) and **validates its size against the catalogue** (±8 mm, ±5 mm radius). If any part fails, the blob stays flagged instead of becoming a wrong detection.

```bash
python3 check_split.py          # 40 Module 4 touching scenes, 3 items each
python3 check_split.py --tote   # 20 fuller touching totes, 5-6 items each
```

| Scenes | Module 4 `detect()` | Capstone `detect_split()` |
|---|---|---|
| 40 touching scenes (120 items) | found 93 (77.5 %), **2 wrong**, 7 flagged | **found 120 (100 %), 0 wrong**, 0 flagged |
| 20 fuller touching totes (114 items) | found 67 (58.8 %), **11 wrong**, 8 flagged | **found 114 (100 %), 0 wrong**, 0 flagged |

And the whole perception + grasp stack on the same touching scenes (`evaluate_capstone.py --touching`, 20 scenes, 60 true items; a missed item counts as a failure):

| Planner | Jaw grasp good | Suction good | Either | Planning time per item |
|---|---|---|---|---|
| Module 6 (`--planner m6`) | 47/60 (78 %) | 48/60 | 80 % | 4.73 s |
| Capstone (`--planner fast`) | **57/60 (95 %)** | **60/60** | **100 %** | **0.57 s** (8× faster) |

### C4: Run it on ROS, with faults (`cap_ros_cell.py`, `fake_camera_m8.py`, `cell.launch.py`)

- `cap_ros_cell.py`: Module 7's ROS cell with `detect_split`, the fast planner, per-order bins, and a new `--drop` fault: right after the lift the item "falls back" into the tote at a random spot. `fake_camera_m8.py` listens on `/cell/drop` and re-renders it there, so the tree has to find it again,
- `cell.launch.py`: **one command** brings up Gazebo, MoveIt (after 10 s), the calibrated camera, and the collision scene (after 30 s).

```bash
ros2 launch ./cell.launch.py                                   # whole cell
python3 run_queue.py --cell ros --log run.jsonl                # run the queue
python3 run_queue.py --cell ros --slip 0.2 --jaw-fail 0.2 --drop 0.1 --log faults.jsonl
python3 report.py run.jsonl
```

### C5: Results

**Simulated cell, 100 queues of 3 orders, realistic faults** (`run_queue.py --faults realistic --runs 100`):

| | Module 7 tree | Capstone tree |
|---|---|---|
| Outcome labels | 98 × (FULFILLED, FULFILLED, PARTIAL), 2 × (FULFILLED, FAILED, PARTIAL) | identical |
| Robot's account == bins | 100 / 100 | 100 / 100 |
| Time per item | 19.9 s | **12.4 s** |
| Throughput | 183 picks/h | **292 picks/h (+60 %)** |

The third order is PARTIAL by design: the tote doesn't hold enough blue cylinders, and the cell must say so.

**Saved run logs** (`python3 report.py <log>`):

| Log | Where | Items | Time per item | Thinking / moving / returning | Failures |
|---|---|---|---|---|---|
| `sim.jsonl` | simulated cell, no faults | 6 | **9.2 s** (393 picks/h) | 28 % / 71 % / 0 % | none |
| `faults.jsonl` | **Gazebo UR5e**, slips + jaw fails + drops injected | 5 | 18.0 s (200 picks/h) | 20 % / 72 % / 6 % | 3 × `Holding?` (slips caught, recovered) |
| `c1.jsonl` | **Gazebo UR5e**, separated tote, no faults | 5 | **13.9 s** (260 picks/h) | 15 % / 84 % / 0 % | none |
| `touch.jsonl` | **Gazebo UR5e**, touching tote (`touching:=true`) | 5 | **12.9 s** (280 picks/h) | 15 % / 84 % / 0 % | none |

On the real ROS stack `PlanGrasps` took **0.44–0.80 s per call** on my laptop (target ≤ 1.5 s), down from ~16 s with the Module 6 planner. All three orders in each Gazebo run ended with the right label, and in the fault-free runs "returning" is 0 %: the arm never goes back to READY between picks. About 84 % of the time is now spent moving, so the arm itself is the bottleneck, not the software.

| Metric | Module 7 | Capstone | Target |
|---|---|---|---|
| Time per picked item, simulated cell, realistic faults | 19.9 s | **12.4 s** | ≤ 15 s |
| Time per picked item, Gazebo UR5e, separated / touching tote | n/a | **13.9 s / 12.9 s** | ≤ 15 s |
| Time per picked item, Gazebo UR5e, with injected faults | n/a | 18.0 s | n/a |
| Grasp planning per item (Gazebo runs) | ~16 s | **0.44–0.80 s** | ≤ 1.5 s |
| Items found correctly, touching totes | 59–78 % (Module 4) | **100 %** (234/234) | ≥ 98 % |
| Robot's count ≠ bin | 0 | **0** | 0 |
| Orders with the right outcome label | n/a | **100 %** | 100 % |

> 🎥 [Capstone: the full order queue on the simulated UR5e (2026-12-01 12:42)](docs/videos/capstone_order_queue.mp4)

---

## 13. Module 9: Mobile manipulation (park, look, pick, deliver)

**Goal:** put the arm on a mobile base. The robot drives to a tote station, parks, picks the order into an onboard tray, drives to a drop station and unloads.

The new problem is that **a mobile base never parks exactly where it was told**. A few centimetres and a degree at the base become centimetres at the gripper, 0.7 m further out. So the arm can't trust the map: it has to look at the tote from where it actually stopped and re-localise it.

The module has three layers, each tested on its own:

| Layer | Question | Runs on |
|---|---|---|
| Mobile base (`my_bot` + Nav2) | How well does the base really park? | Gazebo `obstacles` world, AMCL, Nav2 (`~/ros2_ws`: `my_bot_description`, `my_bot_gazebo`, `my_bot_navigation`) |
| Arm at the station | Can a wrist camera undo the parking error before the pick? | Gazebo UR5e + MoveIt, and an offline simulator |
| Mission | How should trips be planned, and does the robot's bookkeeping stay honest? | Behaviour-tree simulator |

Module 9 builds on everything before it. Like the other modules, the folder is self-contained, with copies of:
- **Module 1:** `urdf_chain.py`, `kinematics.py`, `transforms.py`, `ur5e_kinematic.urdf`.
- **Modules 4 and 5:** `perception.py`, `handeye.py`.
- **Capstone:** the tree, the cell simulators, perception, grasping and the MoveIt client.

### Step 1: The mobile-manipulation maths (`mobile.py`)

| Function | What it does |
|---|---|
| `se2`, `in_arm_frame` | planar poses as 4 × 4 transforms; an item in the arm frame is `(T_map_base · T_base_arm)⁻¹ · T_map_item` |
| `tool_error_cov` | how base error reaches the tool: `J = [[1, 0, −p_y], [0, 1, p_x]]`, `Σ_p = J diag(σx², σy², σθ²) Jᵀ`. A 1 cm / 1° park gives **1.6 cm** sideways error 0.7 m out: the lever arm dominates |
| `eye_in_hand_pairs` | calibration pairs for a camera **on the tool**: `B_i X C_i = Y` → `A = B_i⁻¹ B_j`, `B = C_i C_j⁻¹` |
| `dock_control` | polar-coordinate docking law for the differential-drive base (ρ, α, β gains, speed limits, reverses if the goal is behind) |
| `com_x`, `max_decel` | tip-over check: the hardest the base may brake is `a = g (x_support − x_com) / h_com` |
| `estimate_tote` | rim points above 13 cm → minimum-area rectangle → tote centre and yaw (resolving the 90° ambiguity towards the expected yaw). Returns `None` when no rim is in view |

### Step 2: Calibrate the wrist camera (`wrist.py`, `collect_wrist.py`, `calibrate_wrist.py`)

The camera sits 7 cm beside the gripper with a hidden mounting error of 4 mm and 1.5°. As in Module 5, a calibration marker lies on the table. This time the camera moves with the tool, so the loop is `B_i X C_i = Y`, and the motion pairs have to be built the eye-in-hand way.

```bash
python3 calibrate_wrist.py                             # simulated poses
python3 collect_wrist.py                               # 16 real MoveIt moves on the Gazebo UR5e -> wrist_samples.npz
python3 calibrate_wrist.py --samples wrist_samples.npz # solve from the arm's own poses
python3 calibrate_wrist.py --wrong-order               # Module 5's eye-to-hand pairs, on purpose
```

| Data | Pairs consistent | Marker scatter (median / max) | Calibration error |
|---|---|---|---|
| Simulated poses | 66/66 | 2.31 / 3.80 mm | **1.30 mm, 0.187°** |
| Gazebo arm, run 1 | 66/66 | 2.08 / 5.35 mm | **2.23 mm, 0.048°** |
| Gazebo arm, run 2 | 66/66 | 2.16 / 5.58 mm | **2.21 mm, 0.027°** |
| Wrong pair order (simulated / arm data) | n/a | n/a | 784.55 mm, 57.7° / 784.17 mm, 55.1° |

The conditioning was 2.65–2.66 on all three good runs. The wrong-order row is the lesson of this step: the same poses and the same solver give a camera 0.8 m off when the pairs are built the eye-to-hand way.

### Step 3: Where to park (`reach.py`)

`reach.py build` runs IK over a 2.5 cm grid in front of the arm. It covers two tool heights and two gripper yaws, scores each cell by manipulability, and normalises to 1. It took 516 s here and wrote `reach_map.npz`.

A park at distance `d` is only as good as its **weakest** pick target:
- `park_score` puts 25 targets across the tote interior, shifts them by the base's parking error with `p_arm = Rot(−dθ)(p − (dx, dy))`, and returns the minimum reach score.
- `robust_park` averages that score over 200 parking errors drawn from N(0, σ). It uses the same draws for every `d`, so the comparison is fair.

```bash
python3 reach.py build      # ~9 min here
python3 reach.py park       # sigma 1.5 cm / 1 deg
python3 reach.py park --sigma-xy 0.04 --sigma-deg 3
```

| d (m) | 0.40 | 0.50 | 0.60 | 0.65 | 0.70 | 0.75 | 0.80 |
|---|---|---|---|---|---|---|---|
| S, perfect park | 0.157 | 0.322 | 0.530 | 0.640 | **0.749** | 0.562 | 0.000 |
| E[S], 1.5 cm / 1° | 0.166 | 0.334 | 0.542 | 0.652 | **0.750** | 0.517 | 0.018 |

| Parking noise | Best nominal d | Best robust d | E[S] at the robust d |
|---|---|---|---|
| 1.5 cm / 1° | 0.71 m (S = 0.800) | 0.71 m | 0.755 |
| 4 cm / 3° | 0.71 m | **0.68 m** | 0.669 |

The whole tote is reachable from 0.40 to 0.79 m. Past the best distance the score falls off a cliff (0.75 → 0.80 m goes from 0.56 to 0), so with noisy parking the best `d` moves **closer** to keep a margin. I used **d = 0.68 m** for everything below.

### Step 4: Map vs look, offline (`station_sim.py`)

`station_sim.py` parks the arm 30 times with a random error and picks against the true scene. No ROS is involved. It compares three ways to plan the pick:

| Mode | Perception |
|---|---|
| `map` | Items known perfectly in the station frame, but the robot assumes it parked exactly. The parking error goes straight into the grasp. |
| `look-raw` | Arm to the look pose, plan from the wrist camera, but assume the tote is where it should be. |
| `look` | Same, plus `estimate_tote` re-localises the tote from its rim, and planning happens in the corrected frame. |

```bash
python3 station_sim.py --mode map      --sigma-xy 0.015 --sigma-deg 1
python3 station_sim.py --mode look-raw --sigma-xy 0.015 --sigma-deg 1
python3 station_sim.py --mode look     --sigma-xy 0.015 --sigma-deg 1
```

30 parks, 90 items each. The first number is a GOOD jaw grasp; the second is jaw **or** suction.

| Parking noise | `map` | `look-raw` | `look` |
|---|---|---|---|
| none (perfect park) | 88/90 (98 %) · 90/90 | 83/90 (92 %) · 90/90 | 82/90 (91 %) · 90/90 |
| **1.5 cm / 1°** | **6/90 (7 %)** · 43/90 (48 %) | 80/90 (89 %) · 90/90 | **86/90 (96 %)** · 90/90 |
| 3 cm / 2° | 0/90 (0 %) · 14/90 (16 %) | not run | not run |

With a perfect park, the map is best: it knows every item exactly. Add an ordinary 1.5 cm / 1° park and it collapses to 7 % jaw picks, and to 0 % at 3 cm / 2°.

Looking again with the wrist camera keeps the picks at 89–96 %. The tote correction (`look`) adds the last few percent: without it, perception assumes the tote is where it should be, and it produced 126 detections for 90 items. The `look` and `look-raw` sweep at larger noise (3 cm / 2° and up) was stopped before it finished and is still to be run.

### Step 5: Park → look → pick on the Gazebo UR5e (`fake_camera_m9.py`, `station_pick.py`)

The Gazebo UR5e can't drive, so the **station moves instead**. For each park, `station_pick.py`:

1. Draws a parking error E ~ N(0, σ) and publishes it on `/station/park`. `fake_camera_m9.py` then renders the tote where it now really is, from the true camera pose (TF `base_link → tool0` × the true mount). The robot is never told E.
2. Moves the arm to the look pose above where the tote *should* be.
3. Takes one wrist frame, computes the camera pose from TF × **its own calibration**, and runs `estimate_tote` on it.
4. Puts the tote collision boxes where it saw the tote, and plans grasps with the capstone's fast planner in the corrected frame.
5. Executes approach and lift through MoveIt. The camera node scores the chosen grasp against the **true** scene.

```bash
# T1 / T2: the UR5e simulation and MoveIt, as in Module 8
ros2 launch ur_simulation_gz ur_sim_control.launch.py ur_type:=ur5e gazebo_gui:=false launch_rviz:=false
ros2 launch ur_moveit_config ur_moveit.launch.py ur_type:=ur5e use_sim_time:=true launch_rviz:=true

# T3: from module9_mobile/
python3 cell_scene.py remove                       # Module 8's tote sits at 0.50 m; this one is at 0.68 m
python3 fake_camera_m9.py --d 0.68                 # T4, leave running
python3 station_pick.py --parks 10 --sigma-xy 0.015 --sigma-deg 1
python3 station_pick.py --parks 10 --sigma-xy 0.015 --sigma-deg 1 --no-correct
python3 check_station_debug.py                     # offline: does every saved frame match its arm pose?
```

**Results, 10 parks at 1.5 cm / 1°.** The "true tote" column comes from an offline replay of the same parks:

| Park | Parking error (dx, dy, dθ) | True tote (x, y, yaw) | Seen by the robot | Camera-corrected pick |
|---|---|---|---|---|
| 1 | +0.2, −0.2 cm, +0.6° | 0.678, −0.006, −0.6° | 0.678, −0.005, −0.8° | GOOD (1.5 mm off-centre) |
| 2 | +0.2, −0.8 cm, +0.4° | 0.678, 0.004, −0.4° | 0.677, 0.005, −0.5° | GOOD (1.6 mm) |
| 3 | +2.0, +1.4 cm, −0.7° | 0.661, −0.006, +0.7° | 0.659, −0.005, +5.2° | GOOD (9.1 mm) |
| 4 | −1.9, −0.9 cm, +0.0° | 0.699, 0.009, −0.0° | 0.700, 0.011, +0.6° | GOOD (1.5 mm) |
| 5 | −3.5, −0.3 cm, −1.2° | 0.715, 0.019, +1.2° | 0.715, 0.020, +1.0° | GOOD (8.7 mm) |
| 6 | −1.1, −0.8 cm, −0.3° | 0.691, 0.012, +0.3° | 0.687, 0.017, +2.3° | GOOD (1.7 mm) |
| 7 | +0.6, +1.6 cm, −0.1° | 0.674, −0.014, +0.1° | 0.673, −0.014, −0.1° | BAD (not antipodal) |
| 8 | +2.0, −1.0 cm, +0.4° | 0.660, 0.006, −0.4° | 0.659, 0.006, +0.9° | GOOD (2.0 mm) |
| 9 | +1.4, +0.1 cm, −0.7° | 0.666, 0.007, +0.7° | 0.667, 0.008, +0.7° | GOOD (2.8 mm) |
| 10 | −1.4, −0.7 cm, +0.2° | 0.694, 0.004, −0.2° | 0.695, 0.005, −0.2° | GOOD (0.4 mm) |

| Run | GOOD grasps | Planning per park |
|---|---|---|
| Camera-corrected tote | **9 / 10** | 9.0–10.0 s |
| `--no-correct` (perfect park assumed) | 6 / 10 (2 misses, 2 bad grasps) | 11.8–128.7 s |

The tote estimate was a median **1.4 mm** off the true position, worst 6.4 mm (park 6), and a median 0.2° off in yaw, worst 4.5° (park 3). The one corrected failure (park 7) had the tote right to 1 mm; the jaw grasp itself was judged not antipodal.

Without the correction, the tote walls land where the planner expects items. It "detected" up to 7 items in a tote of 3–4, including `unknown` ones, and planning blew up to two minutes on park 5.

The wrist-camera calibration from Step 2 was used throughout. Planning took about 9 s here against the capstone's 0.6 s, because Gazebo and RViz were sharing a 3.6 GB WSL instance (see [§15](#15-what-broke-and-what-i-learned)).

**Getting there took two fixes.** The first runs gave 1 / 8 GOOD grasps with code that was correct offline: the same park was "seen" at (0.679, 0.005, −0.4°) in one run and (0.760, 0.035, −44.8°) in the next. The camera node renders and listens to TF on one thread. On a loaded machine a render takes seconds, TF queues up behind it, and the next frame showed an old arm pose while carrying a fresh timestamp. The fixes:
- `fake_camera_m9.py` stamps each frame at the moment it samples the arm pose, and runs its TF listener on its own thread (`spin_thread=True`).
- `station_pick.py` rejects any frame sampled before it asked for one. A failed detection now counts as a failed park instead of crashing the run.
- Every frame is saved to `station_debug/`. `check_station_debug.py` re-renders the view from the arm pose the robot used and flags any frame that doesn't match (0 % of pixels differ for a good frame; 26 % for a frame 3 cm stale).

### Step 6: The fetch mission (`mission_tree.py`, `mission_sim.py`, `run_mission.py`)

The whole mission is one behaviour tree on top of the capstone's order tree:

```
RepeatUntil(mission_done, max_failures=3)
  Sequence Trip
    PlanTrip                                   up to `capacity` items of what is still needed
    GoTo(tote):  Stow → Retry(Navigate) → Retry(Dock)     never drive with the arm out
    Look                                       coarse → fine
    Fallback PickTrip
      ├─ capstone order tree on this trip's sub-order
      └─ Sequence(CloseTrip, Fail)             a failed trip still books what it picked
    CloseTrip                                  picked items come off the mission, unavailable → shortage
    GoTo(drop)
    Unload
    Deliver                                    done = DELIVERED, not just picked
```

Tote and drop station are 10 m apart; the base drives at 0.3 m/s. Order: 3 red boxes + 2 blue cylinders.

| Tray capacity | Trips | Distance | Mission time | Per item |
|---|---|---|---|---|
| 1 | 5 | 90 m | 535.7 s | 107.1 s |
| 2 | 3 | 50 m | 333.9 s | 66.8 s |
| 3 | 2 | 30 m | 233.0 s | 46.6 s |
| 5 | 1 | 10 m | 130.8 s | **26.2 s** |

With realistic pick faults plus 5 % navigation and 5 % docking failures (50 missions each, `--faults realistic --nav-fail 0.05 --dock-fail 0.05 --runs 50`):

| Capacity | Outcomes | Delivered == what reached the drop station | Per item |
|---|---|---|---|
| 1 | 49 SUCCESS, 1 FAILURE | **50 / 50** | 115.4 s |
| 5 | 50 SUCCESS | **50 / 50** | 30.0 s |

Batching is the single biggest lever: driving dominates, so one trip instead of five makes each item 4× cheaper. The mission's bookkeeping never disagreed with the drop station, even in the mission that failed.

### Step 7: How well does `my_bot` really park? (`park_stats.py`)

`park_stats.py` drives `my_bot` between HOME and a STATION with Nav2 and records, after every arrival, where the robot **really** stopped: Gazebo ground truth in the goal frame. `--dock` adds the `dock_control` law for the last few centimetres, closing the loop on AMCL.

```bash
# T1: Gazebo (obstacles world) + AMCL + Nav2 + RViz
source ~/ros2_ws/install/setup.bash
ros2 launch my_bot_navigation nav.launch.py

# T2: from module9_mobile/. HOME is the spawn pose; the STATION is 2 m ahead, facing the east wall
python3 park_stats.py --world obstacles --station 2.0 0.0 0 --home 0.0 0.0 0 -n 20 \
    --ros-args -p use_sim_time:=true
python3 park_stats.py --world obstacles --station 2.0 0.0 0 --home 0.0 0.0 0 -n 20 --dock \
    --out park_dock.json --ros-args -p use_sim_time:=true

# then feed the measured std into the arm-side experiments
read SXY SDEG < <(python3 -c "import json,math; s=json.load(open('park_dock.json'))['std']; print(f'{max(s[0],s[1]):.3f} {math.degrees(s[2]):.2f}')")
python3 reach.py park --sigma-xy $SXY --sigma-deg $SDEG
python3 station_sim.py --mode look --sigma-xy $SXY --sigma-deg $SDEG
python3 station_pick.py --parks 10 --sigma-xy $SXY --sigma-deg $SDEG
```

Two changes were needed to run this in my environment:
- **Ground truth:** the course's recipe bridges `/world/<world>/dynamic_pose/info` to ROS. With `ros_gz_bridge` on Jazzy every `child_frame_id` arrives **empty**, so the script could never find `my_bot` and stopped with `no gz pose`. I confirmed this on an isolated headless copy of the world. `park_stats.py` now reads the topic straight from Gazebo with `gz topic --json-output`, where the names survive; on the test world it returned exactly the spawn pose (0.3, −0.2, 0.5 rad). No bridge is needed any more.
- **Sim time:** `--ros-args -p use_sim_time:=true` puts the Navigator on Gazebo's clock, as in my earlier `my_bot` mission. `park_stats.py` now passes unknown arguments through to `rclpy` instead of rejecting them.

Nav2's goal tolerance in my `nav2_params.yaml` is 0.25 m / 0.25 rad, so expect a spread of several centimetres without `--dock`. **The 20-park measurement is still to be run**; until then the arm-side results above use the reference 1.5 cm / 1°.

### Running all of Module 9 with the Gazebo and RViz GUIs

The order that worked for me, with what to check at each stage:

1. **Offline first (no ROS, about 1 min):**
   ```bash
   cd ~/manipulation-mastery/module9_mobile
   python3 -m pytest test_mobile.py -v       # 16 passed
   python3 calibrate_wrist.py                # ~1.3 mm / 0.19 deg (overwrites wrist_calibration.json)
   python3 reach.py park                     # best nominal d = 0.71 m (needs reach_map.npz)
   python3 run_mission.py --capacity 5       # SUCCESS, ~26 s per item
   ```
2. **Mobile base:** `ros2 launch my_bot_navigation nav.launch.py` opens Gazebo (the 6 × 6 m `obstacles` room with a box at (1.5, 1.0) and a pillar at (−1.0, −1.5)) and RViz with Nav2's map, particles and costmaps.
   - AMCL starts at the spawn pose, so you don't need *2D Pose Estimate*.
   - Wait for `Managed nodes are active`, then check:
     ```bash
     gz topic -e -t /world/obstacles/dynamic_pose/info -n 1 --json-output | grep -o '"name":"my_bot"'
     ros2 topic echo --once /amcl_pose | head -8    # a pose near (0, 0)
     ros2 topic hz /scan                            # ~10 Hz is healthy; ~4 Hz means the sim is running slow
     ```
   - Then run the two `park_stats.py` commands from Step 7.
3. **Clean up between the two simulations.** Both publish `/clock` and `/tf` on the same ROS domain, so they must never run together:
   ```bash
   pkill -f "gz sim"; pkill -f rviz2; ros2 daemon stop; ros2 daemon start
   ros2 node list          # should be empty
   ```
4. **Arm at the station:**
   1. Launch the UR5e with `gazebo_gui:=true` to watch it, and MoveIt with RViz (Step 5).
   2. Check `ros2 control list_controllers` shows `scaled_joint_trajectory_controller` active.
   3. Run `cell_scene.py remove`, then start `fake_camera_m9.py --d 0.68` in its own terminal.
   4. In RViz, **Add → By topic → `/wrist/color/image_raw` → Image** to see the wrist view. No TF is needed.
   5. Run `collect_wrist.py` (watch the 16 calibration moves), `calibrate_wrist.py --samples wrist_samples.npz`, then `station_pick.py` with and without `--no-correct`, and finally `check_station_debug.py`.
   6. RViz shows the tote collision boxes placed where the camera saw the tote. With `--no-correct` they stay at the nominal 0.68 m.
5. **For the measured numbers, turn the GUIs down.** With the Gazebo GUI (~280 % CPU) and RViz (~240 %) open on a 3.6 GB WSL instance, the load average reached 12–15 on 12 cores and planning took 10–250 s per park. Use `gazebo_gui:=false`, keep RViz minimised, and check that `uptime` shows a load well below the core count.
6. **Calibration file:** `calibrate_wrist.py` without `--samples` overwrites `wrist_calibration.json` with the simulated-data result. Re-run it with `--samples wrist_samples.npz` before `station_pick.py`.

### Module 9 results

| Metric | Result | Reference |
|---|---|---|
| Wrist-camera calibration (hidden 4 mm / 1.5°) | 1.30 mm / 0.19° simulated; **2.21–2.23 mm / 0.03–0.05°** on the Gazebo arm | ≈ 1.3 mm / 0.19° |
| Same data, wrong pair order | 784 mm / 55–58° | hundreds of mm |
| Best park distance | 0.71 m nominal; 0.68 m robust at 4 cm / 3° | ≈ 0.71 m, closer with noise |
| Offline picks, 1.5 cm / 1°: `map` / `look-raw` / `look` (jaw) | 7 % / 89 % / **96 %** (`look`: 100 % with suction) | ≈ 7 % / 90 % / 96 % |
| Gazebo UR5e picks, 1.5 cm / 1° | **9 / 10** corrected vs 6 / 10 uncorrected | n/a |
| Fetch mission, capacity 1 → 5 | 107.1 → **26.2 s per item** | ≈ 107 → 26 s |
| Bookkeeping == drop station, with faults | **100 / 100** missions | n/a |
| Unit tests | **16 / 16** | 16 |

---

## 14. Testing

Every module's maths is tested against hand-worked examples before it touches ROS:

```bash
cd module1_kinematics && python3 -m pytest -v
```

| Suite | Tests | Covers |
|---|---|---|
| `module1_kinematics` | 32 | rotations, RPY, Rodrigues, transforms, FK, Jacobian vs finite differences, singularities, IK |
| `module2_control` | 16 | cubic/quintic worked examples, min duration, sync, PID stability, delay, windup |
| `module3_planning` | 10 | steering, collision-check counts, narrow passages, shortcutting, curvature limit |
| `module4_perception` | 17 | projection, back-projection, RANSAC, PCA, min-area rect, circle fit, Kabsch, symmetric errors |
| `module5_handeye` | 18 | log map, Kabsch, motion pairs, AX = XB, conditioning, marker solve, residuals |
| `module6_grasping` | 14 | grasp frames, box/cylinder grasps, antipodal test, sampler, collisions, score, suction |
| `module7_behaviour_trees` | 16 | every node's tick rules, halting, the order tree under faults |
| `capstone` | 11 | item counting, k-means, item fit, height map, collisions, outcomes, queue accounting |
| `module9_mobile` | 16 | SE(2) frame chain, lever-arm covariance, eye-in-hand pairs, docking convergence, tip-over, tote fit, park scoring, mission batching and honesty under faults |
| **Total** | **150** | **all passing** |

---

## 15. What broke, and what I learned

- **IK is local.** 28 % of single-seed DLS solves failed by converging to the wrong arm branch. Random restarts took it to 97 %. Later, seeding the grasp IK *from the pre-grasp solution* (and rejecting big joint jumps) was what kept straight-down approaches from flipping the elbow.
- **"Home" is a singularity.** The UR's all-zeros and straight-up poses have zero manipulability, so every pick sequence starts from a healthy elbow-up READY pose.
- **The first full pick failed at stage 1** with `NO_IK_SOLUTION` for the pre-grasp. Debugging the MoveIt client was the first time the whole stack had to agree on frames, seeds and tool offsets.
- **Coarse collision checking lies.** 2 of 20 "successful" toy plans went straight through an obstacle when re-checked at 2 mm.
- **Starve a sampling planner and it fails silently:** OMPL with a 5 ms budget dropped from 100 % to 30 % success.
- **Waypoint content changes the controller.** Positions only give a linear JTC interpolation and a staircase of tracking error; full quintic waypoints give a smooth one.
- **One cycle of delay halves the stable gain.** That is why the real-time `update()` must never block, allocate or log.
- **Residuals can look perfect on a useless calibration.** Wrist-only motions gave 2.5 mm residuals and a camera estimate 1 m and 94° wrong. Check conditioning first, always.
- **Calibration is the difference between 46 mm and 1.7 mm**, and between missing every grasp and hitting them.
- **Touching items break blob detection.** Flagging `merged?` is better than a confident wrong pose; counting by area and k-means splitting fixed most of it.
- **Scripts look fast and lie.** The scripted pipeline was "done" in 39 s per order and wrong on 71 % of orders, with the robot's count disagreeing with the bin on 36. The behaviour tree was right on 97.5 % and never lied.
- **Retries don't fix correlated failures.** Re-perceiving does.
- **Profile before optimising.** The capstone speed-up came from skipping a redundant camera frame, not returning to READY, replacing point counting with a height map, and an O(n²) loop I only found by profiling.
- **Log every tick.** Because every status change goes to a JSON-lines log, `report.py` can say where the time goes (thinking vs moving vs returning) and which node failed, without re-running anything. That is how I found the redundant camera frame and the trip back to READY.
- **A mobile base never parks where you told it.** Nav2 calls 25 cm / 14° "arrived" with my parameters, and even 1.5 cm / 1° at the base becomes centimetres at the gripper, 0.7 m away. Planning from the map and trusting the park is the wrong model. Look again from where you actually are.
- **Eye-in-hand is not eye-to-hand.** The same 16 arm poses and the same solver gave 2.2 mm with the right motion pairs and 784 mm with Module 5's pair order.
- **A frame that lies about when it was taken is worse than no frame.** On an overloaded laptop (Gazebo GUI + RViz on 3.6 GB of WSL RAM) the camera rendered from an arm pose that was seconds old, and the robot paired it with the current one. It got 1 / 8 picks right with code that was correct offline. Stamping frames at the moment the pose is sampled, rejecting stale ones, and giving TF its own thread brought it to 9 / 10.
- **Check the bridge, not only your code.** `ros_gz_bridge` converts Gazebo's pose list with every frame name empty, so a script looking for `my_bot` by name never finds it. Reading the same topic with `gz topic --json-output` keeps the names.
---

## 16. Media index

### Images (`docs/images/`)

| File | Shows |
|---|---|
| `capstone_cell_architecture.png` | capstone architecture: order queue → order tree → perceive / plan grasp / move → cell |
| `Screenshot 2026-12-01 083006.png` | Module 7 cell in RViz (tote + bin A) |
| `Screenshot 2026-12-01 083027.png` | Module 7 tree trace on the Gazebo UR5e, ending in a reported shortage |
| `Screenshot 2026-12-01 083033.png` | VS Code + WSL with Gazebo, move_group and the camera running side by side |
| `Screenshot 2026-12-01 083454.png` | Module 7 statistics: retries 1 / 2 / 3 over 200 orders each |
| `Screenshot 2026-12-01 124729.png` | Capstone cell in RViz with bins A and B |

### Videos (`docs/videos/`)

| Video | Module | Shows |
|---|---|---|
| [`module3_pick_sequence.mp4`](docs/videos/module3_pick_sequence.mp4) | 3 | full pick-and-place sequence in MoveIt |
| [`module3_pick_sequence_long.mp4`](docs/videos/module3_pick_sequence_long.mp4) | 3 | longer run of the pick sequence |
| [`module4_perception_to_planning_scene.mp4`](docs/videos/module4_perception_to_planning_scene.mp4) | 4 | camera detections inserted into the planning scene |
| [`module5_calibration_poses.mp4`](docs/videos/module5_calibration_poses.mp4) | 5 | arm moving through hand-eye calibration poses |
| [`module6_grasp_pick_part1.mp4`](docs/videos/module6_grasp_pick_part1.mp4) | 6 | grasp-planned pick, part 1 |
| [`module6_grasp_pick_part2.mp4`](docs/videos/module6_grasp_pick_part2.mp4) | 6 | grasp-planned pick, part 2 |
| [`module7_order_tree_ur5e.mp4`](docs/videos/module7_order_tree_ur5e.mp4) | 7 | order behaviour tree driving the UR5e |
| [`capstone_order_queue.mp4`](docs/videos/capstone_order_queue.mp4) | Capstone | full order queue into bins A and B |

### Plots generated by the modules

| | | |
|---|---|---|
| ![](module2_control/delay_stability.png)<br>**M2** `delay_stability.png`: PID gain vs one-cycle delay | ![](module2_control/run_pos.png)<br>**M2** `run_pos.png`: JTC tracking, positions only | ![](module2_control/run_posvel.png)<br>**M2** `run_posvel.png`: JTC tracking, + velocities |
| ![](module2_control/run_posvelacc.png)<br>**M2** `run_posvelacc.png`: JTC tracking, full quintic | ![](module3_planning/toy_gap_0.30.png)<br>**M3** `toy_gap_0.30.png`: RRT-Connect + shortcut | ![](module3_planning/toy_gap_0.12.png)<br>**M3** `toy_gap_0.12.png`: narrow passage, no path |
| ![](module4_perception/scene_000.png)<br>**M4** `scene_000.png`: synthetic colour + depth frame | ![](module4_perception/scene_000_det.png)<br>**M4** `scene_000_det.png`: clusters, detections, truth | ![](module6_grasping/grasps_005_touching.png)<br>**M6** `grasps_005_touching.png`: ranked grasps |

### Data files behind the tables

| File | Rows | Columns | Used in |
|---|---|---|---|
| `module1_kinematics/ik_benchmark.csv` | 200 (100 targets × 2 modes) | `mode, i, success, iterations, restarts, pos_err_m, rot_err_rad, time_s` | §5 Step 5 |
| `module2_control/run_{pos,posvel,posvelacc}.csv` | 1630 / 1633 / 1958 samples at 500 Hz | `t` + `<joint>_ref/_act/_err` × 6 joints | §6 Step 3 |
| `module3_planning/plan_*.csv` (4 files) | 50 goals each | `i, success, code, planning_time, wall_time, path_length, straight_line, duration` | §7 Step 4 |
| `module4_perception/eval_*.csv` (4 files) | 150 items each (50 scenes) | `seed, cls, found, pos_mm, z_mm, yaw_deg, flag, time_s` | §8 Step 4 |
| `capstone/*.jsonl` | one line per behaviour-tree status change | `t, order, node, status` | §12 C5 |
| `module9_mobile/reach_map.npz` | 35 × 41 grid, 2.5 cm cells | `xs, ys, R` (normalised reach score) | §13 Step 3 |
| `module9_mobile/wrist_samples.npz` | 16 arm poses | `B` (base→tool0), `C` (camera→marker) | §13 Step 2 |
| `module9_mobile/wrist_calibration.json` | 1 transform | `parent, child, matrix, seed` | §13 Steps 2, 5 |
| `module9_mobile/station_debug/park_NN.npz` | one per park of the last `station_pick.py` run | `depth, K, T_tool, X_cal, E, d, seed` | §13 Step 5 |
