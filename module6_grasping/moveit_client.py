"""
Module 3 lab — a small client for MoveIt's move_group services (complete).

Talks to the move_group node started by ur_moveit.launch.py through its standard
services and actions, so there is no extra configuration to load:
    /plan_kinematic_path      GetMotionPlan          plan only (no motion)
    /compute_cartesian_path   GetCartesianPath       straight-line tool paths
    /compute_ik               GetPositionIK          MoveIt's IK (KDL), collision-aware
    /check_state_validity     GetStateValidity       is this configuration collision-free?
    /apply_planning_scene     ApplyPlanningScene     add / remove / attach objects
    /query_planner_interface  QueryPlannerInterfaces which planners exist
    /execute_trajectory       ExecuteTrajectory      send a plan to the JTC (Module 2)
"""
import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseStamped
from controller_manager_msgs.srv import ListControllers
from moveit_msgs.action import ExecuteTrajectory
from moveit_msgs.msg import (AttachedCollisionObject, CollisionObject, Constraints,
                             JointConstraint, MotionPlanRequest, MoveItErrorCodes,
                             PlanningScene, PositionIKRequest, RobotState)
from moveit_msgs.srv import (ApplyPlanningScene, GetCartesianPath, GetMotionPlan,
                             GetPositionIK, GetStateValidity, QueryPlannerInterfaces)
from rclpy.action import ActionClient
from rclpy.node import Node
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive

GROUP = "ur_manipulator"
TIP = "tool0"
FRAME = "base_link"           # coincides with the sim's "world" frame (robot base at the origin)
JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
          "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
TOOL_DOWN = (1.0, 0.0, 0.0, 0.0)   # quaternion x, y, z, w: 180 deg about x -> tool z points down
# A healthy, elbow-up, tool-down pose (manipulability 0.082). The SRDF's `home` and `up`
# are EXACTLY singular (elbow = wrist_2 = 0), which is a terrible IK seed (Module 1, §8).
READY = (0.0, -1.5708, 1.5708, -1.5708, -1.5708, 0.0)

# From moveit_msgs/msg/MoveItErrorCodes.msg (the most common ones).
ERROR_NAMES = {
    1: "SUCCESS", 0: "UNDEFINED", 99999: "FAILURE", -1: "PLANNING_FAILED",
    -2: "INVALID_MOTION_PLAN", -3: "MOTION_PLAN_INVALIDATED_BY_ENVIRONMENT_CHANGE",
    -4: "CONTROL_FAILED", -6: "TIMED_OUT", -7: "PREEMPTED", -10: "START_STATE_IN_COLLISION",
    -12: "GOAL_IN_COLLISION", -14: "GOAL_CONSTRAINTS_VIOLATED", -15: "INVALID_GROUP_NAME",
    -16: "INVALID_GOAL_CONSTRAINTS", -17: "INVALID_ROBOT_STATE", -18: "INVALID_LINK_NAME",
    -19: "INVALID_OBJECT_NAME", -21: "FRAME_TRANSFORM_FAILURE", -31: "NO_IK_SOLUTION",
}


def error_name(code: int) -> str:
    return ERROR_NAMES.get(code, str(code))


def make_pose(x, y, z, quat=TOOL_DOWN) -> Pose:
    p = Pose()
    p.position.x, p.position.y, p.position.z = float(x), float(y), float(z)
    p.orientation.x, p.orientation.y, p.orientation.z, p.orientation.w = map(float, quat)
    return p


def yaw_quat(yaw):
    return (0.0, 0.0, float(np.sin(yaw / 2)), float(np.cos(yaw / 2)))


def box_object(obj_id, size, xyz, frame=FRAME, yaw=0.0) -> CollisionObject:
    co = CollisionObject()
    co.header.frame_id = frame
    co.id = obj_id
    prim = SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(s) for s in size])
    co.primitives = [prim]
    co.primitive_poses = [make_pose(*xyz, quat=yaw_quat(yaw))]
    co.operation = CollisionObject.ADD
    return co


def cylinder_object(obj_id, radius, height, xyz, frame=FRAME) -> CollisionObject:
    co = CollisionObject()
    co.header.frame_id = frame
    co.id = obj_id
    # SolidPrimitive CYLINDER dimensions are [height, radius]
    co.primitives = [SolidPrimitive(type=SolidPrimitive.CYLINDER, dimensions=[float(height), float(radius)])]
    co.primitive_poses = [make_pose(*xyz, quat=(0.0, 0.0, 0.0, 1.0))]
    co.operation = CollisionObject.ADD
    return co


def trajectory_positions(robot_traj):
    """(N, 6) array of joint positions in JOINTS order, from a moveit_msgs/RobotTrajectory."""
    jt = robot_traj.joint_trajectory
    order = [jt.joint_names.index(j) for j in JOINTS]
    return np.array([[pt.positions[i] for i in order] for pt in jt.points])


def trajectory_duration(robot_traj) -> float:
    pts = robot_traj.joint_trajectory.points
    if not pts:
        return 0.0
    d = pts[-1].time_from_start
    return d.sec + d.nanosec * 1e-9


class MoveItClient(Node):
    def __init__(self, name="moveit_lab_client"):
        super().__init__(name)
        self.q_now = None
        self.create_subscription(JointState, "/joint_states", self._on_joints, 10)
        self.plan_srv = self.create_client(GetMotionPlan, "/plan_kinematic_path")
        self.cart_srv = self.create_client(GetCartesianPath, "/compute_cartesian_path")
        self.ik_srv = self.create_client(GetPositionIK, "/compute_ik")
        self.valid_srv = self.create_client(GetStateValidity, "/check_state_validity")
        self.scene_srv = self.create_client(ApplyPlanningScene, "/apply_planning_scene")
        self.query_srv = self.create_client(QueryPlannerInterfaces, "/query_planner_interface")
        self.exec_client = ActionClient(self, ExecuteTrajectory, "/execute_trajectory")
        self.ctrl_srv = self.create_client(ListControllers, "/controller_manager/list_controllers")
        self._controller = None

    # -- plumbing ---------------------------------------------------------------
    def _on_joints(self, msg):
        pos = dict(zip(msg.name, msg.position))
        if all(j in pos for j in JOINTS):
            self.q_now = np.array([pos[j] for j in JOINTS])

    def wait_ready(self, timeout=20.0):
        for c in (self.plan_srv, self.cart_srv, self.ik_srv, self.valid_srv,
                  self.scene_srv, self.query_srv):
            if not c.wait_for_service(timeout_sec=timeout):
                raise RuntimeError(f"service {c.srv_name} not available: is move_group running?")
        end = self.get_clock().now().nanoseconds + timeout * 1e9
        while self.q_now is None and self.get_clock().now().nanoseconds < end:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self.q_now is None:
            raise RuntimeError("no /joint_states: is the simulation running?")

    def _call(self, client, request, timeout=30.0):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        if future.result() is None:
            raise RuntimeError(f"{client.srv_name} did not answer within {timeout} s")
        return future.result()

    def current_q(self):
        rclpy.spin_once(self, timeout_sec=0.05)
        return self.q_now.copy()

    @staticmethod
    def _state(q=None) -> RobotState:
        """q=None -> 'use the current state' (an empty diff)."""
        rs = RobotState()
        rs.is_diff = True
        if q is not None:
            rs.joint_state.name = list(JOINTS)
            rs.joint_state.position = [float(x) for x in q]
        return rs

    # -- queries ----------------------------------------------------------------
    def planners(self):
        res = self._call(self.query_srv, QueryPlannerInterfaces.Request())
        return {pi.pipeline_id or pi.name: list(pi.planner_ids) for pi in res.planner_interfaces}

    def is_valid(self, q) -> bool:
        req = GetStateValidity.Request()
        req.robot_state = self._state(q)
        req.group_name = GROUP
        return self._call(self.valid_srv, req).valid

    def ik(self, pose: Pose, seed=None, avoid_collisions=True, timeout=0.5, attempts=5):
        """IK with sensible seeds: the given seed, then READY, then READY + random noise.
        Never seeds from a singular pose: KDL is a numerical solver like your Module 1 DLS."""
        rng = np.random.default_rng()
        seeds = ([np.asarray(seed, float)] if seed is not None else []) + [np.array(READY)]
        seeds += [np.array(READY) + rng.normal(0, 0.3, 6) for _ in range(attempts)]
        code = "NO_SEED"
        for s in seeds:
            q, code = self._ik_once(pose, s, avoid_collisions, timeout)
            if q is not None:
                return q, code
        return None, code

    def _ik_once(self, pose, seed, avoid_collisions, timeout):
        req = GetPositionIK.Request()
        r = PositionIKRequest()
        r.group_name = GROUP
        r.robot_state = self._state(seed)
        r.avoid_collisions = avoid_collisions
        r.ik_link_name = TIP
        r.pose_stamped = PoseStamped(pose=pose)
        r.pose_stamped.header.frame_id = FRAME
        r.timeout.sec, r.timeout.nanosec = int(timeout), int((timeout % 1) * 1e9)
        req.ik_request = r
        res = self._call(self.ik_srv, req)
        if res.error_code.val != MoveItErrorCodes.SUCCESS:
            return None, error_name(res.error_code.val)
        pos = dict(zip(res.solution.joint_state.name, res.solution.joint_state.position))
        return np.array([pos[j] for j in JOINTS]), "SUCCESS"

    # -- planning ---------------------------------------------------------------
    def plan_to_joints(self, q_goal, start_q=None, pipeline_id="ompl", planner_id="",
                       time_limit=5.0, vel_scale=0.3, acc_scale=0.3, tolerance=1e-3):
        mpr = MotionPlanRequest()
        mpr.group_name = GROUP
        mpr.start_state = self._state(start_q)
        mpr.pipeline_id = pipeline_id
        mpr.planner_id = planner_id
        mpr.num_planning_attempts = 1
        mpr.allowed_planning_time = float(time_limit)
        mpr.max_velocity_scaling_factor = float(vel_scale)
        mpr.max_acceleration_scaling_factor = float(acc_scale)
        goal = Constraints()
        for name, val in zip(JOINTS, q_goal):
            goal.joint_constraints.append(JointConstraint(
                joint_name=name, position=float(val), tolerance_above=tolerance,
                tolerance_below=tolerance, weight=1.0))
        mpr.goal_constraints = [goal]
        req = GetMotionPlan.Request(motion_plan_request=mpr)
        res = self._call(self.plan_srv, req, timeout=time_limit + 10.0).motion_plan_response
        ok = res.error_code.val == MoveItErrorCodes.SUCCESS
        return ok, res.trajectory, res.planning_time, error_name(res.error_code.val)

    def cartesian(self, waypoints, start_q=None, max_step=0.005, avoid_collisions=True):
        """Straight-line tool motion through `waypoints` (geometry_msgs/Pose in FRAME).
        Returns (fraction, trajectory). fraction < 1.0 means only part of the line was possible."""
        req = GetCartesianPath.Request()
        req.header.frame_id = FRAME
        req.start_state = self._state(start_q)
        req.group_name = GROUP
        req.link_name = TIP
        req.waypoints = list(waypoints)
        req.max_step = float(max_step)
        req.jump_threshold = 0.0          # 0 = jump detection off (see lab Step 5)
        req.avoid_collisions = avoid_collisions
        res = self._call(self.cart_srv, req)
        return res.fraction, res.solution

    # -- execution --------------------------------------------------------------
    TRAJECTORY_CONTROLLERS = ("scaled_joint_trajectory_controller", "joint_trajectory_controller")

    def active_trajectory_controller(self):
        """Ask ros2_control which trajectory controller is ACTIVE right now.
        The UR sim can come up with either the plain or the scaled JTC (Module 2, Step 5:
        exactly one controller owns the joints at a time)."""
        if self._controller is None:
            if not self.ctrl_srv.wait_for_service(timeout_sec=5.0):
                raise RuntimeError("/controller_manager/list_controllers not available")
            res = self._call(self.ctrl_srv, ListControllers.Request())
            active = [c.name for c in res.controller if c.state == "active"]
            found = [n for n in self.TRAJECTORY_CONTROLLERS if n in active]
            if not found:
                raise RuntimeError(f"no active trajectory controller; active controllers: {active}")
            self._controller = found[0]
            self.get_logger().info(f"executing on {self._controller}")
        return self._controller

    def execute(self, robot_traj, controller=None, timeout=60.0):
        if not self.exec_client.wait_for_server(timeout_sec=10.0):
            raise RuntimeError("/execute_trajectory not available")
        controller = controller or self.active_trajectory_controller()
        goal = ExecuteTrajectory.Goal(trajectory=robot_traj, controller_names=[controller])
        send = self.exec_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send, timeout_sec=10.0)
        handle = send.result()
        if handle is None or not handle.accepted:
            return False, "REJECTED"
        res = handle.get_result_async()
        rclpy.spin_until_future_complete(self, res, timeout_sec=timeout)
        if res.result() is None:
            return False, "TIMED_OUT_WAITING"
        code = res.result().result.error_code.val
        return code == MoveItErrorCodes.SUCCESS, error_name(code)

    # -- planning scene ---------------------------------------------------------
    def apply(self, world_objects=(), attached=()):
        scene = PlanningScene()
        scene.is_diff = True
        scene.robot_state.is_diff = True
        scene.world.collision_objects = list(world_objects)
        scene.robot_state.attached_collision_objects = list(attached)
        return self._call(self.scene_srv, ApplyPlanningScene.Request(scene=scene)).success

    def remove(self, *ids):
        objs = []
        for i in ids:
            co = CollisionObject()
            co.header.frame_id = FRAME
            co.id = i
            co.operation = CollisionObject.REMOVE
            objs.append(co)
        return self.apply(world_objects=objs)

    def attach(self, obj_id, link=TIP, touch_links=("tool0", "flange", "wrist_3_link")):
        """Move an existing WORLD object onto the robot: it now moves with `link`."""
        aco = AttachedCollisionObject()
        aco.link_name = link
        aco.object.id = obj_id
        aco.object.header.frame_id = FRAME
        aco.object.operation = CollisionObject.ADD
        aco.touch_links = list(touch_links)
        return self.apply(attached=[aco])

    def detach(self, obj_id, link=TIP):
        """Put an attached object back into the world where it currently is."""
        aco = AttachedCollisionObject()
        aco.link_name = link
        aco.object.id = obj_id
        aco.object.operation = CollisionObject.REMOVE
        return self.apply(attached=[aco])
