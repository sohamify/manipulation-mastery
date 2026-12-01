"""
Capstone — one command brings up the whole cell (complete).

    ros2 launch ./cell.launch.py                        # separated tote
    ros2 launch ./cell.launch.py touching:=false seed_tote:=4

Then, in another terminal:  python3 run_queue.py --cell ros --log run.jsonl
Starts: the UR5e simulation, MoveIt (after 10 s), the camera, and the cell's collision
scene (after 30 s, once MoveIt is up). Ctrl-C stops everything.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, TimerAction
from launch.conditions import IfCondition, UnlessCondition
from launch.substitutions import LaunchConfiguration

HERE = os.path.dirname(os.path.abspath(__file__))


def generate_launch_description():
    touching = LaunchConfiguration("touching")
    seed_tote = LaunchConfiguration("seed_tote")
    camera = ["python3", "fake_camera_m8.py", "--seed-tote", seed_tote, "--calib", "calibration.json"]
    return LaunchDescription([
        DeclareLaunchArgument("touching", default_value="false"),
        DeclareLaunchArgument("seed_tote", default_value="0"),
        ExecuteProcess(cmd=["ros2", "launch", "ur_simulation_gz", "ur_sim_control.launch.py", "ur_type:=ur5e",
                            "gazebo_gui:=false", "launch_rviz:=false"], output="screen"),
        TimerAction(period=10.0, actions=[
            ExecuteProcess(cmd=["ros2", "launch", "ur_moveit_config", "ur_moveit.launch.py", "ur_type:=ur5e",
                                "use_sim_time:=true", "launch_rviz:=true"], output="screen")]),
        ExecuteProcess(cmd=camera + ["--touching"], cwd=HERE, output="screen", condition=IfCondition(touching)),
        ExecuteProcess(cmd=camera, cwd=HERE, output="screen", condition=UnlessCondition(touching)),
        TimerAction(period=30.0, actions=[
            ExecuteProcess(cmd=["python3", "cell_scene.py", "add"], cwd=HERE, output="screen")]),
    ])
