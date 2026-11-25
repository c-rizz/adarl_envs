#!/bin/bash
script_dir=$(dirname $(realpath $0))
# The URDF is the workspace's kyon_urdf, compiled as adarl compiles it, and kyon_mujoco.xml.xacro (actuators, options,
# cameras) is the workspace's kyon_mujoco one. The python running the compilations, ADARL_PYTHON, must have
# pydescriptions and the xacro fork it needs; it runs without the PYTHONPATH of ROS, whose own xacro would come first.
python=${ADARL_PYTHON:-/home/host/adarl_ws/virtualenv/jazzy313d/bin/python3}
xacro_compile="env -u PYTHONPATH $python -m pydescriptions.xacro_compile --root $script_dir/../descriptions"
ros2 launch ./src/adarl_envs/src/adarl_envs/ros/all_kyon_ros2.launch.xml \
 simulator:=mujoco scene_camera:=true camera_front_down:=true arms:=false \
 world:=$script_dir/world_follow_camera.xml \
 urdf_xacro_cmd:="$xacro_compile -p zed_description pydescriptions://kyon_urdf/urdf/kyon_robot.urdf.xacro" \
 cfg_xml_xacro_cmd:="$xacro_compile pydescriptions://kyon_mujoco/mjcf/kyon_mujoco.xml.xacro" \
 "$@"
