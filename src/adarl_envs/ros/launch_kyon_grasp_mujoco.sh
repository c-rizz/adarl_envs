#!/bin/bash
script_dir=$(dirname $(realpath $0))
# The URDF is the workspace's kyon_urdf, compiled as adarl compiles it, with the dagana the grasp policy is trained
# with, and kyon_mujoco.xml.xacro (actuators, options, cameras) is the workspace's kyon_mujoco one. The python running
# the compilations, ADARL_PYTHON, must have pydescriptions and the xacro fork it needs; it runs without the PYTHONPATH
# of ROS, whose own xacro would come first.
python=${ADARL_PYTHON:-/home/host/adarl_ws/virtualenv/jazzy313d/bin/python3}
xacro_compile="env -u PYTHONPATH $python -m pydescriptions.xacro_compile --root $script_dir/../descriptions"
ros2 launch ./src/adarl_envs/src/adarl_envs/ros/all_kyon_mujoco_grasp.launch \
 camera_front_down:=true arms:=true enable_mjctl:=true \
 world:=$script_dir/world_flat_ground.xml \
 urdf_xacro_cmd:="$xacro_compile -p zed_description pydescriptions://kyon_urdf/urdf/kyon_robot.urdf.xacro" \
 urdf_extra_args:="dagana_model:=boxy_slim parallel_dagana:=false dagana_teeth:=true" \
 cfg_xml_xacro_cmd:="$xacro_compile pydescriptions://kyon_mujoco/mjcf/kyon_mujoco.xml.xacro" \
 extra_xml_cmd:="xacro $script_dir/../models/cube.mjcf.xacro xyz:='0.8 0.0 0.0' " \
 "$@"
