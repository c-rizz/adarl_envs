#!/bin/bash
script_dir=$(dirname $(realpath $0))
ros2 launch ./src/adarl_envs/src/adarl_envs/ros/all_kyon_mujoco_grasp.launch \
 camera_front_down:=true arms:=true \
 world:=$script_dir/world_flat_ground.xml \
 extra_xml_cmd:="xacro $script_dir/../models/cube.mjcf.xacro xyz:='0.8 0.0 0.0' "