#!/bin/bash
# The grasping scene of launch_kyon_grasp_mujoco.sh, with the whole model assembled by adarl as the grasping env
# assembles it (kyon_grasp_scene.yaml), instead of converted from the URDF by xbot2_mujoco.
#
# xbot2_mujoco runs adarl's mjcf_export itself and reads the model from its output, so the python running it,
# ADARL_PYTHON (default: python3), must have adarl and pydescriptions where the simulator runs.
script_dir=$(dirname $(realpath $0))
python=${ADARL_PYTHON:-python3}

# arms and camera_front_down as in kyon_grasp_scene.yaml: they select the URDF, SRDF and kyon_mujoco.xml.xacro
# that xbot2_mujoco is given, which must match the robot in the model
exec ros2 launch $script_dir/all_kyon_ros2_mjcf.launch.xml \
 mjcf_cmd:="$python -m adarl.adapters.mjcf_export $script_dir/kyon_grasp_scene.yaml" \
 world:=$script_dir/world_flat_ground.xml \
 arms:=true camera_front_down:=true \
 "$@"
