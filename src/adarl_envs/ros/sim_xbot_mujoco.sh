#!/bin/bash
# Runs one of the xbot2_mujoco launchers next to this script from the host, inside the xbot2_mujoco container.
#
#   sim_xbot_mujoco.sh [grasp|grasp_mjcf|loco] [launch arguments...]
#
# The scene defaults to grasp, and the launch arguments go to ros2 launch, e.g. headless:=true. From a terminal it
# runs in the foreground and Ctrl+C stops the whole launch; without one, stopping docker exec leaves the launch
# running in the container. The container is XBOT_CONTAINER (default adarl-jazzy-2404-xbot-mujoco), which is
# started if it is stopped and must mount the home as /home/host.
container=${XBOT_CONTAINER:-adarl-jazzy-2404-xbot-mujoco}
scene=${1:-grasp}
[ $# -gt 0 ] && shift
case $scene in
    grasp)      launcher=launch_kyon_grasp_mujoco.sh ;;
    grasp_mjcf) launcher=launch_kyon_grasp_mujoco_mjcf.sh ;;
    loco)       launcher=launch_kyon_loco_mujoco.sh ;;
    *) echo "Unknown scene '$scene', use grasp, grasp_mjcf or loco" >&2; exit 1 ;;
esac
script_dir=$(dirname $(realpath $0))
# The launchers find the launch files from the workspace, adarl_ws, as working directory
ws=$(realpath $script_dir/../../../../..)
if [ "${ws#$HOME/}" = "$ws" ]; then
    echo "The workspace $ws is not in $HOME, so it is not in the container" >&2; exit 1
fi
ws_container=/home/host/${ws#$HOME/}
script_dir_container=/home/host/${script_dir#$HOME/}

if [ "$(docker inspect -f '{{.State.Running}}' $container)" != true ]; then
    docker start $container > /dev/null || exit 1
fi
tty_flags=-i
[ -t 0 ] && [ -t 1 ] && tty_flags=-it
exec docker exec $tty_flags -w $ws_container -e DISPLAY=$DISPLAY $container bash -c \
    '. src/adarl_envs/setup_ros2xbot_sim.sh; . virtualenv/xbot2_mujoco/bin/activate; exec "$0" "$@"' \
    $script_dir_container/$launcher "$@"
