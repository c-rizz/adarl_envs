#!/bin/bash
# Runs one of the xbot2_mujoco launchers next to this script from the host, inside the xbot2_mujoco container.
#
#   sim_xbot_mujoco.sh [grasp|grasp_mjcf|loco] [launch arguments...]
#
# The scene defaults to grasp, and the launch arguments go to ros2 launch, e.g. headless:=true. From a terminal it
# runs in the foreground and Ctrl+C stops the whole launch; without one, stopping docker exec leaves the launch
# running in the container. web_viewer:=true (web_port:=8080) shows the simulation in a browser instead of a window. The container is XBOT_CONTAINER (default adarl-jazzy-2404-xbot-mujoco), which is
# started if it is stopped and must mount the home as /home/host.
container=${XBOT_CONTAINER:-adarl-jazzy-2404-xbot-mujoco}
scene=${1:-grasp}
[ $# -gt 0 ] && shift
case $scene in
    grasp)      launcher=launch_kyon_grasp_mujoco.sh ;;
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
# The whole simulation (simulator, xbot2, camera publisher) runs on the CPUs in SIM_CPUS (taskset list, e.g. 12-15 to
# keep it away from what else runs on the machine); by default, empty, it is not pinned.
sim_cpus=${SIM_CPUS-}
# The simulator's unix sockets (/tmp/mj_simulator_server.sock*) that a previous simulation left in the container are
# removed before launching, as xbot2-core fails to bind one that exists; with a simulation still running in the
# container (an xbot2-core process) it does not launch.
# Without a display (e.g. over ssh, with web_viewer:=true or headless:=true) the simulated cameras need MUJOCO_GL=egl
exec docker exec $tty_flags -w $ws_container -e DISPLAY=$DISPLAY ${MUJOCO_GL:+-e MUJOCO_GL=$MUJOCO_GL} -e SIM_CPUS=$sim_cpus $container bash -c \
    '. src/adarl_envs/setup_ros2xbot_sim.sh; . virtualenv/xbot2_mujoco/bin/activate
     if pgrep -x xbot2-core > /dev/null; then echo "A simulation is already running in the container" >&2; exit 1; fi
     rm -f /tmp/mj_simulator_server.sock /tmp/mj_simulator_server.sock.client.*
     [ -n "$SIM_CPUS" ] && { taskset -c -p "$SIM_CPUS" $$ > /dev/null || exit 1; }
     "$(dirname "$0")"/set_sim_rt_priorities.sh & exec "$0" "$@"' \
    $script_dir_container/$launcher "$@"
