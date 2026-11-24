#!/bin/bash
# sim_xbot_mujoco.sh for a rootless docker, whose containers' ports are not reachable from the host or the network
# until RootlessKit forwards them: forwards the ports the simulation serves, then runs sim_xbot_mujoco.sh with the
# same arguments.
#
#   sim_xbot_mujoco_rootless.sh [grasp|grasp_mjcf|loco] [launch arguments...]
#
# The ports are xbot2's zmq_io (service, cmd and state: 5557-5559), camzmq-ros2's metadata and its one camera
# (5700-5701) and the link poses of xbot2_mujoco's --pose-link (5800). A port that something on the host already
# listens on, as a forward made before, is left as it is. The forwards last until rootless dockerd restarts.
script_dir=$(dirname $(realpath $0))
ws=$(realpath $script_dir/../../../../..)
expose=$ws/src/adarl_docker_utils/utils/expose_rootless_ports.sh

for port in 5557 5558 5559 5700 5701 5800; do
    if ss -Hltn "sport = :$port" | grep -q .; then
        continue
    fi
    $expose add $port tcp || exit 1
done
exec $script_dir/sim_xbot_mujoco.sh "$@"
