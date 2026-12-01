#!/bin/bash
# sim_xbot_mujoco.sh for a rootless docker, whose containers' ports are not reachable from the host or the network
# until RootlessKit forwards them: forwards the ports the simulation serves, then runs sim_xbot_mujoco.sh with the
# same arguments.
#
#   sim_xbot_mujoco_rootless.sh [grasp|grasp_mjcf|loco] [launch arguments...]
#
# The ports are xbot2's zmq_io (service, cmd and state: 5557-5559), camzmq-ros2's metadata and its one camera
# (5700-5701), the link poses of xbot2_mujoco's --pose-link (5800) and its remote control (5555, enable_mjctl). With
# web_viewer:=true also the web viewer's port (web_port, default 8080), on 127.0.0.1 only, as the viewer has no
# authentication: reach it from another machine through an ssh tunnel (ssh -L 8080:localhost:8080 HOST). A port
# that something on the host already listens on, as a forward made before, is left as it is. The forwards last until
# rootless dockerd restarts.
script_dir=$(dirname $(realpath $0))
ws=$(realpath $script_dir/../../../../..)
expose=$ws/src/adarl_docker_utils/utils/expose_rootless_ports.sh

web_viewer=false
web_port=8080
for arg in "$@"; do
    case $arg in
        web_viewer:=*) web_viewer=${arg#web_viewer:=} ;;
        web_port:=*)   web_port=${arg#web_port:=} ;;
    esac
done

forward() { # port [bind-ip]
    if ss -Hltn "sport = :$1" | grep -q .; then
        return
    fi
    $expose add $1 tcp ${2:-} || exit 1
}
for port in 5555 5557 5558 5559 5700 5701 5800; do
    forward $port
done
if [ "$web_viewer" = true ]; then
    forward $web_port 127.0.0.1
fi
exec $script_dir/sim_xbot_mujoco.sh "$@"
