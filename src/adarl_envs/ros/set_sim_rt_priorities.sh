#!/bin/bash
# Gives the simulation's timing-critical threads real-time (SCHED_FIFO) priority once they have started:
#  - xbot2's rt_main thread, at XBOT_RT_PRIO (default 60, as xbotcore_kyon_ros2.yaml asks for it). This xbot2 build,
#    without XBOT2_REALTIME, ignores the configured policy and runs every thread as SCHED_OTHER.
#  - only if SIM_RT_PRIO is set, the MuJoCo simulator's main thread, which steps the physics, at SIM_RT_PRIO (e.g. 50:
#    below xbot2's control loop, so that the loop preempts it on a shared core). It keeps the normal priority by
#    default: SCHED_FIFO 50 left the durations of its control loop's stages and its overruns unchanged.
# Both are set with --reset-on-fork: the threads and processes they start afterwards (ROS, DDS, zmq, multiprocessing
# helpers) do not inherit the real-time policy.
# Needs a real-time priority limit (ulimit -r) of at least the higher of the two; with a lower one it only warns, and
# both keep the normal priority. It waits up to RT_PRIO_TIMEOUT_SEC (default 120) for the threads to appear.
# Run in the background inside the container by sim_xbot_mujoco.sh.
xbot_prio=${XBOT_RT_PRIO:-60}
sim_prio=${SIM_RT_PRIO:-}
timeout_sec=${RT_PRIO_TIMEOUT_SEC:-120}
log() { echo "[set_sim_rt_priorities] $*" >&2; }

limit=$(ulimit -r)
max_prio=$(( xbot_prio > ${sim_prio:-0} ? xbot_prio : ${sim_prio:-0} ))
if [ "$limit" != unlimited ] && [ "$limit" -lt "$max_prio" ]; then
    log "the real-time priority limit (ulimit -r) is $limit, below $max_prio: xbot2 and the simulator keep the normal priority"
    exit 0
fi

xbot_tid=
sim_pid=
for (( i = 0; i < timeout_sec; i++ )); do
    if [ -z "$xbot_tid" ]; then
        tid=$(ps -eLo tid,comm | awk '$2 == "rt_main" {print $1; exit}')
        if [ -n "$tid" ] && chrt -f -R -p "$xbot_prio" "$tid"; then
            xbot_tid=$tid
            log "xbot2 rt_main (tid $tid) set to SCHED_FIFO $xbot_prio"
        fi
    fi
    if [ -n "$sim_prio" ] && [ -z "$sim_pid" ]; then
        # The python process itself, not a shell that launched it
        pid=$(pgrep -o -f '^[^ ]*python[0-9.]* -m xbot2_py_mujoco\.simulate')
        # Only the main thread, the one stepping the physics: chrt -p without -a leaves the other threads as they are
        if [ -n "$pid" ] && chrt -f -R -p "$sim_prio" "$pid"; then
            sim_pid=$pid
            log "simulator main thread (pid $pid) set to SCHED_FIFO $sim_prio"
        fi
    fi
    if [ -n "$xbot_tid" ] && { [ -z "$sim_prio" ] || [ -n "$sim_pid" ]; }; then
        exit 0
    fi
    sleep 1
done
[ -z "$xbot_tid" ] && log "xbot2's rt_main thread did not appear within ${timeout_sec}s: it keeps the normal priority"
[ -n "$sim_prio" ] && [ -z "$sim_pid" ] && log "the simulator did not appear within ${timeout_sec}s: it keeps the normal priority"
exit 0
