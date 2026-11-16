#!/usr/bin/env python3
"""Scripted squeeze-and-hold test of the gripper's grasp on the cube, to compare contact settings.

No policy is involved. Every env holds the robot at its homing pose, opens the gripper, gets the cube
placed between the jaws, closes on it, holds it and then shakes the arm. Each env is one test
condition (how deep the cube sits along the jaws, how it is rotated about the clamp axis, how hard
it is squeezed), and each run is one variant of the contact settings (VARIANTS). The cube's motion
is measured in the frame of the fixed jaw, so it does not depend on how the robot stands.

While the gripper closes the cube is kept in place against gravity by a velocity correction at
every env step, which is removed once the grasp is squeezed.

Usage, one run per variant:
    MUJOCO_GL=egl python3 grasp_friction_test.py --mode mujoco --variant baseline
    python3 grasp_friction_test.py --mode mjx --variant elliptic --gripper parallel
Each run writes its per-env results and time series in <out-folder>/<mode>_<variant>[_<gripper>]/, and appends
one row to <out-folder>/summary.csv.
"""
from __future__ import annotations
import argparse
import csv
import math
import os
import time
import numpy as np
import torch as th
import adarl.utils.dbg.ggLog as ggLog
from adarl.utils.utils import th_quat_rotate, th_quat_conj, quat_mul_xyzw, quat_angle_xyzw
from adarl_envs.experiments.grasp_play import grasp_builder_and_args
from adarl_envs.experiments.grasp_builder import runner_builder

ROBOT = "kyon"
BASE_LINK = (ROBOT, "dagana_1_base") # carries the fixed jaw
CLAMP_JOINT = (ROBOT, "dagana_1_clamp_joint")
SHAKE_JOINT = (ROBOT, "shoulder_pitch_1")
CUBE_LINK = ("cube", "cube")
CUBE_GEOM = "cube#collision"
JAW_GEOMS = [f"{ROBOT}#dagana_1_{part}_collision" for part in ("base_jaw", "base_tip", "claw_jaw", "claw_tip")]
# Where the cube is placed from: a point on the face of the fixed jaw (in the dagana_1_base frame) and
# the one facing it on the claw (in the dagana_1_claw frame), 0.07m from where the jaws start
JAW_POINTS = ((0.0, -0.0145, 0.151), (-0.107, 0.0, -0.0362125))
TIP_GEOMS = [g for g in JAW_GEOMS if "_tip_" in g] # only the revolute gripper has them
# The gripper to test, as the gripper_type robot option: the clamp joint is in radians for the revolute
# one and is the gap between the jaws in meters for the parallel one
GRIPPERS = ("revolute", "parallel")
JAW_TIP_RADIUS = {"revolute" : 0.01, "parallel" : 0.0} # the cylinder at the tip of each jaw
GRIPPER_OPEN_POS = {"revolute" : 0.6, "parallel" : 0.085}
GRIPPER_OPEN_TOLERANCE = {"revolute" : 0.01, "parallel" : 0.001}

ELLIPTIC = {"cone" : 1, "impratio" : 10.0} # mjCONE_ELLIPTIC, with friction stiffer than the normal force
TORSIONAL = {"condim" : 4, "friction" : np.array([1.0, 0.03, 0.0001])}
GRIPPY_JAWS = {"condim" : 4, "friction" : np.array([1.8, 0.03, 0.0001]), "priority" : 1}
SOFT = {"solref" : np.array([0.04, 1.0]), "solimp" : np.array([0.7, 0.95, 0.004, 0.5, 2.0])} # the jaws sink into the cube more
# Each variant is applied on top of the training's settings (solve_grasp_env.py)
VARIANTS : dict[str, dict[str, dict]] = {
    "baseline" :        {"opt" : {}, "geoms" : {}},
    "elliptic" :        {"opt" : ELLIPTIC, "geoms" : {}},
    "torsional" :       {"opt" : {}, "geoms" : {g : TORSIONAL for g in JAW_GEOMS + [CUBE_GEOM]}},
    "elliptic_torsional" : {"opt" : ELLIPTIC, "geoms" : {g : TORSIONAL for g in JAW_GEOMS + [CUBE_GEOM]}},
    "elliptic_grippy" : {"opt" : ELLIPTIC, "geoms" : {**{g : GRIPPY_JAWS for g in JAW_GEOMS}, CUBE_GEOM : TORSIONAL}},
    "soft" :            {"opt" : {}, "geoms" : {g : SOFT for g in JAW_GEOMS + [CUBE_GEOM]}},
    "elliptic_soft" :   {"opt" : ELLIPTIC, "geoms" : {g : SOFT for g in JAW_GEOMS + [CUBE_GEOM]}},
}

# The conditions, one env for each combination
DEPTHS_M = (0.01, -0.015, -0.04)  # cube centre along the jaw, from the jaws' reference points: >0 is towards the tips
TILTS_DEG = (0.0, 22.5, 45.0)     # cube rotation about the clamp axis: 0 has its faces along the jaws
SQUEEZE_STEPS = (3, 8, -1)        # steps the gripper keeps closing for after it holds the cube, -1: never stops

OPEN_MAX_STEPS = 60
SETTLE_STEPS = 5
PLACEMENT_GAP_M = 0.006   # between the cube and the fixed jaw's tip when it is placed
CLOSE_MAX_STEPS = 75
HOVER_SQUEEZE_STEPS = 8   # when the squeeze never stops, the cube is left to itself after this many steps
HOLD_SEC = 5.0
SHAKE_PERIOD_SEC = 1.0
SHAKE_PERIODS = 2
SHAKE_ACTION = 0.5
DRIFT_WINDOW_SEC = 2.0


def axis_angle_quat_xyzw(axis_xyz : th.Tensor, angle : th.Tensor) -> th.Tensor:
    return th.cat([axis_xyz*th.sin(angle/2).unsqueeze(-1), th.cos(angle/2).unsqueeze(-1)], dim=-1)

def build_env_args(mode : str, variant : str, gripper : str) -> tuple[dict, float]:
    _, env_builder_args, step_length_sec = grasp_builder_and_args({"mode" : mode, "robot" : ROBOT, "no_obs_cam" : True,
                                                                   "resolution" : 240, "record" : False,
                                                                   "verbose_recording" : False, "gui" : False,
                                                                   "rt_factor" : 1.0})
    env_builder_args.update({
        "enable_rendering" : False,
        "quiet" : True,
        # As in solve_grasp_env.py
        "mjx_opt_preset" : "mujoco_default",
        "mjx_opt_override" : {"impratio" : 1.0, **VARIANTS[variant]["opt"]},
        "mjx_geom_overrides" : {g : v for g, v in VARIANTS[variant]["geoms"].items()
                                if gripper == "revolute" or g not in TIP_GEOMS},
        "robot_options" : {**env_builder_args["robot_options"], "gripper_type" : gripper},
    })
    return env_builder_args, step_length_sec

def run_test(mode : str, variant : str, gripper : str, out_folder : str):
    conditions = [(d, t, s) for d in DEPTHS_M for t in TILTS_DEG for s in SQUEEZE_STEPS]
    num_envs = len(conditions)
    run_folder = os.path.join(out_folder, f"{mode}_{variant}" + ("" if gripper == "revolute" else f"_{gripper}"))
    tip_radius = JAW_TIP_RADIUS[gripper]
    os.makedirs(run_folder, exist_ok=True)
    env_builder_args, dt = build_env_args(mode, variant, gripper)
    shake_period_steps = round(SHAKE_PERIOD_SEC/dt)
    # By the time the shake starts every env has been holding for at least HOLD_SEC
    shake_start = CLOSE_MAX_STEPS + max(max(SQUEEZE_STEPS), HOVER_SQUEEZE_STEPS) + round(HOLD_SEC/dt)
    test_steps = shake_start + SHAKE_PERIODS*shake_period_steps
    env_builder_args["max_steps_per_episode"] = OPEN_MAX_STEPS + SETTLE_STEPS + test_steps + 1
    runner = runner_builder(seed=0, run_folder=run_folder, num_envs=num_envs, env_builder_args=env_builder_args,
                            autoreset=False, quiet=True)
    env = runner.get_base_env()
    adapter = env._adapter
    device = env._configuration.init_args.th_device
    controlled_joints = [tuple(j) for j in env._configuration.joints_agent_controlled]
    clamp_act = controlled_joints.index(CLAMP_JOINT)
    shake_act = controlled_joints.index(SHAKE_JOINT)
    jaw_points = th.tensor(JAW_POINTS, device=device)
    cube_half = env._cube_base_size/2
    sim_dt = float(adapter._mj_model.opt.timestep)
    gravity = -float(adapter._mj_model.opt.gravity[2])
    depth = th.tensor([c[0] for c in conditions], device=device)
    tilt = th.tensor([math.radians(c[1]) for c in conditions], device=device)
    squeeze = th.tensor([c[2] for c in conditions], device=device)
    sustained = squeeze < 0
    hover_steps = th.where(sustained, HOVER_SQUEEZE_STEPS, squeeze)
    actions = th.zeros((num_envs,) + tuple(runner.single_action_space.shape), device=device)

    def clamp_state():
        return adapter.getJointsState([CLAMP_JOINT])[:, 0] # position, velocity, effort
    def jaws_touching_cube():
        return adapter.check_colliding_links()[:, env._num_feet_collision_pairs:].to(th.bool)

    runner.reset()
    # Open the gripper
    for _ in range(OPEN_MAX_STEPS):
        if th.all(clamp_state()[:, 0] >= GRIPPER_OPEN_POS[gripper] - GRIPPER_OPEN_TOLERANCE[gripper]):
            break
        actions[:] = 0
        actions[:, clamp_act] = 1.0
        runner.step(actions)
    actions[:] = 0
    for _ in range(SETTLE_STEPS):
        runner.step(actions)

    # Place the cube beside the fixed jaw, with the claw closing onto it
    jaw_links = adapter.getLinksState(env._grasping_conf.grasping_init_args.manipulator_tip_links)
    base_pos, base_quat = jaw_links[:, 0, :3], jaw_links[:, 0, 3:7]
    fixed_point = base_pos + th_quat_rotate(jaw_points[0].expand(num_envs, 3), base_quat)
    claw_point = jaw_links[:, 1, :3] + th_quat_rotate(jaw_points[1].expand(num_envs, 3), jaw_links[:, 1, 3:7])
    jaw_axis = th_quat_rotate(th.tensor([0.0, 0.0, 1.0], device=device).expand(num_envs, 3), base_quat)   # towards the tip
    clamp_axis = th_quat_rotate(th.tensor([1.0, 0.0, 0.0], device=device).expand(num_envs, 3), base_quat)
    opening = claw_point - fixed_point
    opening = opening - jaw_axis*(opening*jaw_axis).sum(-1, keepdim=True) - clamp_axis*(opening*clamp_axis).sum(-1, keepdim=True)
    jaw_gap = opening.norm(dim=-1) - 2*tip_radius
    jaw_normal = opening/opening.norm(dim=-1, keepdim=True) # from the fixed jaw to the claw
    cube_extent = cube_half*(th.cos(tilt).abs() + th.sin(tilt).abs()) # half of its size across the jaws
    cube_pos = fixed_point + jaw_axis*depth.unsqueeze(-1) + jaw_normal*(tip_radius + cube_extent + PLACEMENT_GAP_M).unsqueeze(-1)
    cube_quat = quat_mul_xyzw(base_quat, axis_angle_quat_xyzw(th.tensor([1.0, 0.0, 0.0], device=device).expand(num_envs, 3), tilt))
    cube_state = th.zeros((num_envs, 1, 13), device=device)
    cube_state[:, 0, :3] = cube_pos
    cube_state[:, 0, 3:7] = cube_quat
    adapter.setLinksStateDirect(link_names=[CUBE_LINK], link_states_pose_vel=cube_state)

    log_pos = th.zeros((test_steps+1, num_envs, 3))   # cube position in the fixed jaw's frame
    log_quat = th.zeros((test_steps+1, num_envs, 4))  # cube orientation in the fixed jaw's frame
    log_touch = th.zeros((test_steps+1, num_envs, 2), dtype=th.bool)
    log_clamp = th.zeros((test_steps+1, num_envs, 3))
    grip_step = th.full((num_envs,), -1, device=device)
    hovering = th.ones((num_envs,), dtype=th.bool, device=device)
    t0 = time.monotonic()
    for step in range(test_steps+1):
        links = adapter.getLinksState([BASE_LINK, CUBE_LINK])
        base_quat_inv = th_quat_conj(links[:, 0, 3:7])
        touch = jaws_touching_cube()
        log_pos[step] = th_quat_rotate(links[:, 1, :3] - links[:, 0, :3], base_quat_inv).cpu()
        log_quat[step] = quat_mul_xyzw(base_quat_inv, links[:, 1, 3:7]).cpu()
        log_touch[step] = touch.cpu()
        log_clamp[step] = clamp_state().cpu()
        if step == test_steps:
            break
        if step < CLOSE_MAX_STEPS:
            grip_step = th.where((grip_step < 0) & touch.all(dim=1), step, grip_step)
        gripped_for = th.where(grip_step >= 0, step - grip_step, -1)
        closing = th.where(grip_step >= 0, sustained | (gripped_for < squeeze), step < CLOSE_MAX_STEPS)
        hovering = hovering & th.where(grip_step >= 0, gripped_for < hover_steps, step < CLOSE_MAX_STEPS)
        actions[:] = 0
        actions[:, clamp_act] = -closing.to(actions.dtype)
        if step >= shake_start:
            actions[:, shake_act] = SHAKE_ACTION*math.sin(2*math.pi*(step - shake_start)/shake_period_steps)
        if hovering.any():
            # Still at the start of each step, and thrown up just enough to be back in place at its end
            cube_state = links[:, 1:2].clone()
            cube_state[:, 0, 7:] = 0
            cube_state[:, 0, 9] = gravity*(dt + sim_dt)/2
            adapter.setLinksStateDirect(link_names=[CUBE_LINK], link_states_pose_vel=cube_state, vec_mask=hovering)
        runner.step(actions)
    wall_duration = time.monotonic() - t0
    runner.close()

    grip_step = grip_step.cpu()
    gripped = grip_step >= 0
    envs = th.arange(num_envs)
    grip = th.where(gripped, grip_step, CLOSE_MAX_STEPS)
    slip = log_pos[shake_start] - log_pos[grip, envs] # since the gripper first held the cube: z is out along the jaw
    turn = quat_angle_xyzw(quat_mul_xyzw(th_quat_conj(log_quat[grip, envs]), log_quat[shake_start])).abs()
    turn = th.minimum(turn, 2*math.pi - turn)
    drift_window = round(DRIFT_WINDOW_SEC/dt)
    drift = (log_pos[shake_start] - log_pos[shake_start - drift_window]).norm(dim=-1)/(drift_window*dt)
    held_hold = gripped & log_touch[shake_start].all(dim=1)
    held_shake = held_hold & log_touch[test_steps].all(dim=1)
    rows = []
    for i, (d, t, s) in enumerate(conditions):
        rows.append({"depth_m" : d, "tilt_deg" : t, "squeeze_steps" : s,
                     "jaw_gap_mm" : round(jaw_gap[i].item()*1000, 1),
                     "gripped" : int(gripped[i]), "grip_step" : int(grip_step[i]),
                     "held_after_hold" : int(held_hold[i]), "held_after_shake" : int(held_shake[i]),
                     "slip_out_mm" : round(slip[i, 2].item()*1000, 2), "slip_mm" : round(slip[i].norm().item()*1000, 2),
                     "turn_deg" : round(math.degrees(turn[i].item()), 1),
                     "drift_mm_s" : round(drift[i].item()*1000, 3),
                     "clamp_pos" : round(log_clamp[shake_start, i, 0].item(), 3),
                     "clamp_torque" : round(log_clamp[shake_start, i, 2].item(), 1)})
    with open(os.path.join(run_folder, "results.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(os.path.join(run_folder, "timeseries.npz"),
                        cube_pos_in_jaw=log_pos.numpy(), cube_quat_xyzw_in_jaw=log_quat.numpy(),
                        jaws_touching=log_touch.numpy(), clamp_pve=log_clamp.numpy(),
                        grip_step=grip_step.numpy(), shake_start=shake_start, step_length_sec=dt,
                        conditions=np.array(conditions))
    def held_stat(values : th.Tensor, stat) -> float:
        return round(stat(values[held_hold]).item(), 3) if held_hold.any() else float("nan")
    summary = {"mode" : mode, "variant" : variant, "gripper" : gripper, "envs" : num_envs,
               "gripped" : int(gripped.sum()), "held_after_hold" : int(held_hold.sum()), "held_after_shake" : int(held_shake.sum()),
               # Over the envs that still hold the cube at the end of the hold
               "median_slip_out_mm" : held_stat(slip[:, 2]*1000, th.median), "max_slip_out_mm" : held_stat(slip[:, 2]*1000, th.max),
               "median_turn_deg" : held_stat(th.rad2deg(turn), th.median),
               "median_drift_mm_s" : held_stat(drift*1000, th.median),
               "rt_factor" : round(num_envs*test_steps*dt/wall_duration, 1)}
    summary_path = os.path.join(out_folder, "summary.csv")
    new_summary = not os.path.exists(summary_path)
    with open(summary_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary.keys()))
        if new_summary:
            writer.writeheader()
        writer.writerow(summary)
    ggLog.info("\n" + "\n".join(", ".join(f"{k}={v}" for k, v in row.items()) for row in rows))
    ggLog.info("\n" + "\n".join(f"{k:>20} : {v}" for k, v in summary.items()))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="mjx", type=str, help="Adapter to use ('mjx'/'mujoco')")
    ap.add_argument("--variant", default="baseline", type=str, choices=list(VARIANTS.keys()), help="Contact settings to test")
    ap.add_argument("--gripper", default="revolute", type=str, choices=list(GRIPPERS), help="Gripper to test")
    ap.add_argument("--out-folder", default="grasp_friction_test", type=str, help="Where the results are written")
    args = vars(ap.parse_args())
    run_test(mode=args["mode"].lower(), variant=args["variant"], gripper=args["gripper"], out_folder=os.path.abspath(args["out_folder"]))
