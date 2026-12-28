#!/usr/bin/env python3  
from __future__ import annotations
from adarl.envs.vec.Runner2VecGymWrapper import Runner2VecGymWrapper
import adarl.utils.dbg.ggLog as ggLog
import torch as th
import threading, os
import time
from adarl.adapters.BaseSimulationAdapter import BaseSimulationAdapter
from pathlib import Path
import adarl.utils.utils
from adarl_envs.env.grasp.GraspVecEnv import GraspVecEnv, GrapVecEnvInitArgs, RobotVecEnvInitArgs
from adarl_envs.env.RobotVecEnv import JOINT_FILTERS, LINK_FILTERS
from adarl.envs.vec.EnvRunner import EnvRunner
from adarl.envs.vec.Runner2GymWrapper import Runner2GymWrapper
from adarl.envs.vec.EnvRunnerRecorderWrapper import EnvRunnerRecorderWrapper
import gymnasium as gym
import copy
from rreal.algorithms.sac_helpers import build_vec_env, VecEnvRunnerBuilderProtocol
from math import pi
from rreal.algorithms.sac_helpers import VecEnvBuilderProtocol, EnvBuilderProtocol
from adarl_envs.experiments.loco_builder import get_robot_string_and_format, set_asset_texture_paths, kyon_revolute_dof_overrides
import pydescriptions
from adarl_envs.paths import descriptions_dir

def format_tensor(t, float_precision):
    t = t.squeeze().cpu().tolist()
    if not isinstance(t,list):
        t = [t]
    t = [f"{e: .{float_precision}f}" if isinstance(e,float) else str(e) for e in t]
    return f"[{', '.join(t)}]"

def overlay_text_func(vo, a, r, te, tr, info, extra_info):
    return  (   f"\n"
                f"Step                   {format_tensor(info.get('ep_step_count', -1), 0)}\n"+
                f"obj2hand_dist          {format_tensor(info.get('obj2hand_dist',None), 3)}\n"
                f"obj2goal_dist          {format_tensor(info.get('obj2goal_dist',None), 3)}\n"+
                (f"drop                   {format_tensor(info['drop'], 0)}\n" if 'drop' in info else ""))

def runner_builder(seed,
                        run_folder,
                        num_envs : int,
                        env_builder_args : dict,
                        env_name : str = "",
                        autoreset : bool = True,
                        quiet : bool = False):
    ggLog.info(f"Building env: thread={threading.current_thread()}, pid={os.getpid()}")
    ggLog.info(f"env_builder_args = {env_builder_args}")
    env_builder_args = copy.deepcopy(env_builder_args)
    stepLength_sec = env_builder_args.pop("stepLength_sec")
    th_device = env_builder_args["th_device"]
    show_gui = env_builder_args.pop("show_gui",False)
    robot_args = robot_args_registry[env_builder_args["robot_model"].lower()](robot_options=env_builder_args.get("robot_options", {}))
    robot_args.update(env_builder_args)
    env_builder_args = robot_args
    robot_name = env_builder_args["robot_name"]
    max_steps = env_builder_args.pop("max_steps_per_episode")

    s,f = get_robot_string_and_format(model_file_path = env_builder_args.get("model_file", None),
                                        robot_description_format = env_builder_args["robot_description_format"],
                                        robot_description_string = env_builder_args.get("robot_description_string", None),
                                        model_kwargs = env_builder_args.get("model_kwargs"),
                                        xacro_extra_pkg_paths = env_builder_args.get("xacro_extra_pkg_paths"))
    robot_description_string = s
    robot_description_format = f

    mode = env_builder_args["mode"]
    if mode == "gz":
        raise NotImplementedError()
    elif mode == "gazebo":
        raise NotImplementedError()
    elif mode == "mjx":
        from adarl.adapters.MjxJointImpedanceAdapter import MjxJointImpedanceAdapter
        import jax
        ground_link = ("ground","ground_link")
        sim_dt = 1/1024
        iterations_per_ep = int(max_steps*stepLength_sec/sim_dt)
        adapter = MjxJointImpedanceAdapter( vec_size=num_envs,
                                            enable_rendering=env_builder_args.pop("enable_rendering"),
                                            jax_device=jax.devices("gpu")[th_device.index] if th_device.type == "cuda" else jax.devices("cpu")[0],
                                            output_th_device = th_device,
                                            sim_step_dt=sim_dt,
                                            step_length_sec=stepLength_sec,
                                            realtime_factor=-1.0,
                                            gui_env_index=0,
                                            default_max_joint_impedance_ctrl_torque=env_builder_args.pop("default_max_joint_impedance_ctrl_torque", 100.0),
                                            max_joint_impedance_ctrl_torques=env_builder_args.pop("max_joint_impedance_ctrl_torques", {}),
                                            show_gui=show_gui,
                                            log_freq=iterations_per_ep,
                                            record_whole_joint_trajectories = env_builder_args.get("record_whole_joint_trajectories", False),
                                            log_freq_joints_trajectories = iterations_per_ep,
                                            log_folder=run_folder,
                                            revolute_dof_frictionloss_override  = env_builder_args.get("revolute_dof_frictionloss_override", 1.0),
                                            revolute_dof_armature_override      = env_builder_args.get("revolute_dof_armature_override", 0.1),
                                            revolute_dof_damping_override       = env_builder_args.get("revolute_dof_damping_override", 1.0),
                                            safe_revolute_dof_armature          = env_builder_args.get("safe_revolute_dof_armature", 0.1),
                                            opt_preset=env_builder_args.pop("mjx_opt_preset"),
                                            opt_override=env_builder_args.pop("mjx_opt_override", {}),
                                            geom_overrides=env_builder_args.get("mjx_geom_overrides", None),
                                            reference_filter_cutoff_frequency=20.0,
                                            reference_filter_mode="second_order" if env_builder_args["enable_reference_filter"] else "none",
                                            mjx_impl="warp",
                                            render_backend="warp",
                                            render_shadows=env_builder_args.pop("render_shadows", False),
                                            ground_rgba=env_builder_args.pop("ground_rgba", (0.5,0.5,0.5,1.0)), # flat gray, no checker
                                            render_znear=0.1,
                                            warp_nccdmax=env_builder_args.pop("mjx_warp_nccdmax", 10),
                                            warp_nconmax=env_builder_args.pop("mjx_warp_nconmax", 20),
                                            warp_njmax=env_builder_args.pop("mjx_warp_njmax", 150),
                                            warp_graph_mode=env_builder_args.pop("mjx_warp_graph_mode", "WARP"),
                                            warp_disabled_overflow_warnings=env_builder_args.pop("mjx_warp_disabled_overflow_warnings", 0))
    elif mode == "xbot-zmq":
        from adarl.adapters.VecZmqXbotAdapter import VecZmqXbotAdapter
        from adarl.adapters.ZmqXbotAdapter import ZmqXbotAdapter
        from adarl.adapters.ZmqXbotMujocoAdapter import ZmqXbotMujocoAdapter
        if num_envs != 1:
            raise RuntimeError(f"The 'xbot-zmq' adapter talks to one real robot, but got num_envs={num_envs}")
        ground_link = ("ground_plane","ground_link") # Should not be used
        env_builder_args.pop("enable_rendering", None) # there is nothing to render on the real robot
        # With mjctl_url the robot is simulated by xbot2_mujoco, whose remote control places the robot's base and
        # the object at the start of each episode
        mjctl_url = env_builder_args.get("mjctl_url")
        sim_scene_args = {} if mjctl_url is None else {
            "mjctl_url" : mjctl_url,
            "mjctl_body_names" : env_builder_args.get("mjctl_body_names"),
            "sim_world_origin_xyz" : env_builder_args.get("xbot_sim_world_origin_xyz", (0.0, 0.0, 0.0))}
        XbotAdapterCls = ZmqXbotAdapter if mjctl_url is None else ZmqXbotMujocoAdapter
        adapter = VecZmqXbotAdapter(adapter = XbotAdapterCls(model_name = env_builder_args["robot_name"],
                                                             stepLength_sec = stepLength_sec,
                                                             is_floating_base = env_builder_args.get("xbotzmq_is_floating_base", True),
                                                             reference_frame = "world",
                                                             torch_device = th.device("cpu"),
                                                             allow_fallback = False,
                                                             jpos_cmd_max_vel = {},
                                                             jpos_cmd_max_vel_default = 5.0,
                                                             jpos_cmd_max_acc = {},
                                                             jpos_cmd_max_acc_default = 5.0,
                                                             enable_filters = True,
                                                             position_commands_stiffness = 400.0,
                                                             position_commands_damping = 10.0,
                                                             is_simulated = mjctl_url is not None,
                                                             walltime_factor = 1.0,
                                                             remote_ip = env_builder_args.get("xbotzmq_remote_ip", "127.0.0.1"),
                                                             comm_protocol = env_builder_args.get("zmq_protocol", "tcp"),
                                                             ipc_pub_path = "/tmp/xbot2_zmq_pub.ipc",
                                                             ipc_cmd_path = "/tmp/xbot2_zmq_cmd.ipc",
                                                             ipc_service_path = "/tmp/xbot2_zmq_rep.ipc",
                                                             robot_urdf = robot_description_string,
                                                             tcp_service_port = env_builder_args.get("xbotzmq_tcp_service_port", 5557),
                                                             tcp_cmd_port = env_builder_args.get("xbotzmq_tcp_cmd_port", 5558),
                                                             tcp_state_port = env_builder_args.get("xbotzmq_tcp_state_port", 5559),
                                                             # Camera images come from a camzmq publisher (the ZED
                                                             # or a ROS 2 bridge), which must publish at the env's
                                                             # render resolution or a larger one with its aspect
                                                             # ratio: the env downscales, crops and resizes.
                                                             camzmq_url = env_builder_args.get("camzmq_url"),
                                                             camzmq_camera_names = env_builder_args.get("camzmq_camera_names"),
                                                             max_frame_age_sec = env_builder_args.get("camzmq_max_frame_age_sec", 0.25),
                                                             # The object pose comes from a simpleposes publisher (e.g.
                                                             # xbot2_mujoco's --pose-link), relative to the main body.
                                                             simpleposes_url = env_builder_args.get("simpleposes_url"),
                                                             simpleposes_link_names = env_builder_args.get("simpleposes_link_names"),
                                                             max_pose_age_sec = env_builder_args.get("simpleposes_max_pose_age_sec", 0.25),
                                                             max_state_age_sec = env_builder_args.get("xbotzmq_max_state_age_sec", 0.25),
                                                             send_commands = env_builder_args.get("xbotzmq_send_commands", True),
                                                             **sim_scene_args),
                                    vec_size = 1,
                                    th_device = th_device)
    elif mode == "xbot-mujoco":
        from adarl.adapters.XbotMujocoAdapter import XbotMujocoAdapter
        # xbot2_mujoco's simulation and actuators, run in this process, of the scene built from the xbot_mujoco_*
        # sources. The env treats it as the real robot for what it does not simulate (see is_full_simulation).
        ground_link = ("ground_plane","ground_link") # Should not be used
        env_builder_args.pop("enable_rendering", None) # the cameras are rendered as xbot2_mujoco renders them
        adapter = XbotMujocoAdapter(urdf_cmd = env_builder_args["xbot_mujoco_urdf_cmd"],
                                    xml_merges = env_builder_args["xbot_mujoco_xml_merges"],
                                    robot_name = robot_name,
                                    vec_size = num_envs,
                                    step_length_sec = stepLength_sec,
                                    output_th_device = th_device,
                                    log_folder = run_folder,
                                    sim_world_origin_xyz = env_builder_args.get("xbot_sim_world_origin_xyz", (0.0, 0.0, 0.0)),
                                    camera_names = env_builder_args.get("xbot_mujoco_camera_names"),
                                    timestep = env_builder_args.get("xbot_mujoco_timestep"),
                                    reference_filter_cutoff_frequency = 20.0 if env_builder_args.get("enable_reference_filter", True) else 0.0,
                                    # with show_gui, environment 0's viewer, of the kind xbot_mujoco_viewer says
                                    viewer = env_builder_args.get("xbot_mujoco_viewer", "native") if show_gui else "none",
                                    web_port = env_builder_args.get("xbot_mujoco_web_port", 8080))
    elif mode == "mujoco":
        from adarl.adapters.MujocoJointImpedanceAdapter import MujocoJointImpedanceAdapter
        # num_envs environments, simulated on up to one CPU thread each (mujoco.batch)
        ground_link = ("ground","ground_link")
        # MujocoJointImpedanceAdapter always renders and runs on cpu; it does not take enable_rendering/show_gui.
        env_builder_args.pop("enable_rendering", None)
        adapter = MujocoJointImpedanceAdapter(  vec_size=num_envs,
                                                sim_step_dt=1/2048,
                                                step_length_sec=stepLength_sec,
                                                output_th_device=th_device,
                                                log_folder=run_folder,
                                                show_gui=show_gui,
                                                default_max_joint_impedance_ctrl_torque=env_builder_args.get("default_max_joint_impedance_ctrl_torque", 100.0),
                                                max_joint_impedance_ctrl_torques=env_builder_args.get("max_joint_impedance_ctrl_torques", {}),
                                                reference_filter_cutoff_frequency=20.0,
                                                reference_filter_mode="second_order" if env_builder_args.get("enable_reference_filter", True) else "none",
                                                # the same joint dynamics as mjx's
                                                revolute_dof_frictionloss_override  = env_builder_args.get("revolute_dof_frictionloss_override", 1.0),
                                                revolute_dof_armature_override      = env_builder_args.get("revolute_dof_armature_override", 0.1),
                                                revolute_dof_damping_override       = env_builder_args.get("revolute_dof_damping_override", 1.0),
                                                safe_revolute_dof_armature          = env_builder_args.get("safe_revolute_dof_armature", 0.1),
                                                geom_overrides=env_builder_args.get("mjx_geom_overrides", None),
                                                opt_override=env_builder_args.pop("mjx_opt_override", {}),
                                                opt_preset=env_builder_args.pop("mjx_opt_preset", "default"),
                                                # the same scene as mjx's
                                                render_shadows=env_builder_args.pop("render_shadows", False),
                                                ground_rgba=env_builder_args.pop("ground_rgba", (0.5,0.5,0.5,1.0)), # flat gray, no checker
                                                render_znear=0.1
                                                )
    elif mode == "genesis":
        from adarl.adapters.GenesisJointImpedanceAdapter import GenesisJointImpedanceAdapter
        ground_link = ("ground","ground_link")
        sim_dt = 1/1024
        # collision-pair filtering (set_body_collisions) is not implemented in GenesisAdapter
        env_builder_args["enable_link_collisions"] = None
        # the ui camera ("simple_camera") is parsed automatically from the camera model spawned by the env
        adapter = GenesisJointImpedanceAdapter( vec_size=num_envs,
                                                output_th_device=th_device,
                                                sim_step_dt=sim_dt,
                                                step_length_sec=stepLength_sec,
                                                enable_rendering=env_builder_args.pop("enable_rendering", False),
                                                show_gui=show_gui,
                                                log_folder=run_folder,
                                                default_max_joint_impedance_ctrl_torque=env_builder_args.pop("default_max_joint_impedance_ctrl_torque", 100.0),
                                                max_joint_impedance_ctrl_torques=env_builder_args.pop("max_joint_impedance_ctrl_torques", {}),
                                                reference_filter_cutoff_frequency=20.0,
                                                reference_filter_mode="second_order" if env_builder_args["enable_reference_filter"] else "none")
    else:
        print(f"Requested unknown adapter '{mode}'")
        exit(0)

    time.sleep(1)

    homing_body_pose_xyz_xyzw = env_builder_args.pop("homing_body_pose_xyz_xyzw")
    # Runs saved before the spawn and goal areas were separate have a single object_area_minmax_xy, used for both
    object_area_minmax_xy = env_builder_args.pop("object_area_minmax_xy", ((0.45, -0.15), (0.65, 0.15)))

    lrenv = GraspVecEnv(grasp_init_args = GrapVecEnvInitArgs(
                                                robot_init_args = RobotVecEnvInitArgs(
                                                    noise_action_delay_mustd_std = env_builder_args.pop("noise_action_delay_mustd_std"),
                                                    noise_action_mustd = env_builder_args.pop("noise_action_mustd"), 
                                                    action_smoothing_halflife_sec=env_builder_args.pop("action_smoothing_halflife_sec"),
                                                    adapter=adapter,
                                                    control_mode = env_builder_args.pop("control_mode"),
                                                    control_mode_position_delta_max = env_builder_args.pop("control_mode_position_delta_max"),
                                                    controlled_joints=env_builder_args.pop("controlled_joints"),
                                                    enable_dbg_checks=True,
                                                    enable_limits_safety = env_builder_args.pop("enable_limits_safety"),
                                                    enable_link_collisions=env_builder_args.pop("enable_link_collisions"),
                                                    enable_posref_safety = env_builder_args.pop("enable_posref_safety"),
                                                    fail_on_safety=env_builder_args.pop("fail_on_safety"),
                                                    frame_stack_length=env_builder_args.pop("frame_stack_length"),
                                                    free_joints=[],
                                                    goal_err_smoothing_halflife_sec = env_builder_args.pop("goal_err_smoothing_halflife_sec"),
                                                    ground_link=ground_link,
                                                    held_joints_damping=env_builder_args.pop("held_joints_damping"),
                                                    held_joints_stiffness=env_builder_args.pop("held_joints_stiffness"),
                                                    homing_body_pose_xyz_xyzw=homing_body_pose_xyz_xyzw,
                                                    # grasping keeps the base at its homing spot (GraspVecEnv forces this too)
                                                    randomized_homing_body_position_minmax_xyz=(tuple(homing_body_pose_xyz_xyzw[:3]), tuple(homing_body_pose_xyz_xyzw[:3])),
                                                    homing_joint_position=env_builder_args.pop("homing_joint_position"),
                                                    homing_joint_position_references=env_builder_args.pop("homing_joint_position_references"),
                                                    impulse_duration_minmax=env_builder_args.pop("impulse_duration_minmax"),
                                                    impulse_mean_std=env_builder_args.pop("impulse_mean_std"),
                                                    impulse_probability_per_sec=env_builder_args.pop("impulse_probability_per_sec"),
                                                    init_on_reset_ratio = env_builder_args.pop("init_on_reset_ratio"),
                                                    randomized_initial_joint_pose_range = env_builder_args.pop("randomized_initial_joint_pose_range"),
                                                    just_health_reward = env_builder_args.pop("just_health_reward"),
                                                    longterm_states_decimation_time = env_builder_args.pop("longterm_states_decimation_time"),
                                                    maxStepsPerEpisode=max_steps,
                                                    merge_privileged = env_builder_args.pop("merge_privileged"),
                                                    minmax_damping=(0.0,30.0),
                                                    minmax_stiffness=(0.0,1000.0),
                                                    noise_abs_obs_angvel_ep_mustd_step_std = env_builder_args.pop("noise_abs_obs_angvel_ep_mustd_step_std"),
                                                    noise_abs_obs_gravity_ep_mustd_step_std = env_builder_args.pop("noise_abs_obs_gravity_ep_mustd_step_std"),
                                                    noise_abs_obs_joints_pve_ep_mustd_step_std = env_builder_args.pop("noise_abs_obs_joints_pve_ep_mustd_step_std"),
                                                    noise_abs_obs_linacc_ep_mustd_step_std = env_builder_args.pop("noise_abs_obs_linacc_ep_mustd_step_std"),
                                                    noise_abs_obs_linvel_ep_mustd_step_std = env_builder_args.pop("noise_abs_obs_linvel_ep_mustd_step_std"),
                                                    noise_abs_obs_posz_ep_mustd_step_std = env_builder_args.pop("noise_abs_obs_posz_ep_mustd_step_std"),
                                                    observe_full_robot_state = env_builder_args.pop("observe_full_robot_state"),
                                                    offset_envs_ep_starts = env_builder_args.pop("offset_envs_ep_starts"),
                                                    posref_safety_delta_check_dt = env_builder_args.pop("posref_safety_delta_check_dt", None),
                                                    posref_safety_vel_tolerance = env_builder_args.pop("posref_safety_vel_tolerance", 0.1),
                                                    quiet=quiet,
                                                    randomized_dof_armature_joints=env_builder_args.pop("randomized_dof_armature_joints"),
                                                    randomized_dof_armature_ratios= env_builder_args.pop("randomized_dof_armature_ratios"),
                                                    randomized_dof_damping_joints=env_builder_args.pop("randomized_dof_damping_joints"),
                                                    randomized_dof_damping_ratios=env_builder_args.pop("randomized_dof_damping_ratios"),
                                                    randomized_dof_frictionloss_joints=env_builder_args.pop("randomized_dof_frictionloss_joints"),
                                                    randomized_dof_frictionloss_ratios=env_builder_args.pop("randomized_dof_frictionloss_ratios"),
                                                    randomized_com_links=env_builder_args.pop("randomized_com_links"),
                                                    randomized_com_xyz_diff_distribution=env_builder_args.pop("randomized_com_xyz_diff_distribution"),
                                                    randomized_friction_links=env_builder_args.pop("randomized_friction_links"),
                                                    randomized_friction_slide_spin_roll_ratios=env_builder_args.pop("randomized_friction_slide_spin_roll_ratios"),
                                                    randomized_gains_damping_ratio_epstd=env_builder_args.pop("randomized_gains_damping_ratio_epstd"),
                                                    randomized_gains_stiffness_ratio_epstd=env_builder_args.pop("randomized_gains_stiffness_ratio_epstd"),
                                                    randomized_mass_links=env_builder_args.pop("randomized_mass_links"),
                                                    randomized_mass_ratios_distr=env_builder_args.pop("randomized_mass_ratios"),
                                                    randomized_reference_filter_distribution=env_builder_args.pop("randomized_reference_filter_distribution"),
                                                    randomization_recycle_init_pose=env_builder_args.pop("randomization_recycle_init_pose"),
                                                    robot_main_body_link=env_builder_args.pop("robot_main_body_link"),
                                                    robot_name=robot_name,
                                                    robot_root_link=env_builder_args.pop("robot_root_link"),
                                                    robot_description_string=robot_description_string,
                                                    robot_description_format=robot_description_format,
                                                    ctrl_joints_damping=env_builder_args.pop("ctrl_joints_damping"),
                                                    control_limits_center=env_builder_args.pop("control_limits_center"),
                                                    ctrl_joints_stiffness=env_builder_args.pop("ctrl_joints_stiffness"),
                                                    safety_limits_ratios_minmax_pve=env_builder_args.pop("safety_limits_ratios_minmax_pve"),
                                                    control_limits_ratios_minmax_pve=env_builder_args.pop("control_limits_ratios_minmax_pve"),
                                                    control_limits_minmax_pve=env_builder_args.pop("control_limits_minmax_pve"),
                                                    safety_cooldown_halflife_sec=env_builder_args.pop("safety_cooldown_halflife_sec"),
                                                    saturate_jimp_posref_limits = env_builder_args.pop("saturate_jimp_posref_limits"),
                                                    seed=seed,
                                                    stepLength_sec=stepLength_sec,
                                                    step_precision_tolerance=0 if isinstance(adapter, BaseSimulationAdapter) else 0.001,
                                                    terminate_on_safety=env_builder_args.pop("terminate_on_safety"),
                                                    th_device=th_device,
                                                    ui_camera_resolution_hw=env_builder_args.pop("ui_camera_resolution_hw"),
                                                    verbose_infos=env_builder_args.pop("verbose_infos"),
                                                    minimal_infos=env_builder_args.pop("minimal_infos"),
                                                    history_length_action_raw=env_builder_args.pop("history_length_action_raw"),
                                                    history_length_action_smoothed=env_builder_args.pop("history_length_action_smoothed"),
                                                    extrinsics_only_privileged=env_builder_args.pop("extrinsics_only_privileged"),
                                                    posref_err_history_length=env_builder_args.pop("posref_err_history_length"),
                                                    observe_actor_safety_state=env_builder_args.pop("observe_actor_safety_state"),
                                                    observe_linvel_nonprivileged=env_builder_args.pop("observe_linvel_nonprivileged",False),
                                                    observe_impulses=env_builder_args.pop("observe_impulses"),
                                                    observe_randomizations=env_builder_args.pop("observe_randomizations"),
                                                    world_description_format="predefined",
                                                    world_description_string="flat_ground"),
                                                reward_gripper_pose_weight = env_builder_args.pop("reward_gripper_pose_weight"),
                                                reward_gripper_close_weight = env_builder_args.pop("reward_gripper_close_weight", 0.0),
                                                reward_joint_stand_position_weight = env_builder_args.pop("reward_joint_stand_position_weight", 0.0),
                                                reward_joint_stand_velocity_weight = env_builder_args.pop("reward_joint_stand_velocity_weight", 0.0),
                                                reward_gripper_grasp_weight = env_builder_args.pop("reward_gripper_grasp_weight", 0.0),
                                                reward_manipulator_ground_contact_weight = env_builder_args.pop("reward_manipulator_ground_contact_weight", 0.0),
                                                reward_feet_ground_contact_weight = env_builder_args.pop("reward_feet_ground_contact_weight", 0.0),
                                                knee_contact_links = env_builder_args.pop("knee_contact_links", []),
                                                reward_knee_ground_contact_weight = env_builder_args.pop("reward_knee_ground_contact_weight", 0.0),
                                                self_collision = env_builder_args.pop("self_collision", False),
                                                self_collision_excluded_pairs = env_builder_args.pop("self_collision_excluded_pairs", []),
                                                reward_self_collision_weight = env_builder_args.pop("reward_self_collision_weight", 0.0),
                                                reward_object_lift_weight = env_builder_args.pop("reward_object_lift_weight", 0.0),
                                                reward_object_lift_height = env_builder_args.pop("reward_object_lift_height", 0.02),
                                                reward_object_pose_gate = env_builder_args.pop("reward_object_pose_gate", "hand"),
                                                reward_object_pose_gate_distance = env_builder_args.pop("reward_object_pose_gate_distance", 0.05),
                                                drop_command = env_builder_args.pop("drop_command", False),
                                                drop_gates_rewards = env_builder_args.pop("drop_gates_rewards", True),
                                                split_rewards = env_builder_args.pop("split_rewards", False),
                                                drop_start_probability = env_builder_args.pop("drop_start_probability", 0.0),
                                                drop_rate_per_sec = env_builder_args.pop("drop_rate_per_sec", 0.0),
                                                drop_rate_at_goal_per_sec = env_builder_args.pop("drop_rate_at_goal_per_sec", 0.0),
                                                drop_goal_distance = env_builder_args.pop("drop_goal_distance", 0.05),
                                                reward_drop_contact_weight = env_builder_args.pop("reward_drop_contact_weight", 0.0),
                                                reward_drop_release_weight = env_builder_args.pop("reward_drop_release_weight", 0.0),
                                                drop_release_distance = env_builder_args.pop("drop_release_distance", 0.05),
                                                reward_drop_object_xyvel_weight = env_builder_args.pop("reward_drop_object_xyvel_weight", 0.0),
                                                drop_object_speed_scale = env_builder_args.pop("drop_object_speed_scale", 0.1),
                                                camera_hide_robot = env_builder_args.pop("camera_hide_robot", False),
                                                obs_camera_model = env_builder_args.pop("obs_camera_model", None),
                                                obs_camera_crop = env_builder_args.pop("obs_camera_crop", None),
                                                obs_camera_fps = env_builder_args.pop("obs_camera_fps", None),
                                                obs_camera_latency_mean_sec = env_builder_args.pop("obs_camera_latency_mean_sec", 0.0),
                                                obs_camera_latency_std_sec = env_builder_args.pop("obs_camera_latency_std_sec", 0.0),
                                                stereo_degradation_ratio =env_builder_args.pop("stereo_degradation_ratio", 0.0),
                                                depth_range_m = env_builder_args.pop("depth_range_m", (0.0, 1.0)),
                                                obs_depth_uint8 = env_builder_args.pop("obs_depth_uint8", False),
                                                privileged_unaltered_depth = env_builder_args.pop("privileged_unaltered_depth", False),
                                                privileged_unaltered_camera = env_builder_args.pop("privileged_unaltered_camera", False),
                                                ignore_camera_fov_mismatch = env_builder_args.pop("ignore_camera_fov_mismatch", False),
                                                randomized_object_mass_ratios = env_builder_args.pop("randomized_object_mass_ratios", None),
                                                randomized_object_scale_ratios = env_builder_args.pop("randomized_object_scale_ratios", None),
                                                randomized_object_scale_uniform = env_builder_args.pop("randomized_object_scale_uniform", True),
                                                randomized_object_face = env_builder_args.pop("randomized_object_face", False),
                                                blind_episodes_ratio = env_builder_args.pop("blind_episodes_ratio", 0.0),
                                                randomized_ground_tint = env_builder_args.pop("randomized_ground_tint", None),
                                                randomized_object_color = env_builder_args.pop("randomized_object_color", None),
                                                randomized_light_tilt_deg = env_builder_args.pop("randomized_light_tilt_deg", None),
                                                randomized_light_intensity = env_builder_args.pop("randomized_light_intensity", None),
                                                randomized_light_ambient = env_builder_args.pop("randomized_light_ambient", None),
                                                randomized_light_per_channel = env_builder_args.pop("randomized_light_per_channel", False),
                                                randomized_camera_pos_m = env_builder_args.pop("randomized_camera_pos_m", None),
                                                randomized_camera_rot_deg = env_builder_args.pop("randomized_camera_rot_deg", None),
                                                image_brightness = env_builder_args.pop("image_brightness", None),
                                                image_contrast = env_builder_args.pop("image_contrast", None),
                                                image_gamma = env_builder_args.pop("image_gamma", None),
                                                image_noise_std = env_builder_args.pop("image_noise_std", None),
                                                randomized_depth_scale = env_builder_args.pop("randomized_depth_scale", None),
                                                observe_visual_randomizations = env_builder_args.pop("observe_visual_randomizations", False),
                                                gripper_joints = tuple(env_builder_args.pop("gripper_joints", ())),
                                                gripper_close_distance = env_builder_args.pop("gripper_close_distance", 0.05),
                                                gripper_closes_at_lower_limit = env_builder_args.pop("gripper_closes_at_lower_limit", True),
                                                reward_health_weight = env_builder_args.pop("reward_health_weight"),
                                                reward_joint_actacc_weight = env_builder_args.pop("reward_joint_actacc_weight"),
                                                reward_joint_actdiff_weight = env_builder_args.pop("reward_joint_actdiff_weight"),
                                                reward_joint_position_weight = env_builder_args.pop("reward_joint_position_weight"),
                                                reward_joint_position_limit_weight = env_builder_args.pop("reward_joint_position_limit_weight"),
                                                reward_joint_power_weight = env_builder_args.pop("reward_joint_power_weight"),
                                                reward_joint_torque_weight = env_builder_args.pop("reward_joint_torque_weight"),
                                                reward_joint_torque_joint_weights = env_builder_args.pop("reward_joint_torque_joint_weights", None),
                                                reward_object_pose_weight = env_builder_args.pop("reward_object_pose_weight"),
                                                reward_safety_weight = env_builder_args.pop("reward_safety_weight"),
                                                reward_height_position_weight = env_builder_args.pop("reward_height_position_weight"),
                                                reward_pitchnroll_weight = env_builder_args.pop("reward_pitchnroll_weight"),
                                                reward_velocity_tracking_weight = env_builder_args.pop("reward_velocity_tracking_weight"),
                                                reward_yaw_vel_track_weight = env_builder_args.pop("reward_yaw_vel_track_weight"),
                                                reward_feet_slip_weight = env_builder_args.pop("reward_feet_slip_weight"),
                                                reward_scale=1000/max_steps,
                                                neutral_body_height=env_builder_args.pop("neutral_body_height"),
                                                target_object_link=env_builder_args.pop("target_object_link"),
                                                manipulator_tip_links=env_builder_args.pop("gripper_links"),
                                                observe_camera=env_builder_args.pop("observe_camera"),
                                                observe_object_pose=env_builder_args.pop("observe_object_pose"),
                                                observe_object_position=env_builder_args.pop("observe_object_position", False),
                                                object_position_history_length=env_builder_args.pop("object_position_history_length", 1),
                                                privileged_object_pos_in_goal_frame=env_builder_args.pop("privileged_object_pos_in_goal_frame", False),
                                                privileged_feet_state=env_builder_args.pop("privileged_feet_state", False),
                                                noise_object_pos_ep_mustd_step_std=tuple(env_builder_args.pop("noise_object_pos_ep_mustd_step_std", (0.0, 0.0, 0.0))),
                                                object_position_needs_view=env_builder_args.pop("object_position_needs_view", False),
                                                object_view_min_pixels=env_builder_args.pop("object_view_min_pixels", 2),
                                                object_view_depth_tolerance_m=env_builder_args.pop("object_view_depth_tolerance_m", 0.01),
                                                object_position_from_red_cube=env_builder_args.pop("object_position_from_red_cube", False),
                                                observe_initial_object_pose=env_builder_args.pop("observe_initial_object_pose"),
                                                allow_object_pose_placeholder=env_builder_args.pop("allow_object_pose_placeholder", False),
                                                object_pose_from_adapter=env_builder_args.pop("object_pose_from_adapter", True),
                                                link_velocities_from_adapter=env_builder_args.pop("link_velocities_from_adapter", True),
                                                allow_link_velocity_placeholder=env_builder_args.pop("allow_link_velocity_placeholder", False),
                                                manipulator_all_links=env_builder_args.pop("manipulator_links"),
                                                gripper_link_transforms=env_builder_args.pop("gripper_link_transforms"),
                                                table_height=env_builder_args.pop("table_height"),
                                                spawn_table=env_builder_args.pop("spawn_table", True),
                                                object_spawn_area_minmax_xy=env_builder_args.pop("object_spawn_area_minmax_xy", object_area_minmax_xy),
                                                goal_area_minmax_xy=env_builder_args.pop("goal_area_minmax_xy", object_area_minmax_xy),
                                                feet_contact_links=env_builder_args.pop("feet_contact_links"),
                                                feet_bottom_links=env_builder_args.pop("feet_bottom_links"),
                                                max_reach_height=env_builder_args.pop("max_reach_height"),
                                                use_depth_cam=env_builder_args.pop("use_depth_cam"),
                                                use_gray_cam=env_builder_args.pop("use_gray_cam", False),
                                                gripper_ground_collision=env_builder_args.pop("gripper_ground_collision", True)))
    vrunner = EnvRunner(env=lrenv, verbose=True, quiet=False, episodeInfoLogFile=run_folder+"/vec_runner.log",
                        ui_render_envs=[0], autoreset=autoreset,
                        log_freq = max_steps)
    if env_builder_args.get("video_save_freq", 0) > 0:
        vrunner = EnvRunnerRecorderWrapper(vrunner,
                                        fps = 1/stepLength_sec,
                                        outFolder=run_folder+"/RunnerRecorder",
                                        env_index=0,
                                        saveFrequency_ep=env_builder_args.pop("video_save_freq"),
                                        publish=False,
                                        stream=True,
                                        vec_obs_keys=["base.vec","privileged.vec"],
                                        overlay_text_xy=(0.025,0.025),
                                        overlay_text_height=0.035,
                                        overlay_text_color_rgb=(255,150,0),
                                        overlay_text_func=overlay_text_func,
                                        record_video=env_builder_args.pop("record_video", True))
    return vrunner

from adarl_envs.experiments.loco_builder import union
import numpy as np

robot_args_registry = {}

def get_centauro_args(robot_options : dict = {}):
    # # Standard homing
    # hip_yaw =      0.75
    # hip_pitch =    1.25
    # knee_pitch =   1.55
    # ankle_pitch =  0.30
    # ankle_yaw =   -0.75
    # Straight ankle homing:
    hip_yaw =      0.75
    hip_pitch =    1.25
    knee_pitch =   1.25
    ankle_pitch =  0.0
    ankle_yaw =   -0.75
    fullhoming = {  
                ("centauro","hip_yaw_1") :      -hip_yaw,
                ("centauro","hip_pitch_1") :    -hip_pitch,
                ("centauro","knee_pitch_1") :   -knee_pitch,
                ("centauro","ankle_pitch_1") :  -ankle_pitch,
                ("centauro","ankle_yaw_1") :    -ankle_yaw,
                ("centauro","hip_yaw_2") :      hip_yaw,
                ("centauro","hip_pitch_2") :    hip_pitch,
                ("centauro","knee_pitch_2") :   knee_pitch,
                ("centauro","ankle_pitch_2") :  ankle_pitch,
                ("centauro","ankle_yaw_2") :    ankle_yaw,
                ("centauro","hip_yaw_3") :      hip_yaw,
                ("centauro","hip_pitch_3") :    hip_pitch,
                ("centauro","knee_pitch_3") :   knee_pitch,
                ("centauro","ankle_pitch_3") :  ankle_pitch,
                ("centauro","ankle_yaw_3") :    ankle_yaw,
                ("centauro","hip_yaw_4") :      -hip_yaw,
                ("centauro","hip_pitch_4") :    -hip_pitch,
                ("centauro","knee_pitch_4") :   -knee_pitch,
                ("centauro","ankle_pitch_4") :  -ankle_pitch,
                ("centauro","ankle_yaw_4") :    -ankle_yaw,
                ("centauro","torso_yaw") : 0.0,
                ("centauro","velodyne_joint") : 0,
                ("centauro","d435_head_joint") : -0.8,
                ("centauro","j_arm1_1") : 0.52,
                ("centauro","j_arm1_2") : 0.40,
                ("centauro","j_arm1_3") : 0.27,
                ("centauro","j_arm1_4") : -2.00,
                ("centauro","j_arm1_5") : 0.05,
                ("centauro","j_arm1_6") : -0.78,
                ("centauro","j_arm2_1") : 0.52,
                ("centauro","j_arm2_2") : -0.40,
                ("centauro","j_arm2_3") : -0.27,
                ("centauro","j_arm2_4") : -2.00,
                ("centauro","j_arm2_5") : -0.05,
                ("centauro","j_arm2_6") : -0.78,
                ("centauro","j_wheel_1") : 0.0,
                ("centauro","j_wheel_2") : 0.0,
                ("centauro","j_wheel_3") : 0.0,
                ("centauro","j_wheel_4") : 0.0,
                ("centauro","dagana_1_claw_joint") : 0.3,
                # ("centauro","dagana_2_claw_joint") : 0
                }
    arm1 = ["j_arm1_1",
            "j_arm1_2",
            "j_arm1_3",
            "j_arm1_4",
            "j_arm1_5",
            "j_arm1_6",
            "dagana_1_claw_joint"]
    arm2 = ["j_arm2_1",
            "j_arm2_2",
            "j_arm2_3",
            "j_arm2_4",
            "j_arm2_5",
            "j_arm2_6",
            "dagana_2_claw_joint"]
    legs = [
        "hip_yaw_1",
        "hip_pitch_1",
        "knee_pitch_1",
        "ankle_pitch_1",
        "ankle_yaw_1",
        "hip_yaw_2"
        "hip_pitch_2"
        "knee_pitch_2"
        "ankle_pitch_2"
        "ankle_yaw_2"
        "hip_yaw_3"
        "hip_pitch_3"
        "knee_pitch_3"
        "ankle_pitch_3"
        "ankle_yaw_3"
        "hip_yaw_4",
        "hip_pitch_4",
        "knee_pitch_4",
        "ankle_pitch_4",
        "ankle_yaw_4",
    ]
    torso = ["torso_yaw"]
    cams = ["velodyne_joint","d435_head_joint"]
    
    controlled_joints = arm1
    spawn_legs = False
    if spawn_legs:
        present_joints = arm1 + arm2 + legs + torso + cams
    else:
        present_joints = arm1 + torso + cams
    homing = {k:v for k,v in fullhoming.items() if k[1] in present_joints}
    homing_ref = homing.copy()
    j_vel_ctrl_lim = 7.0
    j_eff_ctrl_lim_leg_a = 200.0
    j_eff_ctrl_lim_leg_b = 100.0
    j_eff_ctrl_lim_leg_c = 35.0
    j_eff_ctrl_lim_arm_a = 140.0
    j_eff_ctrl_lim_arm_b = 55.0
    j_eff_ctrl_lim_dagana = 100.0
    j_eff_ctrl_lims =union([{   ("centauro",f"hip_yaw_{i}") :      j_eff_ctrl_lim_leg_a,
                                ("centauro",f"hip_pitch_{i}") :    j_eff_ctrl_lim_leg_a,
                                ("centauro",f"knee_pitch_{i}") :   j_eff_ctrl_lim_leg_a,
                                ("centauro",f"ankle_pitch_{i}") :  j_eff_ctrl_lim_leg_b,
                                ("centauro",f"ankle_yaw_{i}") :    j_eff_ctrl_lim_leg_c} for i in range(1,5)]+
                            [{  ("centauro",f"j_arm{i}_1") : j_eff_ctrl_lim_arm_a,
                                ("centauro",f"j_arm{i}_2") : j_eff_ctrl_lim_arm_a,
                                ("centauro",f"j_arm{i}_3") : j_eff_ctrl_lim_arm_a,
                                ("centauro",f"j_arm{i}_4") : j_eff_ctrl_lim_arm_a,
                                ("centauro",f"j_arm{i}_5") : j_eff_ctrl_lim_arm_b,
                                ("centauro",f"j_arm{i}_6") : j_eff_ctrl_lim_arm_b} for i in range(1,3)]+
                            [{  ("centauro",f"j_wheel_{i}") : j_eff_ctrl_lim_leg_c} for i in range(1,5)]+
                            [{  ("centauro","torso_yaw") : 140.0,
                                ("centauro","velodyne_joint") : 35.0,
                                ("centauro","d435_head_joint") : 35.0,
                                ("centauro","dagana_1_claw_joint") : j_eff_ctrl_lim_dagana,
                                }])        
    j_pos_range = 0.8
    j_pos_ctrl_lims = {k:np.array([1.0,1.0])*j_pos_range for k in fullhoming.keys()}
    
    return {"model_file" : adarl.utils.utils.pkgutil_get_path("pycentauro","iit-centauro-ros-pkg/centauro_urdf/urdf/centauro.urdf.xacro"),
            "model_kwargs" : {  "realsense":"false",
                                "velodyne" :"false",
                                "floating_joint":f"{spawn_legs}".lower(),
                                "sphere_or_ellipsoid_wheel_collision":"true",
                                "end_effector_left":"dagana",
                                "fixed_base_joint":"true",
                                "legs":f"{spawn_legs}".lower(),
                                "dagana_claws_type":"centauro_claws_boxycollision"
                                },
            "robot_description_format" : "xacro",
            "xacro_extra_pkg_paths" : {"centauro_urdf" : adarl.utils.utils.pkgutil_get_path("pycentauro","iit-centauro-ros-pkg/centauro_urdf"),
                                       "dagana_urdf" : adarl.utils.utils.pkgutil_get_path("pydagana","iit-dagana-ros-pkg/dagana_urdf")},
            "homing_joint_position" : homing,
            "homing_joint_position_references" : homing_ref,
            "robot_name" : "centauro",
            "robot_main_body_link" : "pelvis",
            "robot_root_link" : "pelvis",
            "homing_body_pose_xyz_xyzw" : (0.,0.,0.8,0.,0.,0.,1.),
            "default_max_joint_impedance_ctrl_torque" : 100.0,
            "max_joint_impedance_ctrl_torques" : j_eff_ctrl_lims,
            "disallowed_contact_links" : [ ],
            "terminating_contact_pairs" : [ ],
            "controlled_joints" : controlled_joints,
            "randomized_dof_armature_joints" : [JOINT_FILTERS.ALL_REVOLUTE],
            "randomized_mass_links" : [LINK_FILTERS.ALL_ROBOT],
            "randomized_friction_links" : [LINK_FILTERS.ALL],
            "randomized_com_links" : [("centauro","pelvis")],
            "randomized_dof_frictionloss_joints" : [JOINT_FILTERS.ALL_REVOLUTE],
            "randomized_dof_damping_joints" : [JOINT_FILTERS.ALL_REVOLUTE],
            "safety_limits_ratios_minmax_pve" : {k:[[ 0.9, 0.9, 0.9],
                                                    [ 0.9, 0.9, 0.9]] for k,v in fullhoming.items()},
            "control_limits_center" : fullhoming,
            "control_limits_ratios_minmax_pve" : {k:th.as_tensor(
                                                    [[ j_pos_ctrl_lims[k][0],  0.9,  0.9],
                                                    [  j_pos_ctrl_lims[k][1],  0.9,  0.9]]) for k in fullhoming.keys()},            
            "control_limits_minmax_pve" : None,
            "control_mode_position_delta_max" : {"default": 0.05},
            "enable_link_collisions" : [    
                                        # (('centauro', 'wheel_1'),[('ground','ground_link')]),
                                        # (('centauro', 'wheel_2'),[('ground','ground_link')]),
                                        # (('centauro', 'wheel_3'),[('ground','ground_link')]),
                                        # (('centauro', 'wheel_4'),[('ground','ground_link')])
                                        ],
            "manipulator_links" : [('centauro', 'dagana_1_top_link'),('centauro', 'dagana_1_bottom_link')],
            "gripper_links" : [("centauro","dagana_1_fixed_palm_center"), ("centauro","dagana_1_claw_palm_center")],
            "feet_links" : [('centauro', 'wheel_contact_1'),
                            ('centauro', 'wheel_contact_2'),
                            ('centauro', 'wheel_contact_3'),
                            ('centauro', 'wheel_contact_4')],
            "ctrl_joints_stiffness" :600.0,
            "ctrl_joints_damping" :20.0,
            "mjx_opt_preset" : "faster",
            "revolute_dof_frictionloss_override" : 4.68,
            "revolute_dof_damping_override" : 1.7,
            "revolute_dof_armature_override" : 0.234,
            "gripper_link_transforms" : [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
                                         (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0)],
        }

robot_args_registry["centauro"] = get_centauro_args


def get_franka_args(robot_options : dict = {}):
    """Franka Emika Panda (7-dof arm + parallel gripper), loaded from mujoco_menagerie
    (downloaded by mujoco_playground), the same way the spot configuration is done in loco_builder."""
    rname = "franka"
    arm_joints = [f"joint{i}" for i in range(1, 8)]
    finger_joints = ["finger_joint1", "finger_joint2"]
    present_joints = arm_joints + finger_joints
    # The two fingers are coupled by an equality constraint in the model; we only command one
    controlled_joints = arm_joints + [finger_joints[0]]

    home_vals = {   "joint1":  0.0,
                    "joint2":  0.0,
                    "joint3":  0.0,
                    "joint4": -1.57079,
                    "joint5":  0.0,
                    "joint6":  1.57079,
                    "joint7": -0.7853,
                    "finger_joint1": 0.02,
                    "finger_joint2": 0.02}
    pos_lims = {    "joint1": (-2.8973,  2.8973),
                    "joint2": (-1.7628,  1.7628),
                    "joint3": (-2.8973,  2.8973),
                    "joint4": (-3.0718, -0.0698),
                    "joint5": (-2.8973,  2.8973),
                    "joint6": (-0.0175,  3.7525),
                    "joint7": (-2.8973,  2.8973),
                    "finger_joint1": (0.0, 0.05),
                    "finger_joint2": (0.0, 0.05)}
    eff_lims = {    "joint1": 87.0, "joint2": 87.0, "joint3": 87.0, "joint4": 87.0,
                    "joint5": 87.0, "joint6": 87.0, "joint7": 87.0,
                    "finger_joint1": 100.0, "finger_joint2": 100.0}
    vel_lim = 2.5

    homing = {(rname, j): home_vals[j] for j in present_joints}

    # Load the Panda MJCF from mujoco_menagerie (same approach as get_spot_args in loco_builder).
    os.environ["MUJOCO_GL"] = "egl"  # must be set before importing mujoco
    from mujoco_playground._src.mjx_env import ensure_menagerie_exists
    ensure_menagerie_exists()
    franka_dir = adarl.utils.utils.pkgutil_get_path("mujoco_playground",
                                                    "external_deps/mujoco_menagerie/franka_emika_panda")
    raw_model_string = Path(franka_dir, "mjx_panda.xml").read_text()
    assets_folder = str(Path(franka_dir, "assets"))
    franka_string = set_asset_texture_paths(raw_model_string, assets_folder, assets_folder)
    # The Panda's base (link0) is welded to the world at the origin, and homing_body_pose only
    # repositions floating bases - so to mount the arm higher (to reach the table-height object) we
    # offset link0 directly in the model. Raise/lower base_height to move the whole arm.
    # The cube spawns on the table (table_height=0.8) at z~0.83 and x~0.5-0.6, so mounting the base
    # at table height puts the object comfortably inside the Panda's ~0.85m reach.
    base_height = 0.8
    franka_string = franka_string.replace('<body name="link0" childclass="panda">',
                                          f'<body name="link0" childclass="panda" pos="0 0 {base_height}">')

    return {"robot_description_string" : franka_string,
            "robot_description_format" : "mjcf",
            "model_kwargs" : {},
            "xacro_extra_pkg_paths" : {},
            "homing_joint_position" : homing,
            "homing_joint_position_references" : homing,
            "robot_name" : rname,
            "robot_main_body_link" : "link0",
            "robot_root_link" : "link0",
            "homing_body_pose_xyz_xyzw" : (0., 0., 0.0, 0., 0., 0., 1.),
            "default_max_joint_impedance_ctrl_torque" : 87.0,
            "max_joint_impedance_ctrl_torques" : {(rname, j): eff_lims[j] for j in present_joints},
            "disallowed_contact_links" : [ ],
            "terminating_contact_pairs" : [ ],
            "controlled_joints" : controlled_joints,
            "control_mode_position_delta_max" : {"default": 0.05, (rname, "finger_joint1"): 0.01},
            "randomized_dof_armature_joints" : [JOINT_FILTERS.ALL_REVOLUTE],
            "randomized_mass_links" : [LINK_FILTERS.ALL_ROBOT],
            "randomized_friction_links" : [LINK_FILTERS.ALL],
            "randomized_com_links" : [(rname, "link0")],
            "randomized_dof_frictionloss_joints" : [JOINT_FILTERS.ALL_REVOLUTE],
            "randomized_dof_damping_joints" : [JOINT_FILTERS.ALL_REVOLUTE],
            "safety_limits_ratios_minmax_pve" : {(rname, j): [[0.95, 0.95, 0.95],
                                                              [0.95, 0.95, 0.95]] for j in present_joints},
            "control_limits_center" : None,
            "control_limits_ratios_minmax_pve" : None,
            "control_limits_minmax_pve" : {(rname, j): th.as_tensor(
                                             [[ pos_lims[j][0], -vel_lim, -eff_lims[j]],
                                              [ pos_lims[j][1],  vel_lim,  eff_lims[j]]]) for j in present_joints},
            "enable_link_collisions" : [ ],
            "manipulator_links" : [(rname, "left_finger"), (rname, "right_finger")],
            "gripper_links" : [(rname, "left_finger"), (rname, "right_finger")],
            "feet_links" : [ ],
            "ctrl_joints_stiffness" :{"default":600.0, "finger_joint1": 10000.0},
            "ctrl_joints_damping" :{"default":20.0, "finger_joint1": 100.0},
            "mjx_opt_preset" : "faster",
            # Keep the menagerie model's tuned dof properties (None disables the override).
            "revolute_dof_frictionloss_override" : None,
            "revolute_dof_damping_override" : None,
            "revolute_dof_armature_override" : None,
            "gripper_link_transforms" : [(0.0, 0.0, 0.045, 0.0, 0.0, 0.0, 1.0),
                                         (0.0, 0.0, 0.045, 0.0, 0.0, 0.0, 1.0)],
            "held_joints_damping" :   {(rname,"finger_joint2"):0.0, "default": 500.0},
            "held_joints_stiffness" : {(rname,"finger_joint2"):0.0, "default": 500.0}
        }

robot_args_registry["franka"] = get_franka_args


def get_kyon_args(robot_options : dict = {}):
    """Kyon set up for grasping with a single arm (default arm 1).

    The legs are removed and the floating base disabled, so the pelvis becomes a fixed root
    placed at homing_body_pose_xyz_xyzw. Kyon's upper body always spawns both arms, so we control
    only the chosen arm (+ its dagana clamp) and hold the other arm rigidly at its homing pose.
    The reaching homing and base height likely need tuning so the gripper reaches the table object
    (the cube spawns on the table at table_height~0.8, x~0.5-0.6) - raise/lower homing_body_pose z
    to move the whole arm, same idea as the base offset in get_franka_args.

    spawn_zed_cameras adds the two head ZED X Minis. Without it only their mount links exist: the
    camera and optical frames (zed_front_{up,down}_{left,right}_camera_frame[_optical]) come from
    the zed_camera macro, which the xacro gates on these args. It also brings the housings' visual
    *and* collision geometry, which the macro gives no way to separate."""
    rname = "kyon"
    ctrl_arm = robot_options.get("ctrl_arm", "left")
    spawn_legs = robot_options.get("spawn_legs", True)
    ctrl_legs = robot_options.get("ctrl_legs", False)
    spawn_zed_cameras = robot_options.get("spawn_zed_cameras", False)
    # "revolute": the dagana's claw swings about the clamp joint, which is in radians.
    # "parallel": the claw slides towards the fixed jaw, the clamp joint is the gap between the jaws in meters.
    # "parallelogram": both fingers ride on parallelogram linkages, the clamp joint is the cranks' angle in
    # radians and every other gripper joint mimics it (needs a simulator that honours URDF mimic joints).
    gripper_type = robot_options.get("gripper_type", "revolute")
    if gripper_type not in ("revolute", "parallel", "parallelogram"):
        raise ValueError(f"Unknown gripper_type '{gripper_type}', expected 'revolute', 'parallel' or 'parallelogram'")
    parallel_gripper = gripper_type == "parallel"
    parallelogram_gripper = gripper_type == "parallelogram"
    # 500 is what the policies are trained with, but through xbot's explicit impedance loop it makes
    # the held arm chatter: xbot runs want something like the controlled arm's 20.
    spawn_legs = spawn_legs or ctrl_legs


    held_arm = "right" if ctrl_arm == "left" else "left"
    ctrl_arm_id = 1 if ctrl_arm == "left" else 2
    held_arm_id = 1 if held_arm == "left" else 2

    left_arm_homing =  [0.0, -0.5,  1.2,  0.5, 0.0]  # shoulder_yaw, shoulder_pitch, elbow_pitch, wrist_pitch, wrist_yaw
    right_arm_homing = [0.0, -1.2, -2.0, -1.0, 0.0]  # shoulder_yaw, shoulder_pitch, elbow_pitch, wrist_pitch, wrist_yaw

    generic_arm_joint_names = ["shoulder_yaw_", "shoulder_pitch_", "elbow_pitch_", "wrist_pitch_", "wrist_yaw_"]
    generic_leg_joint_names = ["hip_roll_", "hip_pitch_", "knee_pitch_"]

    ctrl_arm_joints   = [f"{jn}{ctrl_arm_id}" for jn in generic_arm_joint_names]
    ctrl_gripper_joint = f"dagana_{ctrl_arm_id}_clamp_joint"
    held_arm_joints = [f"{jn}{held_arm_id}" for jn in generic_arm_joint_names]
    held_gripper_joint = f"dagana_{held_arm_id}_clamp_joint"
    leg_joints = [f"{jn}{i}" for jn in generic_leg_joint_names for i in range(1,5)]
    arm_joints = ctrl_arm_joints + held_arm_joints
    gripper_joints = [ctrl_gripper_joint, held_gripper_joint]

    # We command only the chosen arm and its gripper; the other arm is held at its homing pose.
    present_joints    = ctrl_arm_joints + [ctrl_gripper_joint] + held_arm_joints + [held_gripper_joint]
    if spawn_legs:
        present_joints += leg_joints
    controlled_joints = ctrl_arm_joints + [ctrl_gripper_joint]
    if ctrl_legs:
        controlled_joints += leg_joints

    # A forward/down reaching pose for the controlled arm; the idle arm is tucked at zero.
    homingp = left_arm_homing if ctrl_arm == "left" else right_arm_homing  # shoulder_yaw, shoulder_pitch, elbow_pitch, wrist_pitch, wrist_yaw
    homingp_other_arm = right_arm_homing if ctrl_arm == "left" else left_arm_homing  # shoulder_yaw, shoulder_pitch, elbow_pitch, wrist_pitch, wrist_yaw
    homing = {(rname, j): v for j, v in zip(ctrl_arm_joints, homingp)}
    homing[(rname, ctrl_gripper_joint)] = {"revolute" : 0.3, "parallel" : 0.06, "parallelogram" : 0.49}[gripper_type]  # gripper open
    homing.update({(rname, j): v for j, v in zip(held_arm_joints, homingp_other_arm)})
    homing[(rname, held_gripper_joint)] = 0.01 if parallel_gripper else 0.1
    # The revolute clamp's impedance damping, in Nms/rad. Its torque is computed explicitly at each sim step, which is
    # stable while damping*sim_dt/inertia < 2: with the clamp's inertia (the motor's armature 0.00353 plus the claw's
    # 0.0012 kg*m^2) that is below ~9.6 at 1/1024s. 3 is about critical damping with stiffness 500.
    revolute_gripper_damping = 3.0
    # The prismatic clamp of the parallel gripper needs its own gains and dof properties, in N/m,
    # Ns/m, kg and N. They are the revolute clamp's ones as seen 0.1m from its axis, at mid jaw.
    parallel_gripper_stiffness = 50000.0
    parallel_gripper_damping = revolute_gripper_damping/0.1**2
    gripper_damping = parallel_gripper_damping if parallel_gripper else revolute_gripper_damping
    dof_overrides = kyon_revolute_dof_overrides(rname)
    if parallel_gripper:
        jaw_radius = 0.1
        for jn in gripper_joints:
            dof_overrides["revolute_dof_armature_override"][(rname, jn)] /= jaw_radius**2
            dof_overrides["revolute_dof_damping_override"][(rname, jn)] /= jaw_radius**2
            dof_overrides["revolute_dof_frictionloss_override"][(rname, jn)] /= jaw_radius
    homing_ref = homing.copy()
    if spawn_legs:
        hip_pitch = -0.8727 # = -50/180*3.14159
        hip_roll =   0.0349 # = 2/180*3.14159
        knee =      -1.5707 # = -90/180*3.14159
        legs_homing_ref = {  
                        ("kyon","hip_roll_1") :     -hip_roll,
                        ("kyon","hip_pitch_1") :     hip_pitch,
                        ("kyon","knee_pitch_1") :   -knee,
                        ("kyon","hip_roll_2") :      hip_roll,
                        ("kyon","hip_pitch_2") :    -hip_pitch,
                        ("kyon","knee_pitch_2") :    knee,
                        ("kyon","hip_roll_3") :      hip_roll,
                        ("kyon","hip_pitch_3") :     hip_pitch,
                        ("kyon","knee_pitch_3") :   -knee,
                        ("kyon","hip_roll_4") :     -hip_roll,
                        ("kyon","hip_pitch_4") :    -hip_pitch,
                        ("kyon","knee_pitch_4") :    knee,
                        }
        # These are correct for stiffness=500
        legs_homing = { ("kyon","hip_roll_1") :   -0.166,
                        ("kyon","hip_roll_2") :    0.166,
                        ("kyon","hip_roll_3") :    0.092,
                        ("kyon","hip_roll_4") :   -0.092,
                        ("kyon","hip_pitch_1") :  -0.898,
                        ("kyon","hip_pitch_2") :   0.898,
                        ("kyon","hip_pitch_3") :  -0.882,
                        ("kyon","hip_pitch_4") :   0.882,
                        ("kyon","knee_pitch_1") :  1.679,
                        ("kyon","knee_pitch_2") : -1.679,
                        ("kyon","knee_pitch_3") :  1.63,
                        ("kyon","knee_pitch_4") : -1.63
                        }
        homing.update(legs_homing)
        homing_ref.update(legs_homing_ref)

    default_j_pos_range_arms = 0.8  # fraction of each joint's range usable around the homing reference
    j_pos_range_legs = 0.3  # fraction of each joint's range usable around the homing reference
    def j_pos_range_arms(jn):
        return {"shoulder_yaw_1" : 0.7,
                "shoulder_yaw_2" : 0.7,
                }.get(jn, default_j_pos_range_arms)

    feet_links  = [ ('kyon', 'contact_1'),
                    ('kyon', 'contact_2'),
                    ('kyon', 'contact_3'),
                    ('kyon', 'contact_4')]
    # feet_links  = [ ('kyon', 'knee_pitch_1_link'),
    #                 ('kyon', 'knee_pitch_2_link'),
    #                 ('kyon', 'knee_pitch_3_link'),
    #                 ('kyon', 'knee_pitch_4_link')]
    
    
    
    bool_to_xacro = {True : "true", False : "false"}
    # One call resolves every description this robot needs, and its result is already the dict that
    # xacro_extra_pkg_paths wants. The checkouts live in adarl_envs' own descriptions directory
    # (inside the workspace for an editable install), which descriptions_root can override.
    # zed_description is needed because kyon's xacro includes the ZED mounted on its head.
    descriptions = pydescriptions.resolve("kyon_urdf", "zed_description",
                                        root=descriptions_dir(),
                                        refs=robot_options.get("description_refs"))
    return {"model_file" : os.path.join(descriptions["kyon_urdf"], "urdf/kyon.urdf.xacro"),
            "robot_description_format" : "xacro",
            "model_kwargs" : {  "upper_body" : "true",
                                "legs" : bool_to_xacro[spawn_legs],
                                "floating_joint" : bool_to_xacro[spawn_legs],
                                "varta" : "true",
                                "camera_front_up" : bool_to_xacro[spawn_zed_cameras],
                                "camera_front_down" : bool_to_xacro[spawn_zed_cameras],
                                "add_fixed_base_joint" : bool_to_xacro[not spawn_legs],
                                "fixed_base_x" : -0.2,
                                "fixed_base_y" : 0.0,
                                "fixed_base_z" : 0.45,
                                "dagana_model" : robot_options.get("dagana_model", "boxy"),
                                "parallel_dagana" : bool_to_xacro[parallel_gripper],
                                "parallelogram_dagana" : bool_to_xacro[parallelogram_gripper],
                                # the cylinders across the tips of the boxy/boxy_slim revolute jaws
                                "dagana_teeth" : bool_to_xacro[robot_options.get("dagana_teeth", True)],
                                # 100-face collision meshes, and the ZED cameras as boxes (see kyon.urdf.xacro)
                                "collision_mesh_subfolder" : robot_options.get("collision_mesh_subfolder",
                                                                               "collision_simplified"),
                                # "visual_mesh_subfolder":""
                                },
            "xacro_extra_pkg_paths" : descriptions,
            # The head cameras are ZED X Minis with the 2.2mm lens: this sets the observation
            # camera's field of view, and the sensor the depth is degraded towards. Confirmed on the
            # robot: /zed_up/zed_node/depth/camera_info reports fx=fy=730.95 px at 1920x1200, i.e. a
            # 2.19 mm focal length, 0.8% from this entry's 737 px.
            "obs_camera_model" : "zedxmini2.2mm",
            "homing_joint_position" : homing,
            "homing_joint_position_references" : homing_ref,
            "robot_name" : rname,
            "robot_main_body_link" : "pelvis",
            "robot_root_link" : "pelvis",
            "homing_body_pose_xyz_xyzw" : (-0.20, 0., 0.45, 0., 0.02, 0., 1.),
            "default_max_joint_impedance_ctrl_torque" : 150.0,
            # The arms' motors efforts, as in kyon_urdf's limits.urdf.xacro (motorB/C/D_effort), and the revolute
            # dagana's (motor_dagana_effort, estimated from its motor's datasheet). The legs keep the default.
            "max_joint_impedance_ctrl_torques" : {(rname, f"{jn}{i}") : eff
                                                  for jn, eff in [("shoulder_yaw_",   122.0),
                                                                  ("shoulder_pitch_", 146.0),
                                                                  ("elbow_pitch_",    122.0),
                                                                  ("wrist_pitch_",     25.0),
                                                                  ("wrist_yaw_",       25.0)]
                                                  for i in (ctrl_arm_id, held_arm_id)}
                                                 | ({(rname, jn) : 11.0 for jn in gripper_joints}
                                                    if gripper_type == "revolute" else {}),
            "max_reach_height" : 0.8,
            "disallowed_contact_links" : [ ],
            "terminating_contact_pairs" : [ ],
            "controlled_joints" : controlled_joints,
            "control_mode_position_delta_max" : {"default": 0.05,
                                                 (rname, ctrl_gripper_joint): 0.001 if parallel_gripper else 0.05,
                                                 **{(rname, j): 0.01 for j in leg_joints}},
            "randomized_dof_armature_joints" : [JOINT_FILTERS.ALL_REVOLUTE],
            "randomized_mass_links" : [LINK_FILTERS.ALL_ROBOT],
            "randomized_friction_links" : [LINK_FILTERS.ALL],
            "randomized_com_links" : [(rname, "pelvis")],
            "randomized_dof_frictionloss_joints" : [JOINT_FILTERS.ALL_REVOLUTE],
            "randomized_dof_damping_joints" : [JOINT_FILTERS.ALL_REVOLUTE],
            "safety_limits_ratios_minmax_pve" : {k: [[ 0.9, 0.9, 0.9],
                                                     [ 0.9, 0.9, 0.9]] for k in homing.keys()},
            "control_limits_center" : homing_ref,
            "control_limits_ratios_minmax_pve" : {(rname,k): th.as_tensor(
                                                    [[ j_pos_range_arms(k), 0.9, 0.9],
                                                     [ j_pos_range_arms(k), 0.9, 0.9]]) for k in arm_joints + gripper_joints}
                                                 | {(rname,k): th.as_tensor(
                                                    [[ j_pos_range_legs, 0.9, 0.9],
                                                     [ j_pos_range_legs, 0.9, 0.9]]) for k in leg_joints},
            "control_limits_minmax_pve" : None,
            # The env adds the feet and the object, the knees touch the ground when the robot kneels or falls
            "enable_link_collisions" : ([((rname, f"knee_{i}"), [("ground","ground_link")]) for i in range(1,5)]
                                        if spawn_legs else [ ]),
            "knee_contact_links" : [(rname, f"knee_{i}") for i in range(1,5)] if spawn_legs else [],
            # The whole robot collides with itself. The hip pitch links' collision meshes overlap the pelvis' in
            # every pose (by 5-6 cm), so those pairs are excluded; no other pair touched at homing or over random
            # actions.
            "self_collision" : True,
            "self_collision_excluded_pairs" : ([((rname, f"hip_pitch_{i}_link"), (rname, "pelvis")) for i in range(1,5)]
                                               if spawn_legs else []),
            "manipulator_links" : [(rname, f"dagana_{ctrl_arm_id}_{link}")
                                   for link in (("base", "jaw", "claw") if parallelogram_gripper else ("base", "claw"))],
            "gripper_links" : [(rname, f"dagana_{ctrl_arm_id}_{link}")
                               for link in (("jaw", "claw") if parallelogram_gripper else ("base", "claw"))],
            # The clamp joint is agent-controlled, so the gripper-closing rewards can act on it.
            # Homing is open, and the joint closes towards its lower limit.
            "gripper_joints" : [(rname, ctrl_gripper_joint)],
            "feet_contact_links" : feet_links,
            "feet_bottom_links" : feet_links,
            "ctrl_joints_stiffness" : ({"default": 500.0, (rname, ctrl_gripper_joint): parallel_gripper_stiffness}
                                       if parallel_gripper else 500.0),
            "ctrl_joints_damping" : {"default": 20.0, (rname, ctrl_gripper_joint): gripper_damping},
            "mjx_opt_preset" : "faster",
            **dof_overrides,
            # Two points on the face of each jaw, 0.03m and 0.09m from where the jaw starts (0.02m and 0.07m
            # from where the parallelogram's 0.08m fingers start): the gripper targets the object anywhere on
            # the segment between them, see gripper_link_transforms.
            "gripper_link_transforms" : ([[(0.0,    0.005,   0.026,     0.0, 0.0, 0.0, 1.0), (0.0,    0.005,   0.076,     0.0, 0.0, 0.0, 1.0)],
                                          [(0.0,   -0.005,   0.026,     0.0, 0.0, 0.0, 1.0), (0.0,   -0.005,   0.076,     0.0, 0.0, 0.0, 1.0)]]
                                         if parallelogram_gripper else
                                         [[(0.0,   -0.0145,  0.111,     0.0, 0.0, 0.0, 1.0), (0.0,   -0.0145,  0.171,     0.0, 0.0, 0.0, 1.0)],
                                          [(-0.067, 0.0,    -0.0362125, 0.0, 0.0, 0.0, 1.0), (-0.127, 0.0,    -0.0362125, 0.0, 0.0, 0.0, 1.0)]]),
            "held_joints_damping" :   {"default": 50.0, (rname, held_gripper_joint): gripper_damping},
            "held_joints_stiffness" : {"default": 500.0,
                                       **({(rname, held_gripper_joint): parallel_gripper_stiffness} if parallel_gripper else {})},
            "table_height" : ("uniform", (0.001, 0.001)),
            "spawn_table" : False, # the object lies on the floor
        }

# Every entry is called as entry(robot_options=...), and the variants only change a default, so an
# explicit robot_options from the config still wins.
robot_args_registry["kyon"]       = get_kyon_args
robot_args_registry["kyon_right"] = lambda robot_options={}: get_kyon_args({"ctrl_arm": "right", **robot_options})
robot_args_registry["kyon_legs"]  = lambda robot_options={}: get_kyon_args({"spawn_legs": True, **robot_options})


def runner_builder_to_vecenv(runner_builder: VecEnvRunnerBuilderProtocol) -> VecEnvBuilderProtocol:
    def builder(seed,
                run_folder,
                num_envs : int,
                env_builder_args : dict,
                env_name : str = ""):
        mode = env_builder_args["mode"].strip().lower()
        quiet = env_builder_args["quiet"]
        stepLength_sec = env_builder_args["stepLength_sec"]

        if mode == "pybullet":
            device = env_builder_args["th_device"]
            def single_env_builder(seed : int,
                            log_folder : str,
                            is_eval : bool, 
                            env_builder_args : dict):
                return env_builder(seed=seed, log_folder=log_folder,is_eval=is_eval,env_builder_args=env_builder_args,runner_builder=runner_builder)
            env = build_vec_env(env_builder=single_env_builder,
                                env_builder_args=env_builder_args,
                                log_folder=run_folder,
                                seed=seed,
                                num_envs=num_envs,
                                collector_device=device,
                                env_action_device = device)
        else:
            vrunner = runner_builder( seed = seed,
                                        run_folder = run_folder,
                                        env_builder_args = env_builder_args,
                                        num_envs = num_envs,
                                        quiet=quiet)
            env = Runner2VecGymWrapper(runner=vrunner, quiet=quiet)
        
        # if video_save_freq >0:
        #     env = wrap_with_recorder(env,
        #                              stepLength_sec=stepLength_sec,
        #                              log_folder=log_folder,
        #                              video_save_freq=video_save_freq)
        env.reset(seed=seed)
        return env
    return builder


def runner_builder_to_singleenv(runner_builder: VecEnvRunnerBuilderProtocol) -> EnvBuilderProtocol:
    def builder(seed : int,
                log_folder : str,
                is_eval : bool, 
                env_builder_args : dict):
        quiet = env_builder_args["quiet"]
        stepLength_sec = env_builder_args["stepLength_sec"]
        vrunner = runner_builder( seed = seed,
                                    run_folder = log_folder,
                                    env_builder_args = env_builder_args,
                                    num_envs = 1,
                                    quiet=quiet,
                                    autoreset = False)
        return Runner2GymWrapper(runner=vrunner, quiet=quiet), 1/stepLength_sec
    return builder

grasp_vecenv_builder = runner_builder_to_vecenv(runner_builder)
centgrasp_singleenv_builder = runner_builder_to_singleenv(runner_builder)