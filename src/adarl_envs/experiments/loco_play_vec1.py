#!/usr/bin/env python3
from __future__ import annotations
import time
import inspect

import adarl.utils.dbg.dbg_img
from rreal.algorithms.rl_agent import load_agent
from rreal.algorithms.sac import SAC, compare_dicts
from rreal.algorithms.sac_helpers import EnvBuilderProtocol
from rreal.algorithms.ppo2 import PPO
import adarl.utils.dbg.ggLog as ggLog
import adarl.utils.utils
import numpy as np

import os
import torch as th
import adarl.utils.session
import adarl.utils.dbg.dbg_img as dbg_img
from adarl.utils.tensor_trees import map_tensor_tree, TensorTree
from adarl_envs.experiments.loco_builder import named_loco_single_env_builder, get_quad_args, get_kyon_args, get_centauro_args, get_go1_args, robot_args_registry
from adarl_envs.env.LocomotionVecEnv import LocomotionVecEnv
from adarl.utils.base_utils import record_time, clear_recorded_times, print_recorded_times, isinstance_noimport, set_disable_clear_recorded_times

import adarl.utils.dbg
from typing import Any
import math
from rreal.algorithms.hardcoded_policies import FixedPolicy, SinPolicy, RandPolicy


def get_home_action(env, robot : str, device, robot_options : dict = {}):
    base_env = env.get_runner().get_base_env()
    if isinstance_noimport(base_env, "RobotVecEnv"):
        home_jpose = robot_args_registry[robot](robot_options=robot_options)["homing_joint_position_references"]
        stiffness = 400
        damping = 10
        home_pvesd = {k:[v, 0.0, 0.0, stiffness, damping] for k,v in home_jpose.items()}
        # pvesd_to_action returns (vec_size, action_dim); take the single env's action so the
        # shape matches the sim branch (action_dim,) and get_act_range().
        action_len = base_env._action_helper.single_action_len()
        if base_env._action_helper._control_mode == base_env._action_helper.CONTROL_MODES.POSITION_DELTA:
            # the action is a step from the last reference, staying put is no step
            home_action = th.zeros((action_len,), device=device)
        else:
            home_action = base_env._action_helper.pvesd_to_action(home_pvesd)[0]
    else:
        action_len = 12
        home_action = th.zeros((action_len,), device=device)
    return home_action, action_len


def get_act_range(env, robot : str, device):
    base_env = env.get_runner().get_base_env()
    if robot == "kyon" and isinstance_noimport(base_env, "RobotVecEnv"):
        # By joint name: the actions are not always the 12 leg joints in model order (the feet add the
        # ankles, with held arms the joints come in homing order)
        per_joint_type = {"hip_roll": 0.0, "hip_pitch": -0.1, "knee_pitch": 0.17, "ankle_pitch": 0.1}
        return th.as_tensor([next(r for jt,r in per_joint_type.items() if jn.startswith(jt))
                             for _,jn in base_env._action_helper._joints], device = device)
    if robot == "kyon_arms":
        hx, hy, ky = 0.0, 0.1, 0.17
        act_range = th.as_tensor([   hx, -hy,  ky,
                                     hx, -hy,  ky,
                                     hx, -hy,  ky,
                                     hx, -hy,  ky,
                                    0.5,  0.5,  0.5,
                                    0.0,  0.5,  0.5,
                                    0.0,  0.5,  0.5,
                                    0.0,  0.5,  0.5,
                                    ],device = device)
    elif robot == "centauro":
        act_range = th.as_tensor([0.1], device = device)
    else:
        if robot == "quad":
            hx, hy, ky = 0.0, 0.1, 0.2
        elif robot == "kyon":
            hx,hy,ky = 0.0, 0.1, 0.17
        elif robot == "spot":
            hx,hy,ky = 0.0, 1.0, 1.0
        elif robot == "go1":
            hx,hy,ky = 0.0, 0.4, 0.8
        else:
            raise RuntimeError(f"Unknown robot '{robot}'")
        act_range = th.as_tensor([   hx, -hy,  ky,
                                    hx, -hy,  ky,
                                    hx, -hy,  ky,
                                    hx, -hy,  ky],device = device)
    return act_range

def build_fixed_policy(env, robot : str, scale : float = 0.0, device : th.device = th.device("cpu"), robot_options : dict = {}):
    home_action, _ = get_home_action(env, robot, device, robot_options)
    return FixedPolicy(  cmd = home_action)

def build_sin_policy(env, robot : str, scale : float = 0.0, device = th.device("cpu"), robot_options : dict = {}):
    home_action, action_len = get_home_action(env, robot, device, robot_options)
    speed = 0.8 if robot!="go1" else 0.5
    act_range = get_act_range(env, robot, device)
    return SinPolicy(  act_scale=act_range*scale,
                        act_offset=home_action,
                        act_speed=th.as_tensor([speed], device = device),
                        action_size=action_len,
                        dt=0.05)

def build_rand_policy(env, robot : str, scale : float = 0.0, device : th.device = th.device("cpu")):
    act_range = get_act_range(env, robot, device)
    return RandPolicy( act_scale=act_range*scale,
                        action_size=env.get_runner().get_base_env()._action_helper.single_action_len())



from adarl.envs.vec.EnvRunnerRecorderWrapper import EnvRunnerRecorderWrapper
def find_recorder_wrapper(env) -> EnvRunnerRecorderWrapper | None:
    from adarl.envs.vec.Runner2GymWrapper import Runner2GymWrapper
    from adarl.envs.vec.EnvRunnerWrapper import EnvRunnerWrapper
    if isinstance(env, Runner2GymWrapper):
        recorder = env
        while recorder is not None and not isinstance(recorder, EnvRunnerRecorderWrapper):
            if isinstance(recorder, EnvRunnerWrapper):
                recorder = recorder.get_base_runner()
            else:
                recorder = None
    return recorder




robot_heights = {   "kyon" : [0.493,0.493],
                    "go1" : [0.30,0.30],
                    "centauro" : [0.79,0.79],
                    }

def get_robot_heights(args) -> list[float]:
    """Min and max commanded pelvis height. On the flat feet kyon stands 0.026m higher, as in loco_kyon --feet."""
    if args["robot"].lower() == "kyon" and args["feet"]:
        return [0.519,0.519]
    return robot_heights.get(args["robot"].lower(), [0.5,0.5])



def adarl_builder_and_args(args):
    step_length_sec = 20/1024
    max_steps_per_episode=500 #int(ep_duration_sec/step_length_sec)
    mode = args["mode"]
    env_device = th.device("cuda") if mode == "mjx" else th.device("cpu")
    height_pixels = args["resolution"] #if mode == "mjx" else 720
    pixel_resolution = (height_pixels,int(height_pixels*16/9))
    record = args["record"] or args["verbose_recording"]
    skip_optionals = not args["verbose_recording"]
    realworld = args["mode"] in ["xbot","xbot-zmq"]

    world = "flat_ground"
    if world == "pyramids":
        terminal_gravity_angle = 60 * math.pi / 180.0
    else:
        terminal_gravity_angle = 30 * math.pi / 180.0

    degree2rad = math.pi/180
    r = 0.0 # randomization strength
    n = 1.0 # noise strength
    p = 1.0 # penalties strength
    eps = 0 #1e-6 # For disabled things (but no zero, so I can still see how they would behave)
    env_builder_args = {
        "action_smoothing_halflife_sec" : 0.0,
        "control_mode" : "position_delta" if args["position_delta"] else "position",
        "control_mode_position_delta_max" : {"default": 0.12} if args["position_delta"] else None, # only used with control_mode "position_delta", as in loco_kyon
        "desired_foot_clearance" : 0.1,
        "enable_limits_safety" : True,
        "enable_posref_safety" : True,
        "enable_reference_filter" : True,
        "enable_rendering" : False,
        "extrinsics_only_privileged" : False,
        "fail_on_safety" : False,
        "frame_stack_length" : 3,
        "goal_err_smoothing_halflife_sec" : 0.05,
        "goal_resampling_probability_per_sec" : 0.1,
        "goal_speed_minmax" : (0,1.0),
        "goal_yaw_minmax" : (-math.pi, math.pi),
        "goal_yaw_vel_minmax" : (-1.0, 1.0),
        "goal_yaw_vel_zero_ratio" : 0.25,
        "goal_height_minmax" : get_robot_heights(args),
        "held_joints_damping" :   {("centauro","twisting_pelvis_joint"):5.0,
                                   ("centauro","j_wheel_1"):50.0,
                                   ("centauro","j_wheel_2"):50.0,
                                   ("centauro","j_wheel_3"):50.0,
                                   ("centauro","j_wheel_4"):50.0,
                                    "default": 10.0}, # as in loco_kyon: at 500 the light kyon wrists shake and fall
        "held_joints_stiffness" : {("centauro","twisting_pelvis_joint"):2000.0,
                                   ("centauro","j_wheel_1"):0.0,
                                   ("centauro","j_wheel_2"):0.0,
                                   ("centauro","j_wheel_3"):0.0,
                                   ("centauro","j_wheel_4"):0.0,
                                    "default": 500.0},
        "history_length_action_raw" : 3,
        "history_length_action_smoothed" : 1,
        "impulse_duration_minmax" : [0.01, 2.5],
        "impulse_mean_std" : [20.0,50.0],
        "impulse_probability_per_sec" : 0.0,
        "init_on_reset_ratio" : 0.7,
        "just_health_reward" : False,
        "log_info_stats" : True,
        "longterm_states_decimation_time" : 1.0, # Averaging of the joint pose for the position reward
        "max_goal_height_pos_change_speed" : 0.1,
        "max_goal_height_speed" : 0.1,
        "max_steps_per_episode" : max_steps_per_episode,
        "merge_privileged" : False,
        "minimal_infos" : True,
        "mode" : mode,
        "no_infos" : False,
        "noise_abs_obs_angvel_ep_mustd_step_std" :      [0.0, 0.02*n,  0.1*n],
        "noise_abs_obs_gravity_ep_mustd_step_std" :     [0.0, 0.0*n,   0.1*n],
        "noise_abs_obs_joints_pve_ep_mustd_step_std" :  [0.0, 0.001*n, 0.1*n],
        "noise_abs_obs_linacc_ep_mustd_step_std" :      [0.0, 0.0,     0.0],
        "noise_abs_obs_linvel_ep_mustd_step_std" :      [0.0, 0.0,     0.0],
        "noise_abs_obs_posz_ep_mustd_step_std" :        [0.0, 0.0,     0.0],
        "noise_action_delay_mustd_std" : (0.008, 0.01*n, 0.0025*n),
        "noise_action_mustd" : (0.0,   0.0),
        "observe_actor_safety_state" : True,
        "observe_full_robot_state" : False,
        "offset_envs_ep_starts" : False,
        "observe_randomizations" : True,
        "observe_impulses" : False,
        "pitchnroll_reward_settle_point" : 15*degree2rad, # ~zero reward after this angle
        "playground_style_reward" : False,
        "posref_err_history_length" : 5,
        "quiet" : False,
        "randomization_recycle_init_pose" : True,
        "randomized_initial_joint_pose_range" : 0.3,
        "randomized_homing_body_position_minmax_xyz" : ((0, 0, get_robot_heights(args)[0]-0.043), (0, 0, get_robot_heights(args)[1]+0.057)), # spawn at the origin, in view of the gui camera; z is clearance above the local ground
        "randomized_com_xyz_diff_distribution" : ("normal",([0.,0.,0.],[0.10*r,0.02*r,0.02*r])),
        "randomized_dof_armature_ratios" :      ("uniform", [0.1*r,10.0*r]),
        "randomized_dof_damping_ratios":        ("uniform", [0.1*r,10.0*r]),
        "randomized_dof_frictionloss_ratios":   ("uniform", [0.1*r,10.0*r]),
        "randomized_friction_slide_spin_roll_ratios" : ("uniform", ([0.8*r,0.8*r,0.8*r],[1.5*r,1.5*r,1.5*r])),
        "randomized_gains_damping_ratio_epstd"       : 0.2*r,
        "randomized_gains_stiffness_ratio_epstd"     : 0.2*r,
        "randomized_mass_ratios" : ("normal", (1.0, 0.1*r)),
        "randomization_recycle_model_alterations" : mode=="genesis", # Genesis has an issue with changing the armature, it's super slow
        "randomized_reference_filter_distribution" : ("uniform", (20.0, 50.0)),
        "record_video" : True,
        "reward_contacts_weight" :                  eps,
        "reward_failure_weight" :                   eps,
        "reward_feet_air_time_weight" :             10.0,
        "reward_feet_ground_time_weight" :          eps,
        "reward_feet_on_ground_weight" :            0.5,
        "reward_feet_step_height_weight" :          0.5,
        "reward_heading_velocity_weight" :          eps,
        "reward_heading_weight" :                   eps,
        "reward_health_weight" :                    1.0,
        "reward_height_position_weight" :           0.5,
        "reward_height_velocity_weight" :           0.1,
        "reward_joint_acc_on_vel_weight" :          eps,
        "reward_joint_acceleration_weight" :        eps,
        "reward_joint_actacc_weight" :              1.0*p,
        "reward_joint_actdiff_weight" :             1.0*p,
        "reward_joint_energy_weight" :              eps,
        "reward_joint_position_limit_weight" :      eps,
        "reward_joint_position_weight" :            eps,
        "reward_joint_posref_acc_weight":           eps,
        "reward_joint_posref_vel_weight" :          eps,
        "reward_joint_power_weight" :               0.002*p,
        "reward_joint_sensed_effort_weight" :       eps,
        "reward_joint_stand_position_weight" :      5.0,
        "reward_joint_stand_velocity_weight" :      1.0,
        "reward_joint_torque_limit_weight" :        eps,
        "reward_joint_torque_weight" :              0.0001*p,
        "reward_joint_torquediff_weight" :          eps,
        "reward_joint_torqueref_weight" :           eps,
        "reward_joint_velocity_limit_weight" :      eps,
        "reward_joint_velocity_weight" :            eps,
        "reward_joint_velref_weight" :              eps,
        "reward_pitchnroll_velocity_weight" :       0.5,
        "reward_pitchnroll_weight" :                0.5,
        "reward_safety_triggered_weight" :          0.5,
        "reward_scale_nolength":                    0.01,
        "reward_slip_weight" :                      1.0,
        "reward_superweight_joint_penalties" :      1.0,
        "reward_tracking_weight" :                  1.0,
        "reward_yaw_vel_tracking_weight" :          1.0,
        "robot_model" : args["robot"],
        "robot_options" : {
            "enable_arms" : args["arms"],
            "control_arms" : False, # as in loco_kyon --arms: present, held at homing by the env
            "feet" : args["feet"],
        },
        "safety_cooldown_halflife_sec" : 1.0,
        "saturate_jimp_posref_limits" : False,
        "split_rewards" : False,
        "step_max_good_air_duration" : 0.5,
        "step_max_good_ground_duration" : 0.5,
        "step_min_good_air_duration" : 0.2,
        "step_min_good_ground_duration" : 0.1,
        "stepLength_sec" : step_length_sec,
        "terminate_on_body_contact" : False,
        "terminate_on_crash" : False,
        "terminate_on_safety" : False,
        "th_device" : env_device,
        "ui_camera_resolution_hw" : [144,256],
        "use_contacts" : False,
        "verbose_infos" : False,
        "video_save_freq" : 0,
        "walltime_factor" : 1.0,
    }

    enable_rendering = (record or args["publishimg"]) and not realworld
    env_builder_args.update({
        "noise_action_delay_mustd_std" : (0.0, 0.0, 0.0) if realworld else env_builder_args["noise_action_delay_mustd_std"],
        "offset_envs_ep_starts" : False,
        "enable_rendering" : enable_rendering,
        "record_video" : enable_rendering,
        "verbose_infos" : (not skip_optionals) or record,
        "minimal_infos" : skip_optionals or not record,
        "no_infos" : skip_optionals or not record,
        "video_save_freq" : 1 if record else 0,
        "noise_action_delay_mustd_std" : (0.0,0.0,0.0),
        "noise_action_mustd" : (0.0,0.0),
        "noise_abs_obs_joints_pve_ep_mustd_step_std" :  (0.0, 0.0, 0.0),
        "noise_abs_obs_linvel_ep_mustd_step_std" :      (0.0, 0.0, 0.0),
        "noise_abs_obs_linacc_ep_mustd_step_std" :      (0.0, 0.0, 0.0),
        "noise_abs_obs_angvel_ep_mustd_step_std" :      (0.0, 0.0, 0.0),
        "noise_abs_obs_posz_ep_mustd_step_std" :        (0.0, 0.0, 0.0),
        "noise_abs_obs_gravity_ep_mustd_step_std" :     (0.0, 0.0, 0.0),
        "ui_camera_resolution_hw" : pixel_resolution,
        "log_info_stats" : (not skip_optionals) or record,
        # "randomized_initial_joint_pose_range" : 0.0,
        # "randomized_homing_body_position_minmax_xyz" : None, # keep the base at its homing spot
        "randomized_com_xyz_diff_distribution" : ("normal",([0.,0.,0.],[0.10*r,0.02*r,0.02*r])),
        "randomized_friction_slide_spin_roll_ratios" : [0.2*r,0.2*r,0.2*r],
        "randomized_dof_frictionloss_ratios"         : 1.0,
        "randomized_dof_damping_ratios"              : 1.0,
        "randomized_gains_damping_ratio_epstd"       : 0.0*r,
        "randomized_gains_stiffness_ratio_epstd"     : 0.0*r,
        "randomized_mass_ratios" : ("normal", (1.0, 0.1*r)),
        "randomized_dof_armature_ratios" : 1.0,
        "randomized_reference_filter_distribution" : ("uniform", (40.0, 40.0)),
        "impulse_probability_per_sec" : 0.0,
        "show_gui" : args["gui"],
        "just_health_reward" : True,
        "goal_resampling_probability_per_sec" : 0.0,
        "walltime_factor" : args["rt_factor"],
        "record_whole_joint_trajectories" : False,
        "xbotzmq_remote_ip" : args["xbotzmq_remote_ip"],
        "xbotzmq_tcp_service_port" : args["xbotzmq_tcp_service_port"],
        "xbotzmq_tcp_cmd_port" : args["xbotzmq_tcp_cmd_port"],
        "xbotzmq_tcp_state_port" : args["xbotzmq_tcp_state_port"],
        "world_description_format" : "predefined",
        "world_description_string" : world,
        "terminal_gravity_angle" : terminal_gravity_angle
        # "mjx_opt_override" : {"noslip_iterations": 10, "impratio": 10.0, "iterations" : 20}
        })
    return named_loco_single_env_builder, env_builder_args, step_length_sec

def pg_builder_and_args(args):
    from adarl_envs.experiments.playground_builder import playground_single_env_builder

    step_length_sec = 20/1024  # use multiples of 1/1024 to keep it representable in binary (so we can step precisely)
    max_steps_per_episode=250 #int(ep_duration_sec/step_length_sec)

    env_builder_args = {
        "video_save_freq" : 1,
        "record_video" : True,
        "env_name" : "SpotFlatTerrainJoystick",
        "quiet" : False,
        "th_device" : th.device("cuda",0),
        "log_info_stats": True,
        "randomize_step_timeout_counters": True,
        "camera" : "track",
        "episode_length" : max_steps_per_episode,
        "autoreset" : True,
        "playground_config_overrides": {"reward_config.scales.feet_clearance":0.0,
                                        "reward_config.scales.feet_height":0.0,
                                        "obs_noise.scales.joint_pos": 0.0,
                                        "obs_noise.scales.gyro" : 0.0,
                                        "obs_noise.scales.gravity" : 0.0,
                                        "obs_noise.scales.feet_pos" : [0.0, 0.0, 0.0],
                                        }
    }
    return playground_single_env_builder, env_builder_args, step_length_sec









def runFunction(seed, folderName, resumeModelFile, run_id, args):

    if args["pg"]:
        builder, env_builder_args, step_length_sec = pg_builder_and_args(args)
    else:
        builder, env_builder_args, step_length_sec = adarl_builder_and_args(args)

    return play(seed,
                folderName,
                run_id, args,
                env_builder = builder,
                env_builder_args = env_builder_args,
                step_length_sec = step_length_sec,
                render=args["publishimg"],
                robot = args["robot"],
                deterministic = not args["stochastic"])



def play(seed, folderName, run_id, args,
         env_builder : EnvBuilderProtocol,
         env_builder_args : dict[str,Any],
         step_length_sec : float, render : bool,
         robot : str,
         deterministic : bool):
    
    if args["agent_device"].lower() == "cpu":
        # Force all torch loads to CPU, even things that are loaded through
        # other libraries (e.g. yaml, pickle).
        # TODO: Can this be done better?
        import torch
        import functools
        torch.load = functools.partial(torch.load, map_location=torch.device("cpu"))
    ggLog.info(f"Starting run")
    if render:
        adarl.utils.dbg.dbg_img.helper.enable_web_dbg(True)
    log_folder, session = adarl.utils.session.adarl_startup(   __file__,
                                                        inspect.currentframe(),
                                                        seed=seed,
                                                        folderName=folderName,
                                                        experiment_name=os.path.basename(__file__),
                                                        run_id=run_id,
                                                        run_comment=args["comment"],
                                                        use_wandb=False)

    # th.cuda.set_sync_debug_mode("warn")
    if args["agent_device"].lower() == "cpu":
        device = th.device("cpu")
    elif args["agent_device"].lower() == "cuda":
        device = adarl.utils.utils.torch_selectBestGpu()
    else:
        device = th.device(args["agent_device"])
    env_device = env_builder_args["th_device"]
    ggLog.info("Building env...")

    env, fps = env_builder( log_folder=log_folder+"/eval",
                            seed=seed+100000000,
                            env_builder_args = env_builder_args,
                            is_eval=False)
    recorder = find_recorder_wrapper(env)
    ggLog.info("Built")
    control_mode = args["control"].lower().strip()
    if control_mode=="pretrained":
        model = load_agent(args["model"], device)
        if isinstance(model, SAC):
            # only the actor runs here: the critic's observations (e.g. randomizations) may legitimately differ
            model.check_env_space(env.observation_space, env.action_space, check_critic_observations=False)
        trained_env_builder_args = model.get_reference_init_args()["env_builder_args"]
        try:
            equal, diffs = compare_dicts(env_builder_args, trained_env_builder_args)
            if not equal:
                ggLog.warn(f"Loaded model was trained with different env args: \n{diffs}")
        except Exception as e:
            ggLog.warn(f"Could not compare env args with trained model: {type(e)}: {e}")
    elif control_mode=="fixed":
        model = build_fixed_policy(env = env, robot=robot, device= env_device, robot_options=env_builder_args["robot_options"])
    elif control_mode=="random":
        model = build_rand_policy(env=env, robot=robot, scale=1.0, device = env_device)
    elif control_mode == "sine":
        model = build_sin_policy(env, robot=robot, scale = 1.0, device = env_device, robot_options=env_builder_args["robot_options"])
    else:
        raise RuntimeError(f"Unknown control mode '{control_mode}'")

    play = True
    verbose = False
    interactive = False
    rewards = []
    durations = []
    avg10_dists = []

    gamepad : "GamepadTeleop | None" = None

    if render:
        img = env.render()
        dbg_img.helper.publishDbgImg("render", img_callback=lambda: img)
    try:
        while play:
            cmd = None
            options = {}
            if args["evaluate"] is None:
                while cmd != "c":
                    print(  f"\n"
                            f"Enter:\n"
                            f"  - 'c' to start an episode.\n"
                            f"  - 'interactive' to enter interactive control.\n"
                            f"  - 'quit' to quit:\n")
                    cmd = input(f" > ")
                    if cmd == "quit":
                        play = False
                        break
                    elif cmd == "interactive":
                        print(  f" Gamepad teleop via joyzmq. Start a publisher first:\n"
                                f"   joyzmq-keyboard  (keyboard)   or   joyzmq-joystick  (joystick)\n"
                                f"   left stick:  move (direction + speed)\n"
                                f"   right stick: yaw velocity (x) and height rate (y)\n"
                                f"   d-pad: camera pitch/yaw,  LB/RB: camera zoom\n"
                                f"   RS: stop,  RE: flip direction,  RN: terminate episode")
                        time.sleep(1)
                        interactive = True
                        options["max_ep_steps"] = 100_000
                        if gamepad is None:
                            from joyzmq import GamepadTeleop  # lazy import: only needed for interactive teleop
                            gamepad = GamepadTeleop(connect=args["gamepad_addr"])
                        cmd = 'c'
                if not play:
                    break
            else:
                if session.run_info["collected_episodes"].value >= args["evaluate"]:
                    break
            if not play:
                break
            obs : TensorTree[th.Tensor]

            minmax_height = get_robot_heights(args)
            h = sum(minmax_height)/2

            if interactive:
                cmd_xys = [1.0,0.0,0.0]
                cmd_yawvel = 0.0
                cmd_height = h
            else:
                direction = np.random.rand()*2*3.14159
                speed = 1.0*np.random.rand()
                cmd_xys = [np.cos(direction), np.sin(direction), speed]
                cmd_yawvel = (np.random.rand()*2-1)*0.5*(np.random.rand()>0.5)
                cmd_height = h
            cmd_xys[2] = cmd_xys[2]*args["speed_scale"]
            if cmd_xys[2] == 0.0:
                cmd_xys[0] = 1.0
                cmd_xys[1] = 0.0
            options["goal_rel_linvel_xys"] = tuple(cmd_xys)
            options["goal_yaw_vel"] = cmd_yawvel
            options["goal_abs_height"] = cmd_height
            # options["goal_velocity_xy"] = [cmd_xys[0]*cmd_xys[2], cmd_xys[1]*cmd_xys[2]]
            obs, info = env.reset(options = options)  #type: ignore
            ggLog.info(f"env resetted")
            # ggLog.info(f"ep_config = {info['ep_config']}")
            done = False
            zero_all_commands = interactive
            ep_reward = 0
            step_count = 0
            step_wallduration = float("nan")
            full_step_wallduration = float("nan")
            ep_wall_duration = 0
            rt = args["rt_factor"]
            model.reset_hidden_state()
            if render:
                img = env.render()
                dbg_img.helper.publishDbgImg("render", img_callback=lambda: img)
                time.sleep(step_length_sec/rt)
            base_env : LocomotionVecEnv = env.get_runner().get_base_env()
            print(f"Env is of type {type(base_env)}")

            if isinstance(base_env, LocomotionVecEnv):
                # base_env.set_cam_pose((1.583, 0.201, 2.149))
                base_env.set_goal(  goal_rel_linvel_xys = tuple(cmd_xys),
                                    goal_abs_height = cmd_height,
                                    goal_yaw_vel = cmd_yawvel,
                                    goal_heading_yaw = 0.0)
            while not done:
                t0 = time.monotonic()
                set_disable_clear_recorded_times(True)
                record_time("start_step")
                session.run_info["collected_steps"].value += 1
                # ggLog.info(f"ep_config = {info['ep_config']}")
                t0_pred = time.monotonic()
                obs_batch = map_tensor_tree(obs,lambda t: th.unsqueeze(t,0).to(device))
                act_info = {}
                action = model.predict_action(obs_batch, deterministic = deterministic, extra_returns=act_info)
                if recorder is not None:
                    recorder.add_to_extra_info({"act_log_prob": act_info.get("log_prob", -1)})
                t0_step = time.monotonic()
                record_time("pre env step")
                obs, reward, terminated, truncated, info = env.step(action.detach().squeeze()) #type: ignore
                record_time("post env step")
                record_time("post print")
                t1_step = time.monotonic()
                if render:
                    img = env.render()
                    dbg_img.helper.publishDbgImg("render", img_callback=lambda: img)
                record_time("post render")
                # input("press enter")
                if verbose:
                    print(f"obs = {obs}\n"+
                        f"rew = {reward}\n"+
                        f"terminated = {terminated}\n"+
                        f"truncated = {truncated}\n")
                if interactive:
                    cmd_angle = np.arctan2(cmd_xys[1], cmd_xys[0])
                    cam_dist_pitch_yaw_diff = [0.0, 0.0, 0.0]
                    flip = False
                    pad = gamepad.poll()
                    if pad is not None:
                        if pad.LN: cam_dist_pitch_yaw_diff[1] =  5*3.14159/180
                        if pad.LS: cam_dist_pitch_yaw_diff[1] = -5*3.14159/180
                        if pad.LW: cam_dist_pitch_yaw_diff[2] = -5*3.14159/180
                        if pad.LE: cam_dist_pitch_yaw_diff[2] =  5*3.14159/180
                        if pad.lb: cam_dist_pitch_yaw_diff[0] = -0.1
                        if pad.rb: cam_dist_pitch_yaw_diff[0] =  0.1

                        if gamepad.pressed_edge("RS"):
                            zero_all_commands = not zero_all_commands
                        if pad.age()>0.5:
                            zero_all_commands = True

                        if zero_all_commands:
                            speed = 0.0
                            cmd_yawvel = 0.0
                        else:
                            cmd_xy = (pad.lx, pad.ly)
                            # left stick -> linear velocity command (direction + speed)
                            speed = min(1.0, math.hypot(*cmd_xy)**2)*args["speed_scale"]
                            cmd_angle = math.atan2(cmd_xy[1], cmd_xy[0])-(90.0*math.pi/180)

                            cmd_yawvel = -math.copysign(1,pad.rx)*pad.rx**2*args["speed_scale"]
                            cmd_height += pad.ry**2 * 0.005
                            print(f"pad = {pad.lx, pad.ly}, speed = {speed}, cmd_angle = {cmd_angle}, cmd_yawvel = {cmd_yawvel}, cmd_height = {cmd_height}")

                            # right stick -> yaw velocity (x) and height rate (y)
                            # d-pad -> camera pitch/yaw,  bumpers -> camera distance
                            # discrete actions, only on the rising edge
                        flip = gamepad.pressed_edge("RE")
                        if gamepad.pressed_edge("RN"):
                            truncated = True
                    cmd_xys[0] = np.cos(cmd_angle)
                    cmd_xys[1] = np.sin(cmd_angle)
                    cmd_xys[2] = speed
                    if cmd_xys[2] == 0.0:
                        cmd_xys[0] = 1.0
                        cmd_xys[1] = 0.0
                    cmd_height = np.clip(cmd_height, minmax_height[0], minmax_height[1])
                    if flip:
                        cmd_xys = [-cmd_xys[0], -cmd_xys[1], -cmd_xys[2]]

                    if isinstance(base_env, LocomotionVecEnv):
                        curr_pose = base_env.get_cam_pose()
                        base_env.set_cam_pose(curr_pose + th.as_tensor(cam_dist_pitch_yaw_diff, device=curr_pose.device))
                        base_env.set_goal(goal_rel_linvel_xys = tuple(cmd_xys),
                                          goal_abs_height = cmd_height,
                                          goal_yaw_vel = cmd_yawvel,
                                          goal_heading_yaw = 0.0)
                if isinstance(base_env, LocomotionVecEnv):
                    goals = base_env.get_goals()
                    goal_rel_linvel_xys = goals["rel_linvel_xys"][0].tolist()
                    goal_height = goals["abs_height"][0].item()
                else:
                    goal_rel_linvel_xys = [0.0, 0.0, 0.0]
                    goal_height = 0.0
                step_count += 1

                done = terminated or truncated
                ep_reward += reward
                step_wallduration = time.monotonic()-t0
                ep_wall_duration += step_wallduration

                record_time("pre sleep")
                if args["mode"] not in ["xbot","xbot-zmq"]:
                    time.sleep(max(0,step_length_sec/rt - step_wallduration))
                record_time("step end")
                full_step_wallduration = time.monotonic()-t0
                set_disable_clear_recorded_times(False)
                print_recorded_times(False)
                clear_recorded_times()
                ggLog.info(f"step = {step_count: 3d} rtfactor = {step_length_sec/full_step_wallduration:.2f}"
                           f" max_rtfactor = {step_length_sec/step_wallduration:.2f} tpred={t0_step-t0_pred:1.4f}"
                           f" tstep={t1_step-t0_step:1.4f} \t"
                           f" cmd_reldir={np.arctan2(goal_rel_linvel_xys[1], goal_rel_linvel_xys[0])/3.14159*180} \t"
                           f" cmd_speed={goal_rel_linvel_xys[2]} \t"
                           f" cmd_height={goal_height} \t"
                           f" cmd_yaw_vel={cmd_yawvel} \t"
                           f" stopped={zero_all_commands}")
                # print_recorded_times()
            if step_count>0:
                rewards.append(th.as_tensor(ep_reward,device="cpu").sum().item())
                durations.append(th.as_tensor(step_count,device="cpu").item())
                # avg10_dists.append(info["avg_vel_track_err"])
            with session.run_info["collected_episodes"].get_lock():
                session.run_info["collected_episodes"].value += 1
            ggLog.info("\n"
                    f"Episode reward =  {ep_reward}\n"
                    f"Wall duration =   {ep_wall_duration:.2f}s\n"
                    f"Sim  duration =   {step_count*step_length_sec:.2f}s\n"
                    f"Realtime factor = {step_count*step_length_sec/ep_wall_duration:.2f}\n")
    finally:
        if gamepad is not None:
            gamepad.close()
    rewards = np.array(rewards)
    durations = np.array(durations)
    # avg10_dists = np.array(avg10_dists)
    ggLog.info(f"Avg reward = {rewards.mean()}, {rewards.std()} std")
    ggLog.info(f"Avg durations = {durations.mean()}, {durations.std()} std")
    # ggLog.info(f"Avg avg10_dists = {avg10_dists.mean()}, {avg10_dists.std()} std")
    # env.reset() # trigger video saving
    env.close()

if __name__ == "__main__":

    import os
    import argparse
    import multiprocessing
    from adarl.utils.session import launchRun

    ap = argparse.ArgumentParser()
    # ap.add_argument("--evaluate", default=None, type=str, help="Load and evaluate model file")
    ap.add_argument("--seedsNum", default=1, type=int, help="Number of seeds to test with")
    # ap.add_argument("--seeds", nargs="+", required=False, type=int, help="Seeds to use")
    # ap.add_argument("--no_rb_checkpoint", default=False, action='store_true', help="Do not save replay buffer checkpoints")
    # ap.add_argument("--robot_pc_ip", default=None, type=str, help="Ip of the pc connected to the robot (which runs the control, using its rt kernel)")
    ap.add_argument("--seedsOffset", default=0, type=int, help="Offset the used seeds by this amount")
    ap.add_argument("--comment", required = True, type=str, help="Comment explaining what this run is about")
    ap.add_argument("--model", required = False, default=None, type=str, help="Model to load")
    ap.add_argument("--mode", default="mjx", type=str, help="Adapter to use [pybullet,xbot-gazebo,mjx]")
    ap.add_argument("--robot", default="kyon", type=str, help="Robot to be used")
    ap.add_argument("--rt-factor", default=1.0, type=float, help="Tentative realtime factor")
    ap.add_argument("--evaluate", default=None, type=int, help="Evaluate the policy with this number of episodes")
    ap.add_argument("--gui", default=False, action='store_true', help="Start the gui, instead of streaming renderings")
    ap.add_argument("--record", default=False, action='store_true', help="Record episode videos")
    ap.add_argument("--control", default="sine", type=str, help="Controller to use [sine,fixed,random,pretrained]")
    ap.add_argument("--resolution", default=240, type=int, help="Vertical video resolution")
    ap.add_argument("--stochastic", default=False, action='store_true', help="Force the policy to be stochastic")
    ap.add_argument("--publishimg", default=False, action='store_true', help="publish rendered images to the web dbg server")
    ap.add_argument("--pg", default=False, action='store_true', help="Use playground env")
    ap.add_argument("--verbose-recording", default=False, action='store_true', help="Print detailed infos about the env step timings and outputs")
    ap.add_argument("--agent-device", default="cpu", type=str, help="Device to load the model on (cpu or cuda)")
    ap.add_argument("-zmqip",  "--xbotzmq-remote-ip", default="127.0.0.1", type=str, help="If in xbot-zmq mode, the ip to connect to for receiving observations and sending actions")
    ap.add_argument("-zmqsrv", "--xbotzmq-tcp-service-port", default=5557, type=int, help="If in xbot-zmq mode, the TCP service port to connect to")
    ap.add_argument("-zmqcmd", "--xbotzmq-tcp-cmd-port", default=5558, type=int, help="If in xbot-zmq mode, the TCP command port (for sending actions)")
    ap.add_argument("-zmqsta", "--xbotzmq-tcp-state-port", default=5559, type=int, help="If in xbot-zmq mode, the TCP state port (for receiving observations)")
    ap.add_argument("--gamepad-addr", default="tcp://localhost:5666", type=str, help="joyzmq gamepad publisher address to connect to for interactive teleop")
    ap.add_argument("--speed-scale", default=0.5, type=float, help="Scale the linvel speed command by this factor")
    ap.add_argument("--position-delta", default=False, action='store_true', help="Actions are joint position deltas from the last reference, as in loco_kyon --position_delta")
    ap.add_argument("--arms", default=False, action='store_true', help="The arms are present, held at homing by the env, as in loco_kyon --arms")
    ap.add_argument("--feet", default=False, action='store_true', help="Stand on the flat feet instead of the contact-sphere legs, as in loco_kyon --feet")

    ap.set_defaults(feature=True)
    args = vars(ap.parse_args())


    launchRun(  seedsNum=1,
                seedsOffset=args["seedsOffset"],
                runFunction=runFunction,
                maxProcs=1,
                launchFilePath=__file__,
                resumeFolder = None,
                args = args,
                debug_level = -10,
                start_adarl=False,
                pkgs_to_save=["adarl","adarl_envs"])
