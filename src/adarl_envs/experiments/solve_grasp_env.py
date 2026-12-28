#!/usr/bin/env python3  
from __future__ import annotations

def runFunction(seed, folderName, resumeModelFile, run_id, args):

    import copy
    import numpy as np
    import torch as th
    from rreal.algorithms.sac_helpers import sac_train, SAC_init_hparams
    from rreal.feature_extractors.mixed_feature_extractor import MixedFeatureExtractorInitArgs
    from rreal.feature_extractors.stack_vectors_feature_extractor import StackVectorsFeatureExtractorInitArgs
    from adarl_envs.experiments.grasp_builder import grasp_vecenv_builder, runner_builder
    from adarl_envs.env.grasp.drop_streams_augmentor import DropStreamsAugmentor
    import os
    import math

    debug_level = 1
    mode = args["mode"].lower()
    kyon_gripper_type = "revolute" # "revolute"/"parallel", see gripper_type in get_kyon_args
    dagana_teeth = True # the cylinders across the jaw tips, which only the revolute gripper has
    step_length_sec = 40/1024  # use multiples of 1/1024 to keep it representable in binary (so we can step precisely)
    max_steps_per_episode=200 #int(ep_duration_sec/step_length_sec)

    algo = args["algorithm"]                                
    if algo == "sac" or algo == "ppo":
        train_envs = 2048
    elif algo == "asac":
        train_envs = 2048
    elif algo == "sac_128env":
        train_envs = 128
    elif algo == "sac_small":
        train_envs = 8
    else:
        raise RuntimeError(f"Unexpected algo '{algo}'")
    if args["envs"] is not None:
        train_envs = args["envs"]
    
    if mode == "pybullet":
        env_device = th.device("cpu",0)
    elif mode == "mujoco":
        env_device = th.device("cpu",0)
    elif mode == "mjx":
        env_device = th.device("cuda",0)
    else:
        raise RuntimeError(f"Unknown mode '{mode}'")

    obs_cam = not args["no_obs_cam"]
    # Without the camera the policy observes the object: its position and orientation, or with this off its position only
    observe_object_orientation = False
    # Without the camera, observe the object position only while the head camera sees it, else the last seen one
    object_position_needs_view = True and not obs_cam
    use_depth_cam = True
    use_gray_cam = False
    # Grayscale is used anyway when depth is off (mirrors GraspVecEnv._camera_modalities). Each
    # enabled modality is a separate image observation, so the actor filter must list them all or
    # the latent extractor never sees them.
    cam_obs_keys = ((["base.camera"] if (use_gray_cam or not use_depth_cam) else []) +
                    (["base.depth"] if use_depth_cam else [])) if obs_cam else []
    # Fraction of the episodes whose depth is degraded into a ZED-X-Mini-like one, the others see it exact.
    stereo_degradation_ratio = 0.5
    # The latent extractor encodes the images as observed and reconstructs them unaltered: the grayscale
    # without the visual randomizations (privileged.camera_unaltered), the depth without the stereo
    # degradation and the depth scale (privileged.depth_unaltered).
    decode_unaltered_camera = "base.camera" in cam_obs_keys
    decode_unaltered_depth = "base.depth" in cam_obs_keys and stereo_degradation_ratio > 0
    use_rnd = True
    # The policy is told when to drop the object, and the grasp and drop rewards only count, each with its own q value,
    # with the flag off and on respectively, see DropStreamsAugmentor. "exclude_switch" leaves the transitions in which
    # the flag switches out of their critics, "edit_next_obs" keeps them, with the flag unchanged in the next
    # observation. None trains without the drop command.
    drop_streams = None
    if drop_streams is not None and algo not in ("sac", "sac_128env"):
        raise RuntimeError(f"drop_streams is only supported by sac, set it to None to use '{algo}'")
    drop = drop_streams is not None
    # One q value for each reward and one for the entropy, instead of a single one for their sum. drop_streams needs it.
    split_rewards = True
    if drop and not split_rewards:
        raise RuntimeError("drop_streams needs split_rewards")
    if split_rewards and algo not in ("sac", "sac_128env"):
        raise RuntimeError(f"split_rewards is only supported by sac, turn it off to use '{algo}'")

    eval_freq = 5
    r = 1.0
    n = 1.0
    v = 1.0 # visual randomization strength
    env_builder_args = {
        "reward_health_weight" :                0.0,
        "reward_joint_power_weight" :           0.0,
        "reward_joint_actacc_weight" :          0.0,
        "reward_joint_actdiff_weight" :         0.1,
        "reward_joint_torque_weight" :          0.001,
        # The controlled (left) arm's torque counts double the legs' and the gripper's
        "reward_joint_torque_joint_weights" :   {"default": 1.0,
                                                 **{("kyon", f"{jn}1") : 2.0 for jn in ["shoulder_yaw_", "shoulder_pitch_", "elbow_pitch_",
                                                                                        "wrist_pitch_", "wrist_yaw_"]}},
        "reward_joint_position_limit_weight" :  0.0,
        "reward_joint_position_weight" :        4.0,
        "reward_object_pose_weight" :           2.8,
        "reward_object_pose_gate" :             "lift", # the object pose only counts with the object lifted ("hand": in the gripper)
        "reward_object_pose_gate_distance" :    0.05, # scale of the "hand" gate
        "reward_gripper_pose_weight" :          1.0,
        "reward_gripper_close_weight" :         0.5, # close the gripper near the object
        "reward_gripper_grasp_weight" :         0.0, # close the gripper *on* the object (contact-gated)
        "reward_manipulator_ground_contact_weight" : 1.0, # penalty while a manipulator link touches the ground
        "reward_feet_ground_contact_weight" :   1.0, # the fraction of the feet touching the ground
        "reward_knee_ground_contact_weight" :   1.0, # penalty while a knee touches the ground
        "reward_self_collision_weight" :        1.0, # penalty while the robot touches itself
        "reward_object_lift_weight" :           0.25, # the object's center raised from rest, maxed at reward_object_lift_height
        "reward_object_lift_height" :           0.02,
        "reward_joint_stand_position_weight" :  1.0, # only in the blind episodes
        "reward_joint_stand_velocity_weight" :  1.0, # only in the blind episodes
        "reward_drop_contact_weight" :          1.0*drop, # with the drop flag on: penalty while the gripper touches the object
        "reward_drop_release_weight" :          1.0*drop, # with the drop flag on: the gripper away from the object, maxed at drop_release_distance
        "reward_height_position_weight" :       2.0,
        "reward_pitchnroll_weight" :            1.0,
        "reward_velocity_tracking_weight" :     0.0,
        "reward_yaw_vel_track_weight" :         0.0,
        "reward_feet_slip_weight" :             1.0, # penalty on the horizontal speed of the feet touching the ground
        "reward_safety_weight" :                0.0,
        "drop_command" :                        drop, # the policy is told when to drop the object
        "drop_gates_rewards" :                  not drop, # off: the augmentor selects the rewards that count
        "drop_start_probability" :              0.0, # the drop flag is on from the start
        "drop_rate_per_sec" :                   0.0135*drop, # the drop flag switches on, per second: in about 1 episode in 10 (7.8 s) away from the goal
        "drop_rate_at_goal_per_sec" :           1.0*drop, # the same, with the object within drop_goal_distance of its goal
        "drop_goal_distance" :                  0.05,
        "drop_release_distance" :               0.05,
        "reward_drop_object_xyvel_weight" :     1.0*drop, # with the drop flag on: penalty on the object's horizontal speed
        "drop_object_speed_scale" :             0.1,
        "gripper_close_distance" :              0.05,
        "neutral_body_height" : 0.45,
        "target_object_link" : ("cube","cube"),
        "observe_object_pose" : not obs_cam and observe_object_orientation,
        "observe_object_position" : not obs_cam and not observe_object_orientation,
        "object_position_history_length" : 3, # steps of the object position observed, only with observe_object_position
        "privileged_object_pos_in_goal_frame" : True, # the critic also gets the object position in the same frame as the goal
        "privileged_feet_state" :               True, # the critic also gets the feet's horizontal velocity and ground contact
        "object_position_needs_view" : object_position_needs_view,
        "observe_initial_object_pose" : False,
        "noise_action_delay_mustd_std" : (0.008, 0.005*n, 0.0025*n),
        "noise_action_mustd" : (0.0, 0.0),
        "observe_actor_safety_state" : False,
        "action_smoothing_halflife_sec" : 0.0,
        "control_mode" : "position_delta",
        # Half of get_kyon_args' per-step deltas on the arm (0.05) and legs (0.01), the gripper's unchanged
        **({"control_mode_position_delta_max" : {"default": 0.025,
                                                 ("kyon", "dagana_1_clamp_joint"): 0.05,
                                                 **{("kyon", f"{jn}{i}"): 0.005 for jn in ("hip_roll_", "hip_pitch_", "knee_pitch_")
                                                                                for i in range(1,5)}}}
           if args["robot"]=="kyon" else {}),
        "desired_foot_clearance" : 0.05,
        "enable_limits_safety" : True,
        "enable_posref_safety" : True,
        "enable_rendering" : obs_cam or object_position_needs_view, # the head camera's depth tells what it sees
        "enable_reference_filter" : True,
        "fail_on_safety" : False,
        "frame_stack_length" : 3,
        "goal_err_smoothing_halflife_sec" : 0.05,
        "goal_height_minmax" : [0.79,0.79],
        "goal_resampling_probability_per_sec" : 0.1,
        "goal_speed_minmax" : (0,1.0),
        "goal_yaw_minmax" : (-math.pi, math.pi),
        "goal_yaw_vel_zero_ratio" : 0.25,
        "goal_yaw_vel_minmax" : (-1.0, 1.0),
        # The revolute dagana's clamp has a small inertia: with 50 its explicit impedance damping is unstable (see
        # revolute_gripper_damping in grasp_builder's get_kyon_args)
        "held_joints_damping" : {"default" : 50.0}
                                | ({("kyon", f"dagana_{i}_clamp_joint") : 3.0 for i in (1,2)}
                                   if args["robot"]=="kyon" and kyon_gripper_type != "parallel" else {}),
        "held_joints_stiffness" : 500.0,
        "history_length_action_smoothed" : 0,
        "history_length_action_raw" : 1,
        "impulse_duration_minmax" : [0.01, 2.5],
        "impulse_mean_std" : [20.0,50.0],
        "impulse_probability_per_sec" : 0.0,
        "init_on_reset_ratio" : 0.7,
        "randomized_homing_body_position_minmax_xyz" : None, # keep the base at its homing spot
        "randomized_initial_joint_pose_range" : {"default" : 0.2,
                                                    **{("kyon",f"{jn}1") : 0.2 for jn in ["shoulder_yaw_", "shoulder_pitch_", "elbow_pitch_", "wrist_pitch_", "wrist_yaw_"]}},
        "just_health_reward" : False,
        "log_info_stats" : True,
        "longterm_states_decimation_time" : 0.0, # Averaging of the joint pose for the position reward
        "max_goal_height_pos_change_speed" : 0.1,
        "max_goal_height_speed" : 0.1,
        "step_max_good_air_duration" : 0.5,
        "max_steps_per_episode" : max_steps_per_episode,
        "merge_privileged" : False,
        "step_min_good_air_duration" : 0.1,
        "mode" : mode,
        "noise_abs_obs_angvel_ep_mustd_step_std" :      [0.0, 0.02*n,  0.1*n],
        "noise_abs_obs_gravity_ep_mustd_step_std" :     [0.0, 0.001*n, 0.01*n],
        "noise_abs_obs_joints_pve_ep_mustd_step_std" :  [0.0, 0.001*n, 0.1*n],
        "noise_abs_obs_linacc_ep_mustd_step_std" :      [0.0, 0.0,     0.0],
        "noise_abs_obs_linvel_ep_mustd_step_std" :      [0.0, 0.0,     0.0],
        "noise_abs_obs_posz_ep_mustd_step_std" :        [0.0, 0.0,     0.0],
        # Error of the observed object position, in meters, as from a camera-based estimate
        "noise_object_pos_ep_mustd_step_std" :          [0.0, 0.005*n, 0.003*n],
        "observe_full_robot_state" : False,
        "offset_envs_ep_starts" : False,
        "posref_safety_delta_check_dt" : 0.05 if args["robot"]=="kyon" else None, # as /xbot/hal/joint_safety/delta_check_dt in xbotcore_kyon_ros2.yaml
        "quiet" : False,
        "randomized_dof_armature_ratios" :       ("uniform", [0.7*r,1.3*r]),
        "randomized_dof_frictionloss_ratios":    ("uniform", [0.7*r,1.3*r]),
        "randomized_dof_damping_ratios":         ("uniform", [0.7*r,1.3*r]),
        "randomized_com_xyz_diff_distribution" : ("normal",([0.,0.,0.],[0.10*r,0.02*r,0.02*r])),
        "randomized_friction_slide_spin_roll_ratios" : ("uniform", ([0.8*r,0.8*r,0.8*r],[1.5*r,1.5*r,1.5*r])),
        "randomized_gains_damping_ratio_epstd"       : 0.2*r,
        "randomized_gains_stiffness_ratio_epstd"     : 0.2*r,
        "randomized_mass_ratios" : ("normal", (1.0, 0.1*r)),
        "randomized_object_mass_ratios" : ("uniform", [0.5*r,2.0*r]), # the cube is 0.1 kg nominal
        "randomized_object_scale_ratios" : ("uniform", [0.75*r,1.75*r]), # the cube is 4 cm nominal: 3 to 7 cm
        "randomized_object_face" : True, # a random face down, so that the observed object frame covers all its orientations
        "blind_episodes_ratio" : 0.05, #0.01*r if obs_cam else 0.0,
        "randomized_ground_tint" : ("uniform", [0.4*v,1.4*v]),
        "randomized_object_color" : ("uniform", [0.2*v,1.0*v]),
        "randomized_light_tilt_deg" : ("uniform", [-30.0*v,30.0*v]),
        "randomized_light_intensity" : ("uniform", [0.5*v,1.5*v]), # needs mujoco 3.17
        "randomized_light_ambient" : ("uniform", [0.5*v,2.0*v]), # needs mujoco 3.17
        "randomized_camera_pos_m" : ("uniform", [-0.001*v,0.001*v]),
        "randomized_camera_rot_deg" : ("uniform", [-1.0*v,1.0*v]),
        "image_brightness" : ("uniform", [-0.15*v,0.15*v]),
        "image_contrast" : ("uniform", [0.7*v,1.3*v]),
        "image_gamma" : ("uniform", [0.7*v,1.4*v]),
        "image_noise_std" : ("uniform", [0.0,0.02*v]),
        "randomized_depth_scale" : ("uniform", [1.0-0.004*v,1.0+0.004*v]), # +-3 mm at 0.75 m
        "observe_visual_randomizations" : False,
        "render_shadows" : False,
        "randomized_reference_filter_distribution" : ("uniform", (20.0, 50.0)),
        "record_video" : True,
        "randomization_recycle_init_pose" : True,
        "robot_model" : args["robot"],
        "saturate_jimp_posref_limits" : False,
        "split_rewards" : split_rewards,
        "stepLength_sec" : step_length_sec,
        "terminate_on_safety" : False,
        "terminate_on_crash" : True,
        "terminate_on_body_contact" : False,
        "th_device" : env_device,
        "ui_camera_resolution_hw" : [144,256],
        "use_contacts" : False,
        "verbose_infos" : False,
        "video_save_freq" : 0,
        "walltime_factor" : 1.0,
        "minimal_infos" : True,
        "playground_style_reward" : False,
        "extrinsics_only_privileged" : False,
        "posref_err_history_length" : 3,
        # Torsional friction (condim 4) between the gripper jaws and the cube. Geoms are named
        # <model>#<urdf collision name>, and the values must have the exact type of the geom's field.
        # The cube's contacts are also stiffer: with the default solref time constant (0.02s) the 0.1kg cube's
        # contacts are soft enough for the jaws to sink centimetres into it. 0.004s is still above 2 sim steps
        # (1/1024s each). The higher priority makes the cube's solref, and its friction, the ones used in all its contacts.
        "mjx_geom_overrides" : {
            geom : {"condim" : 4, "friction" : np.array([1.0, 0.03, 0.0001]), # sliding, torsional, rolling
                    **({"solref" : np.array([0.004, 1.0]), "priority" : 1} if geom == "cube#collision" else {})}
            for geom in ["cube#collision"]
                        + ([f"kyon#dagana_1_{part}_collision" for part in ("base_jaw", "claw_jaw")
                                                                             + (("base_tip", "claw_tip") if dagana_teeth and kyon_gripper_type == "revolute" else ())]
                           if args["robot"]=="kyon" else [])
        },
        "mjx_opt_preset" : "mujoco_default",
        # Overflow warnings not to print, as a bitwise or of mujoco_warp's OverflowType values, e.g. ITERATIONS
        # is 1<<9 and LS_ITERATIONS 1<<10. Do not import it here: mujoco must load after adarl sets MUJOCO_GL
        "mjx_warp_disabled_overflow_warnings" : 0,
        # Elliptic friction cone (mjCONE_ELLIPTIC) with friction stiffer than the normal force: the
        # pyramidal cone lets the held cube creep out of the gripper. These apply to every contact.
        "mjx_opt_override" : {"cone" : 1,
                            #   "impratio" : 10.0,
                            #   "ccd_iterations" : 50
                              },
        "robot_options" : {
            "spawn_legs" : True,
            "ctrl_legs" : True,
            # The observation camera attaches to the front-down ZED's left imager frame, which only
            # exists when the head cameras are part of the model.
            "spawn_zed_cameras" : True,
            "gripper_type" : kyon_gripper_type,
            "dagana_model" : "boxy_slim",
            "dagana_teeth" : dagana_teeth
        },
        "mjx_warp_nccdmax" : 20,
        "mjx_warp_njmax" : 600, # 150 overflowed with the table, and self collisions add more
        "mjx_warp_nconmax" : 60,
        "observe_camera" : obs_cam,
        "observe_impulses" : False,
        "observe_randomizations" : False,
        "use_depth_cam" : use_depth_cam,
        "use_gray_cam" : use_gray_cam,
        "camera_hide_robot" : False, # ablation: hide the robot from the observation camera
        # Crop the camera rendering to a square sized to this propotion of the original height
        # So if render size is 160x100: crop=1.0->100x100, crop=0.5->50x50, 1.25->125x100
        "obs_camera_crop" : 1.0,
        # Fraction of the episodes whose depth is degraded into a ZED-X-Mini-like one, for
        # sim-to-real transfer. 0 renders exact depth everywhere.
        "stereo_degradation_ratio" : stereo_degradation_ratio,
        # Depth nearer than this range is invalid (0), as the ZED's depth_minimum_distance makes it,
        # farther depth is kept at the maximum. The depth is observed normalized over the range.
        "depth_range_m" : (0.2, 0.7),
        # uint8 depth, 2 mm steps over depth_range_m: a quarter of the memory, which the replay buffer needs
        "obs_depth_uint8" : True,
        # The camera captures at this rate and its frames arrive late, as the real camera's do: each episode
        # draws a mean latency, each frame its own latency around it. The unaltered images show the same frame.
        "obs_camera_fps" : 60.0,
        "obs_camera_latency_mean_sec" : ("uniform", (0.01, 0.15)),
        "obs_camera_latency_std_sec" : 0.005,
        # With stereo_degradation_ratio > 0, also put the undegraded depth in the privileged observation
        # (privileged.depth_unaltered); base.depth stays degraded in the degraded episodes.
        "privileged_unaltered_depth" : decode_unaltered_depth,
        # Also put in the privileged observation the grayscale image without the visual randomizations
        # (privileged.camera_unaltered); base.camera stays randomized.
        "privileged_unaltered_camera" : decode_unaltered_camera,
        "safety_cooldown_halflife_sec" : 1.0,
        "gripper_ground_collision"  : True,
        "spawn_table" : False, # the object lies on the ground
        "object_spawn_area_minmax_xy" : ((0.35, -0.30), (0.80, 0.30)), # where the object spawns
        "goal_area_minmax_xy" : ((0.45, -0.15), (0.65, 0.15)), # where the object's goal is sampled
        "table_height" : ("uniform", (0.0, 0.0)), # the height of the surface the object rests on: the ground
    }
    video_eval_env_builder_args = copy.deepcopy(env_builder_args)
    video_eval_env_builder_args["enable_rendering"] = True
    video_eval_env_builder_args["verbose_infos"] = True
    video_eval_env_builder_args["minimal_infos"] = False
    video_eval_env_builder_args["video_save_freq"] = 1
    video_eval_env_builder_args["ui_camera_resolution_hw"] = (270,480)
    video_eval_env_builder_args["video_step_length_sec"] = step_length_sec
    video_eval_env_builder_args["ae_video_save_freq_ep"] = 1
    video_eval_env_builder_args["randomization_recycle_init_pose"] = False
    eval_conf_video_det = {
        "name" : "video_det",
        "deterministic" : True,
        "eval_freq_ep" : eval_freq*train_envs,
        "eval_eps" : 1,
        "env_builder_args" : video_eval_env_builder_args,
        "num_envs" : 1,
        "init_on_reset_ratio" : 1.0,
        "skip_first_eval" : False
    }
    eval_conf_video_stoch = {
        "name" : "video_stoch",
        "deterministic" : False,
        "eval_freq_ep" : eval_freq*train_envs,
        "eval_eps" : 1,
        "env_builder_args" : video_eval_env_builder_args,
        "num_envs" : 1,
        "init_on_reset_ratio" : 1.0,
        "skip_first_eval" : False
    }
    # video_norand_eval_env_builder_args = copy.deepcopy(env_builder_args)
    # video_norand_eval_env_builder_args["enable_rendering"] = True
    # video_norand_eval_env_builder_args["verbose_infos"] = True
    # video_norand_eval_env_builder_args["video_save_freq"] = 1
    # video_norand_eval_env_builder_args["initial_pose_randomization_range"] = 0.0
    # eval_conf_video_norand_det = {
    #     "name" : "video_norand_stoch",
    #     "deterministic" : False,
    #     "eval_freq_ep" : 10*train_envs,
    #     "eval_eps" : 1,
    #     "env_builder_args" : video_norand_eval_env_builder_args,
    #     "num_envs" : 1
    # }
    # run_1ms_env_builder_args = copy.deepcopy(env_builder_args)
    # run_1ms_env_builder_args["goal_speed_minmax"] = (1,1)
    # run_1ms_env_builder_args["enable_rendering"] = True
    # run_1ms_env_builder_args["verbose_infos"] = True
    # run_1ms_env_builder_args["video_save_freq"] = 1
    # run_1ms_env_builder_args["initial_pose_randomization_range"] = 0.0
    # eval_conf_run_1ms = {
    #     "name" : "run_1ms",
    #     "deterministic" : False,
    #     "eval_freq_ep" : 10*train_envs,
    #     "eval_eps" : 1,
    #     "env_builder_args" : run_1ms_env_builder_args,
    #     "num_envs" : 1
    # }
    # video_feasible_env_builder_args = copy.deepcopy(feasible_env_builder_args)
    # video_feasible_env_builder_args["enable_rendering"] = True
    # video_feasible_env_builder_args["video_save_freq"] = 1
    # video_feasible_env_builder_args["randomize_initial_pose"] = False
    # eval_conf_video_feasible = {
    #     "name" : "video_feasible",
    #     "deterministic" : True,
    #     "eval_freq_ep" : 10*train_envs,
    #     "eval_eps" : 1,
    #     "env_builder_args" : video_feasible_env_builder_args,
    #     "num_envs" : 1
    # }
    # video_feasible_jump_env_builder_args = copy.deepcopy(video_feasible_env_builder_args)
    # video_feasible_jump_env_builder_args["leg_min_jump"] = 0.2
    # eval_conf_video_jump_feasible = {
    #     "name" : "video_jump_feasible",
    #     "deterministic" : True,
    #     "eval_freq_ep" : 10*train_envs,
    #     "eval_eps" : 1,
    #     "env_builder_args" : video_feasible_jump_env_builder_args,
    #     "num_envs" : 1
    # }
    eval_configurations = [  
                            # eval_conf_video_det,
                            eval_conf_video_stoch,
                            # eval_conf_run_1ms,
                            # eval_conf_video_norand_det,
                            # #  eval_conf_feasible,
                            # #  eval_conf_video_feasible,
                            # #  eval_conf_video_jump_feasible
                        ]
    if algo.lower() in ["sac", "sac_128env"]:
        buffer_eps = args["buffer_eps"] if args["buffer_eps"] is not None else 8
        buffer_size = train_envs*buffer_eps*max_steps_per_episode
        sac_train(  seed,
                    folderName,
                    run_id,
                    args,
                    vec_env_builder = grasp_vecenv_builder,
                    env_builder_args = env_builder_args,
                    eval_configurations = eval_configurations,
                    hyperparams = SAC_init_hparams( 
                        actor_log_std_init = -2.0,
                        actor_mean_bounds_ratio = 0.9,
                        actor_observation_filter=["base.vec", "base.camera"],
                        batch_size=16384,
                        buffer_size=buffer_size,
                        critic_observation_filter=["privileged.vec"],
                        gamma=0.99,
                        grad_steps=80,
                        independent_entropy_q=split_rewards, # else the masked rewards would take their share of the entropy with them
                        learning_starts=max_steps_per_episode*max(train_envs*1, 100),
                        log_freq_vstep=max_steps_per_episode,
                        min_q_of_sum=split_rewards, # as pessimistic as a single q value for the sum of the rewards
                        model_th_device = "cuda",
                        parallel_envs=train_envs,
                        policy_arch=[256,256],
                        policy_lr=0.0003,
                        q_lr=0.001,
                        q_network_arch=[512,128],
                        reference_init_args =   {   "env_builder_args" : env_builder_args,"eval_configuration" : eval_configurations},
                        target_entropy_factor = -1.0,
                        target_tau = 0.005,
                        total_steps=300_000_000,
                        train_freq_vstep=5
                        ),
                    checkpoint_freq=10,
                    collector_device=env_device,
                    max_episode_duration=max_steps_per_episode,
                    validation_buffer_size=0,
                    validation_batch_size=0,
                    validation_holdout_ratio=0,
                    no_wandb=args["no_wandb"],
                    debug_level=debug_level,
                    actor_feature_extractor_name="MixedFeatureExtractor",
                    actor_fe_hparams = MixedFeatureExtractorInitArgs(   device=th.device("cuda"),
                                                                        vec_encoder_arch="identity",
                                                                        vec_encoding_size=None,
                                                                        combiner_arch="identity",
                                                                        encoding_size=None),
                    critic_feature_extractor_name="StackVectorsFeatureExtractor",
                    critic_fe_hparams = StackVectorsFeatureExtractorInitArgs(device=th.device("cuda")),
                    transition_augmentor_builder = ((lambda observation_space, action_space, reward_space:
                                                        DropStreamsAugmentor(observation_space, reward_space, drop_streams))
                                                    if drop else None),
                    use_rnd_exploration=use_rnd
                    )
    elif algo.lower() == "sac_small":
        sac_train(  seed,
                    folderName,
                    run_id,
                    args,
                    vec_env_builder = grasp_vecenv_builder,
                    env_builder_args = env_builder_args,
                    eval_configurations = eval_configurations,
                    hyperparams = SAC_init_hparams(  model_th_device = "cuda",
                                                    q_network_arch=[512,128],
                                                    q_lr=0.001,
                                                    policy_lr=0.0003,
                                                    policy_arch=[256,256],
                                                    gamma=0.99,
                                                    target_tau = 0.005,
                                                    batch_size=512,
                                                    buffer_size=300*1024,
                                                    total_steps=300_000_000,
                                                    train_freq_vstep=10,
                                                    grad_steps=40,
                                                    learning_starts=max_steps_per_episode*max(train_envs*1, 100),
                                                    parallel_envs=train_envs,
                                                    log_freq_vstep=max_steps_per_episode,
                                                    reference_init_args =   {   "env_builder_args" : env_builder_args,
                                                                                "eval_configuration" : eval_configurations},
                                                    target_entropy_factor = -0.5,
                                                    actor_log_std_init = -2.0
                                                    ),
                    checkpoint_freq=5,
                    collector_device=env_device,
                    max_episode_duration=max_steps_per_episode,
                    validation_buffer_size=0,
                    validation_batch_size=0,
                    validation_holdout_ratio=0,
                    no_wandb=args["no_wandb"],
                    debug_level=debug_level)                       
    elif algo.lower() == "ppo":
        from rreal.algorithms.ppo2 import ppo_train, PPO_init_hyperparams
        ppo_train(  seed=seed,
                    folderName=folderName,
                    run_id=run_id,
                    args=args,
                    env_builder=None,
                    vec_env_builder=grasp_vecenv_builder,
                    env_builder_args=env_builder_args,
                    agent_hyperparams=PPO_init_hyperparams(  minibatch_size=train_envs*24//4,
                                                        minibatch_num=4,
                                                        th_device=th.device("cuda"),
                                                        actor_network_arch=(512,256,64,64),
                                                        critic_network_arch=(512,256,64,64),
                                                        q_lr=None,
                                                        policy_lr=3e-4,
                                                        update_epochs=5,
                                                        total_steps=500_000_000,
                                                        num_envs=train_envs,
                                                        num_steps=24,
                                                        gamma=0.98,
                                                        loss_value_weight=1.0,
                                                        loss_entropy_coeff=1e-3,
                                                        log_freq_vstep=int(max_steps_per_episode/10),
                                                        epsilon_policy_ratio_clip=0.2,
                                                        epsilon_value_clip_epsilon=0.2,
                                                        gae_lambda=0.95,
                                                        max_grad_norm=1.0,
                                                        init_actor_logstd=-1.0,
                                                        actor_observation_filter=["base.vec"], #, "base.reward_weights"],
                                                        critic_observation_filter=["privileged.vec"], #, "base.reward_weights"],
                                                        actor_mean_bounds_ratio=0.8),
                    max_episode_duration=max_steps_per_episode,
                    validation_batch_size=0,
                    validation_buffer_size=0,
                    validation_holdout_ratio=0,
                    checkpoint_freq_vec_ep=10,
                    collector_device=env_device,
                    eval_configurations=eval_configurations,
                    debug_level=debug_level)
    elif algo.lower() == "asac":
        from lateral_rl.asac3_train import LatentExtractorInitArgs, asac3_train, SAC_RND_reward_hyperparams
        pretrain_collection_steps = max_steps_per_episode*train_envs*10
        pretrain_grad_steps = 10_000
        model_device=th.device("cuda")

        # Without the camera the latent extractor uses an "identity" state combiner/decombiner, which
        # requires latent_space_size == vec_encoding_size + img_encoding_size. Tying the two together
        # keeps that invariant instead of leaving two constants to be kept in sync by hand.
        if obs_cam:
            img_encoding_size = 64
            vec_encoding_size = 0
            latent_size = 204
            combiner = []
            decombiner = []
            latent_passthrough_keys = ("base.vec",)
            encoded_keys = cam_obs_keys
            unaltered_targets = (({"base.camera" : "privileged.camera_unaltered"} if decode_unaltered_camera else {}) |
                                 ({"base.depth" : "privileged.depth_unaltered"} if decode_unaltered_depth else {}))
            decoded_keys = [unaltered_targets.get(k, k) for k in cam_obs_keys]
            # The decoded images have to be in the extractor's observation space, which this filter
            # defines. Only the extractor reads them: the actor gets the latent.
            actor_observation_filter=["base.vec"]+cam_obs_keys+list(unaltered_targets.values())

            sac_train_freq_vstep = 5
            train_iterations = 10
            sac_grad_steps = 4
            le_grad_steps = 5
            buffer_size = 12*train_envs*max_steps_per_episode
        else:
            img_encoding_size = 0
            vec_encoding_size = 160
            latent_size = img_encoding_size + vec_encoding_size
            combiner = "identity"
            decombiner = "identity"
            latent_passthrough_keys = tuple()
            encoded_keys = None
            decoded_keys = None
            actor_observation_filter=["base.vec"]

            sac_train_freq_vstep = 5
            train_iterations = 1
            sac_grad_steps = 4
            le_grad_steps = 5
            buffer_size = 60*train_envs*max_steps_per_episode


        asac3_train(run_args = args,
                    allow_tf32_conv=True,
                    allow_tf32_matmul=False,
                    buffer_storage_torch_device="cuda",                            
                    check_infs_nans=False,
                    checkpointing_freq_ep=100,
                    collection_device=env_device,
                    model_th_device=model_device,
                    debug_level=debug_level,
                    env_builder_args = env_builder_args,
                    eval_configurations=eval_configurations,                           
                    eval_le_freq_ep=10,
                    max_episode_duration=max_steps_per_episode,
                    min_episode_duration=max_steps_per_episode,
                    parallel_envs=train_envs,
                    parallelize_experience_collection=True,
                    pretrained_model_file=resumeModelFile,
                    random_vsteps = max_steps_per_episode*5,
                    run_folder=folderName,
                    run_id = run_id,
                    seed=seed,
                    vec_runner_builder=runner_builder,
                    use_privileged_critic=True,
                    use_rnd_exploration=use_rnd,
                    buffer_min_residual_vram = 5*1024**3,
                    buffer_float32_storage_dtype = "float16", # halves the buffer, mostly depth images
                    train_iterations_per_collection=train_iterations,
                    le_args=LatentExtractorInitArgs(
                        always_deterministic=False,
                        arch_dyn_ensemble_size = 1,
                        arch_dynamics = [256,256],
                        arch_enable_dyn_conversion_adapter = False,
                        arch_enc_ensemble_size = 1,
                        arch_frame_stack_size=1,
                        arch_img_dec_ensemble_size = 1,
                        arch_img_dec_learn_background = False,
                        arch_img_decoder_backbone = "conv_smaller",
                        arch_img_encoder_backbone = "conv_smaller",
                        arch_img_encoding_size = img_encoding_size,
                        arch_latent_space_size = latent_size,
                        arch_optimizer="adamw",
                        arch_reward = [128],
                        arch_reward_ensemble_size=1,
                        arch_state_combiner = combiner,
                        arch_state_decombiner = decombiner,
                        arch_type = "dvae4_2",
                        arch_use_coord_conv=True,
                        arch_img_dec_use_coord_conv=True,
                        arch_vec_decoder=[256,256],
                        arch_vec_decoder_activation="identity",
                        arch_vec_decoder_ensemble_size=1,
                        arch_vec_encoder=[256,256],
                        arch_vec_encoder_ensemble_size=1,
                        arch_vec_encoding_size=vec_encoding_size,
                        batch_size = 128,
                        bestModelThreshold = None,
                        consistency_target = "self",
                        decoder_weight_decay_lambda=None,
                        direct_vec_into_latent = False,
                        dont_train_prediction_decoder=False,
                        dont_train_prediction_encoder=False,
                        dont_train_reconstruction_encoder=False,
                        fake_encoding_noise_std=0.0,
                        freeze_decoders=False,
                        freeze_dynamics=False,
                        freeze_encoders=False,
                        grad_steps = le_grad_steps,
                        internal_enc_dropout = 0.0,
                        latent_space_activation="identity",
                        loss_img_error_function="l2",
                        loss_latent_prediction_discount = 0.99,
                        loss_obs_prediction_discount    = 0.99,
                        loss_reward_prediction_discount = 0.99,
                        loss_weight_cycle_latent  = 1.0,
                        loss_weight_cycle_trg_rec   = 1.0,
                        loss_weight_cycle_src_rec = 0.0,
                        loss_weight_cons_cycle_dynamics=0.0,
                        loss_weight_consistency  = 0.0,
                        loss_weight_img = 1.0,
                        loss_weight_kld = 0.001,
                        loss_weight_latent_prediction = 0.0,
                        loss_weight_obs_prediction = 1.0,
                        loss_weight_reconstruction = 1.0,
                        loss_weight_reward = 0.1,
                        loss_weight_vec = 0.2,
                        loss_use_log=False,
                        lr = 0.0001,
                        lr_factor_decoder = 1.0,
                        no_resampling_on_dynamics=False,
                        policy_input_resampling=True,
                        pretrain_collection_steps = pretrain_collection_steps,
                        pretrain_grad_steps = pretrain_grad_steps,
                        reset_decoder=True,
                        reset_dynamics=False,
                        reset_encoder=True,
                        reset_obs_stats=True,
                        reset_on_retrain = False,
                        residual_dynamics=True,
                        retrain_period = -1,
                        reward_scaling = 10.0,
                        tau=1.0,
                        train_trajectories_length = 1,
                        traj_eval_batch_size = 1,
                        use_log_reward = False,
                        validation_batch_size = 256,
                        validation_buffer_size = max_steps_per_episode*10,
                        validation_ratio=0.02,
                        validation_set_disable = False,
                        weight_decay = 1e-6,
                        rnd_imbalance_estimator_learning_rate = 0.0005,
                        use_rnd_loss_scaler=False,
                        latent_passthrough_keys = latent_passthrough_keys,
                        passthrough_in_encoder = False,
                        encoded_keys = encoded_keys,
                        decoded_keys = decoded_keys),
                    sac_init_hparams=SAC_init_hparams(
                                        actor_log_std_init=-2.0,
                                        actor_mean_bounds_ratio = 0.9,
                                        actor_observation_filter=actor_observation_filter,
                                        alpha_initial_value=0.001,
                                        alpha_lr_factor=1.0,
                                        auto_entropy_temperature=True,
                                        batch_size=16384,
                                        buffer_size=buffer_size,
                                        critic_observation_filter=["privileged.vec"],
                                        gamma=0.99,
                                        grad_steps=sac_grad_steps,
                                        learning_starts=pretrain_collection_steps,
                                        log_freq_vstep=max_steps_per_episode,
                                        model_th_device=model_device,
                                        parallel_envs=train_envs,
                                        policy_arch=[256,256],
                                        policy_lr=0.001,
                                        policy_update_freq=2,
                                        q_lr=0.001,
                                        q_network_arch=[512,128],
                                        reference_init_args =   {   "env_builder_args" : env_builder_args,"eval_configuration" : eval_configurations},
                                        target_entropy_factor=-0.5,
                                        target_tau = 0.005,
                                        target_update_freq=1,
                                        total_steps=300_000_000,
                                        train_freq_vstep=sac_train_freq_vstep,
                                        rnd_hyperparams = SAC_RND_reward_hyperparams(use_actor_encoding=True) if use_rnd else None
                                        )
                    )
    else:       
        raise RuntimeError(f"Unknown algorithm '{algo}'")



if __name__ == "__main__":

    import argparse
    import multiprocessing
    from adarl.utils.session import launchRun

    ap = argparse.ArgumentParser()
    ap.add_argument("--seedsNum", default=1, type=int, help="Number of seeds to test with")
    ap.add_argument("--seedsOffset", default=0, type=int, help="Offset the used seeds by this amount")
    ap.add_argument("--maxProcs", default=int(multiprocessing.cpu_count()/2), type=int, help="Maximum number of parallel runs")
    ap.add_argument("--comment", required = True, type=str, help="Comment explaining what this run is about")
    ap.add_argument("--algorithm", default="sac", type=str, help="Algorithm to use ('sac'/'ppo')")
    ap.add_argument("--mode", default="mjx", type=str, help="Simulator to use ('mjx'/'pybullet')")
    ap.add_argument("--robot", default="kyon", type=str, help="Robot to be used ('centauro'/'franka')")
    ap.add_argument("--no-wandb", default=False, action='store_true', help="Disable Weight&Biases")
    ap.add_argument("--no-obs-cam", default=False, action='store_true', help="Do not use observation camera")
    ap.add_argument("--envs", default=None, type=int, help="Number of environments to use")
    ap.add_argument("--buffer-eps", default=None, type=int, help="Number of vectorized episodes to store in the SAC replay buffer (size = num_envs * buffer_eps * ep_len)")


    ap.set_defaults(feature=True)
    args = vars(ap.parse_args())

    
    launchRun(  seedsNum=args["seedsNum"],
                seedsOffset=args["seedsOffset"],
                runFunction=runFunction,
                maxProcs=args["maxProcs"],
                launchFilePath=__file__,
                resumeFolder = None,
                args = args,
                start_adarl=False,
                pkgs_to_save=["adarl","adarl_envs","rreal"])
