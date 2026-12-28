from __future__ import annotations

from adarl_envs.env.env_utils import joint_penalty_reward, norm_penalty, smoothclip_flattener
from adarl.adapters.BaseVecJointImpedanceAdapter import BaseVecJointImpedanceAdapter
from adarl.adapters.VecSimJointImpedanceAdapterWrapper import VecSimJointImpedanceAdapterWrapper
from adarl.adapters.BaseVecSimulationAdapter import BaseVecSimulationAdapter, ModelSpawnDef
from adarl.utils.utils import (LinkState, to_string_tensor, th_quat_rotate, th_quat_conj, vector_projection, isinstance_noimport,
                               quat_xyzw_between_vecs_py, masked_assign, quat_mul_xyzw, quat_angle_xyzw, ros_rpy_to_quaternion_xyzw_th,
                               average_two_quaternions, dataclass2dict, pure_yaw_quaternion_xyzw_th, distr_is_constant,
                               distr_to_tensor, distr_minmax, expand_default_dict)
from adarl.utils.dbg.dbg_checks import dbg_check_size, dbg_check, dbg_run
import adarl.utils.utils
from adarl.utils.vec_state_helper import ThBoxStateHelper, StateNoiseGenerator, unnormalize, normalize
from adarl.utils.spaces import ThBox
from adarl.utils.depth_sim import (INVALID_DEPTH, StereoDepthSimParams, stereo_depth_degradation,
                                   resize_depth_masked, stereo_camera_params,
                                   stereo_camera_hfov_degrees)
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Sequence, Literal, TypedDict, Any
from typing_extensions import override
import adarl.utils.dbg.ggLog as ggLog
import numpy as np
import torch as th
import math
import quaternion
from adarl_envs.env.RobotVecEnv import RobotVecEnv, JOINT_FILTERS, DistributionDefTh, DistributionDef, RobotVecEnvInitArgs, RobotAdapterData, is_full_simulation
from adarl.utils.tensor_trees import map_tensor_tree, space_from_tree
import adarl.utils.tensor_trees
import traceback
import pprint
import dataclasses
from pathlib import Path
from adarl_envs.env.env_utils import flattened_joint_penalty_reward
from adarl.utils.dbg.dbg_checks import dbg_check_finite
from adarl_envs.env.env_utils import double_bell_reward
from adarl_envs.env.grasp.red_cube_locator import locate_red_cube
from adarl.utils.base_utils import record_time, print_recorded_times, record_region_start, record_region_end, clear_recorded_times, trace_malloc_diffs

import os
disable_compile = bool(os.environ.get("DISABLE_ENV_TH_COMPILE", False))

def bell_reward(error : th.Tensor, zero_rew_dist : th.Tensor):
    """A bell-shaped reward function. It's 1 at error = 0, it reaches about zero (~0.0183) at error = zero_rew_dist

    Parameters
    ----------
    error : th.Tensor
        Error value
    zero_rew_dist : th.Tensor | float
        Error value at which the reward should start to settle around zero

    Returns
    -------
    th.Tensor
        Reward value
    """
    return th.exp(-(2*error/zero_rew_dist)**2)

def ramp_reward(error : th.Tensor, zero_rew_dist : th.Tensor):
    return 1-error/zero_rew_dist

@dataclass
class GrapVecEnvInitArgs():
    robot_init_args : RobotVecEnvInitArgs
    manipulator_tip_links : list[tuple[str,str]]
    manipulator_all_links : list[tuple[str,str]]
    reward_health_weight : float
    reward_joint_actacc_weight : float
    reward_joint_actdiff_weight : float
    reward_joint_position_limit_weight : float
    reward_joint_position_weight : float
    reward_joint_power_weight : float
    reward_joint_torque_weight : float
    reward_safety_weight : float
    reward_scale : float
    reward_object_pose_weight : float
    reward_gripper_pose_weight : float
    reward_height_position_weight : float
    reward_pitchnroll_weight : float
    reward_velocity_tracking_weight : float
    reward_yaw_vel_track_weight : float
    reward_feet_slip_weight : float
    target_object_link : tuple[str,str]
    table_height : DistributionDef
    feet_contact_links : list[tuple[str,str]]
    feet_bottom_links : list[tuple[str,str]]
    """ Links representing the contact point of the feet, should be on the bottom of the foot, it is used for position-related logic"""
    neutral_body_height : float
    max_reach_height : float
    use_depth_cam : bool
    observe_object_pose : bool = False
    """Observe the object position and orientation. Mutually exclusive with observe_object_position."""
    observe_object_position : bool = False
    """Observe the object position only, without its orientation (the privileged group keeps both), as the
    VIEWED_OBJECT_POS field: the true position, or the last seen one with object_position_needs_view.
    Mutually exclusive with observe_object_pose."""
    object_position_history_length : int = 1
    """Steps of the object position observe_object_position observes, the current one first: 1 gives only the current
    one. Each is relative to the main body at its own step, and keeps the noise it was observed with. After a reset
    all of them hold the first position."""
    privileged_object_pos_in_goal_frame : bool = False
    """Also put in the privileged observation the true object position in the goal's frame, the body's heading frame (see
    EpisodeGraspingConfiguration.goal_object_pose), as the OBJECT_POS_IN_GOAL_FRAME field. The object position the
    observations have otherwise is in the body frame, which tilts and moves up and down with the body."""
    privileged_feet_state : bool = False
    """Also put in the privileged observation each foot's horizontal velocity, along the axes of the body's heading
    frame, and whether it touches the ground: what the feet-slip reward is made of."""
    noise_object_pos_ep_mustd_step_std : tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Error added to the object position observe_object_pose and observe_object_position observe, in meters, as
    a camera-based estimate of it would have: each episode draws an offset per axis with the given mean and
    standard deviation, each step adds gaussian noise around it with the last standard deviation. Only the
    base group is affected, the privileged one keeps the true position."""
    object_position_needs_view : bool = False
    """Observe the object position only while the head camera sees the object, as a detector working on its images
    would give it: when the object is hidden or out of view, the observation keeps the body-relative position it was
    last seen at, as the robot would hold it without relying on odometry, and before the first sighting of the episode
    the middle of the manipulation area. Only the base
    group is affected, the privileged one keeps the true position. What the camera sees is judged on its exact depth
    render (see object_view_min_pixels), which is rendered for this even without observe_camera. Needs
    observe_object_position and a simulation adapter with get_camera_view_poses and depth rendering (MjxAdapter)."""
    object_view_min_pixels : int = 2
    """Pixels of the head camera render (at obs_camera_render_resolution) that must show the object for it to count as
    seen. A pixel shows the object when its ray hits the object's box and nothing in the render is nearer there by
    more than object_view_depth_tolerance_m."""
    object_view_depth_tolerance_m : float = 0.01
    """How much nearer than the object the render can be at one of its pixels before the pixel counts as hidden."""
    object_position_from_red_cube : bool = False
    """Observe the object position as red_cube_locator finds it in the head camera's RGB-D frame, taking the reddest
    object in view as the cube: when it finds none, the observation keeps the body-relative position last found, and
    before the first one of the episode the middle of the manipulation area, as with object_position_needs_view. Only
    the base group is affected. For a real kyon, whose adapter gets the head camera from a real camera
    (get_camera_info), with color and depth; needs observe_object_position and a single environment. The object pose
    everything else uses still follows object_pose_from_adapter: with it on (e.g. a simulation's through simpleposes),
    the locator's error against it is reported in the infos as located_obj_err."""
    observe_camera : bool = False
    use_gray_cam : bool = False
    """Observe a grayscale camera image. Grayscale is used anyway when use_depth_cam is not set;
    setting both stacks grayscale and depth as two separate image observations."""
    observe_initial_object_pose : bool = False
    allow_object_pose_placeholder : bool = False
    """Let observe_object_pose, observe_object_position and observe_initial_object_pose stay on with an adapter that cannot report
    the object pose (a real robot): the observation then carries the placeholder pose, the middle of the
    manipulation area. Off, such a configuration raises."""
    object_pose_from_adapter : bool = True
    """Take the object pose from the adapter (getLinksPose()). Off, for adapters that cannot report it: the
    object pose is the placeholder (see allow_object_pose_placeholder), and every object-derived reward is
    zeroed. The gripper pose comes from the adapter when it reports the robot's body pose (a simulation),
    from the robot's forward kinematics otherwise, or when this is off. Without the body pose, the object
    pose is requested relative to the robot's main body link."""
    link_velocities_from_adapter : bool = True
    """Take the object, gripper and feet velocities from the adapter (getLinksState()). Off, for adapters that
    cannot report them (a real robot): they are zero (see allow_link_velocity_placeholder), and the feet-slip
    reward is zeroed."""
    allow_link_velocity_placeholder : bool = False
    """Let observe_object_pose, whose observation includes the object velocity, stay on without
    link_velocities_from_adapter: the observation then carries zero velocities. Off, such a configuration raises."""
    obs_camera_model : str | None = None
    """Which real camera the observation camera stands for, as a name known to adarl.utils.depth_sim
    (e.g. "zedxmini4mm"). It sets the rendered field of view, and the sensor the stereo degradation
    imitates. None keeps a generic camera, and then stereo_degradation_ratio must be 0."""
    obs_camera_crop : float | None = None
    """Size of the centered window kept from the render, in units of the render's height, before
    resizing to the observation resolution.

    1.0 is the largest square the frame holds, so the observation is undistorted. Larger values
    widen it (the height is already exhausted), up to the frame's aspect ratio - 16/10 keeps the
    whole frame, squashed into the square observation exactly as None does. Anything beyond that is
    clamped to the frame, since a camera cannot be cropped into seeing more than it does.

    Cropping narrows the field of view, which makes a distant object cover more observation pixels.
    To transfer, the real images must be cropped to the same field of view."""
    obs_camera_fps : float | None = None
    """Frame rate of the observation camera. With it the camera behaves as a real one: it captures a frame
    every 1/fps seconds, at a phase of its own in each env, each frame arrives after a latency, and the
    images observed are the newest frame that has arrived instead of the current state.
    privileged_unaltered_camera and privileged_unaltered_depth show that same frame. With
    object_position_needs_view, also without observe_camera, the head camera's frames arrive the same way: the object
    is seen in the newest frame that has arrived, and its observed position is where it was relative to the body when
    that frame was captured. None observes the current state. Needs a simulation adapter with delays (MjxAdapter
    with the warp renderer)."""
    obs_camera_latency_mean_sec : DistributionDef = 0.0
    """Mean time from the capture of a frame to its arrival, sampled per episode. Needs obs_camera_fps."""
    obs_camera_latency_std_sec : float = 0.0
    """Standard deviation of the latency of each frame around its episode's obs_camera_latency_mean_sec.
    The latency is normally distributed and never less than zero. Needs obs_camera_fps."""
    stereo_degradation_ratio : float = 0.0
    """Fraction of the episodes whose depth is degraded to look like obs_camera_model's passive stereo
    output, for sim-to-real transfer; each env draws it again at every episode. 0 renders exact depth
    everywhere, 1 degrades every episode. Invalid pixels come out as 0, a value a real measurement can
    never take; the observation keeps that convention after the resize and the normalization."""
    depth_range_m : tuple[float,float] = (0.0, 1.0)
    """(min, max) metric depth of the depth observations, degraded or not, privileged_unaltered_depth
    included. Nearer depths become invalid (0), as the ZED SDK's depth_minimum_distance makes them; farther
    ones are kept at max, so far background reads as far and not as missing. A real camera's missing (NaN)
    and too close (-inf) measurements are invalid, its too far ones (+inf) max. It applies to a real camera's
    depth as well, so the range does not depend on the camera's settings. Applied after the stereo
    degradation, which sees the whole scene as the real matcher does. The observation is the depth
    normalized over this range, 0 for invalid pixels; (0, 1) gives the metric depth clamped at 1 m."""
    obs_depth_uint8 : bool = False
    """Observe the depth as uint8 instead of float32, quartering its memory: invalid pixels are 0, valid ones
    take the codes 1 to 255 spread linearly over depth_range_m, so (0.2, 0.7) has 2 mm steps. Needs
    use_depth_cam."""
    privileged_unaltered_depth : bool = False
    """Also observe the depth *without* the stereo degradation and randomized_depth_scale, in the privileged group only. The base
    observation keeps the degraded image, so what the actor sees is unchanged. Needs observe_camera,
    use_depth_cam and stereo_degradation_ratio > 0, since otherwise there is no alteration to keep apart from. It is
    rendered like privileged_unaltered_camera, and black in the blind episodes."""
    privileged_unaltered_camera : bool = False
    """Also observe the grayscale image without the visual randomizations and the image augmentations, in
    the privileged group only: the scene as it is with the nominal colors, light and camera pose. What is
    part of the physics, as the object's size, stays. It is black in the blind episodes. When the scene is
    randomized this takes a second render. Needs the grayscale image to be observed."""
    ignore_camera_fov_mismatch : bool = False
    """Only warn, instead of refusing to start, when a real camera's field of view differs from the
    simulated one. The resolution and the published modalities are still enforced."""
    randomized_object_mass_ratios : DistributionDef | None = None
    """Factor the target object's mass is multiplied by, sampled per episode. None keeps its nominal mass.
    It rides on the robot's model randomization (randomized_mass_ratios), with its own distribution, so
    that has to be enabled too. With observe_randomizations it is observed in the mass block, normalized
    over its own range, which needs the robot's masses to be randomized as well."""
    randomized_object_scale_ratios : DistributionDef | None = None
    """Factor the target object's size is scaled by, sampled per episode. The mass does not follow the size,
    it stays the one set by randomized_object_mass_ratios. One factor scales the object uniformly; with
    randomized_object_scale_uniform=False the distribution is over the x, y, z factors of the object's frame.
    None keeps its nominal size. It is applied through the model randomization (randomized_scale_links),
    so it needs a simulation adapter that supports link scaling."""
    randomized_object_scale_uniform : bool = True
    randomized_object_face : bool = False
    """Spawn the object with a random one of its six faces down, drawn uniformly per episode, on top of the
    random yaw. The object still starts resting flat on the surface, and with a non-uniform scale its spawn
    height and the rest height of the object lift follow the extent of the axis it stands on. Off, it
    always stands on its frame's -z face."""
    blind_episodes_ratio : float = 0.0
    """Fraction of the episodes in which the observed images are black, both grayscale and depth, and
    the object-derived rewards are zero, as the object cannot be seen. The privileged group observes
    which episodes are blind, so the critic can tell them apart. Needs observe_camera."""
    spawn_table : bool = True
    """Spawn the table the object lies on. Without it the object lies on the ground, so table_height should be ~0."""
    object_spawn_area_minmax_xy : tuple[tuple[float, float], tuple[float, float]] = ((0.45, -0.15), (0.65, 0.15))
    """The area the object spawns in, as ((x_min, y_min), (x_max, y_max)) in meters. Its middle is the placeholder
    object position (see allow_object_pose_placeholder)."""
    goal_area_minmax_xy : tuple[tuple[float, float], tuple[float, float]] = ((0.45, -0.15), (0.65, 0.15))
    """The area the object's goal position is sampled in, as ((x_min, y_min), (x_max, y_max)) in meters."""
    randomized_ground_tint : DistributionDef | None = None
    """Factors the r, g, b of the ground's material are multiplied by, each sampled on its own per episode."""
    randomized_object_color : DistributionDef | None = None
    """The r, g, b of the target object, each sampled on its own per episode."""
    randomized_light_tilt_deg : DistributionDef | None = None
    """Roll and pitch the light direction is rotated by, in degrees, each sampled on its own per episode."""
    randomized_light_intensity : DistributionDef | None = None
    """Factor the diffuse and specular color of the lights are multiplied by, sampled per episode."""
    randomized_light_ambient : DistributionDef | None = None
    """Factor the ambient color of the lights is multiplied by, sampled per episode."""
    randomized_light_per_channel : bool = False
    """Sample randomized_light_intensity and randomized_light_ambient on their own for r, g and b, tinting the
    light. Otherwise one factor is used for all the channels."""
    randomized_camera_pos_m : DistributionDef | None = None
    """Offset of the observation camera along x, y and z, in meters, each sampled on its own per episode."""
    randomized_camera_rot_deg : DistributionDef | None = None
    """Roll, pitch and yaw of the observation camera, in degrees, each sampled on its own per episode."""
    image_brightness : DistributionDef | None = None
    """Added to the grayscale image, which is in [0,1], sampled per episode."""
    image_contrast : DistributionDef | None = None
    """Factor the grayscale image is scaled by around 0.5, sampled per episode."""
    image_gamma : DistributionDef | None = None
    """Exponent the grayscale image is raised to, sampled per episode."""
    image_noise_std : DistributionDef | None = None
    """Standard deviation of the per-pixel gaussian noise on the grayscale image, sampled per episode. The
    noise itself is drawn at every step."""
    randomized_depth_scale : DistributionDef | None = None
    """Factor the measured depth is multiplied by, sampled per episode: a calibration error of the stereo
    camera's focal length or baseline, which scales every depth alike. 1.004 is 3 mm at 0.75 m. It is applied
    before the stereo degradation and depth_range_m, so both range gates work on the scaled depth. Needs use_depth_cam."""
    observe_visual_randomizations : bool = False
    """Observe the sampled visual randomizations above, in the privileged group. They have their own state,
    observe_randomizations is about the physical ones. Constant distributions are not randomized and are not
    part of the state, a real robot ignores them all. All of them need observe_camera, the appearance
    ones the warp renderer."""
    camera_hide_robot : bool = False
    """Hide the robot from the observation camera, so that it cannot occlude the object. The arm
    pose is still observable through proprioception. Only affects the observation camera: the UI
    camera keeps seeing the robot, so the recorded videos stay interpretable."""
    gripper_joints : tuple[tuple[str,str],...] = ()
    """Agent-controlled gripper/clamp joints, used by the gripper-closing rewards. Leave empty to
    disable them."""
    reward_gripper_close_weight : float = 0.0
    """Reward for closing the gripper while it is near the object (smoothly gated on the
    object-gripper distance). 0.0 disables it."""
    reward_gripper_grasp_weight : float = 0.0
    """Reward for closing the gripper while it is touching the object (gated on gripper-object
    contact). 0.0 disables it. Differently from reward_gripper_close_weight this does not reward
    closing next to the object, and it does not drop when the object blocks the claw."""
    reward_object_lift_weight : float = 0.0
    """Reward for the object being lifted: how much higher its center is than when it rests upright on the
    surface it lies on (the table, or the ground without one), over reward_object_lift_height and capped
    at 1. 0.0 disables it."""
    reward_object_lift_height : float = 0.02
    """Lift, in meters, at which reward_object_lift_weight reaches its maximum."""
    reward_manipulator_ground_contact_weight : float = 0.0
    """Penalty for any of the manipulator links (manipulator_all_links) touching the ground, or the table with
    spawn_table: -1 while at least one does, 0 otherwise. 0.0 disables it. Needs gripper_ground_collision, without
    which the links pass through the ground and the table and never touch them."""
    reward_joint_torque_joint_weights : float | dict[tuple[str,str] | str, float] | None = None
    """Per-joint weights of the joint torque penalty (reward_joint_torque_weight), each multiplying its joint's
    squared torque, keyed by (model, joint) with a "default" for the others, or one weight for all. None weights every
    joint 1."""
    reward_feet_ground_contact_weight : float = 0.0
    """Reward for the feet (feet_contact_links) touching the ground: the fraction of them that do, so 1 with
    all of them down. 0.0 disables it."""
    knee_contact_links : list[tuple[str,str]] = dataclasses.field(default_factory=list)
    """Links whose contact with the ground reward_knee_ground_contact_weight penalizes. They must collide
    with the ground (see enable_link_collisions), or they never touch it."""
    reward_knee_ground_contact_weight : float = 0.0
    """Penalty for any of knee_contact_links touching the ground: -1 while at least one does, 0 otherwise.
    0.0 disables it."""
    self_collision : bool = False
    """The robot's links collide with each other (BaseVecSimulationAdapter.set_self_collisions), except each link
    with its parent and self_collision_excluded_pairs. Only with simulation adapters: with the others the robot is
    never seen touching itself."""
    self_collision_excluded_pairs : list[tuple[tuple[str,str],tuple[str,str]]] = dataclasses.field(default_factory=list)
    """Pairs of robot links that never collide, e.g. links whose collision geometries overlap in any pose."""
    reward_self_collision_weight : float = 0.0
    """Penalty for the robot touching itself: -1 while any two of its links touch, 0 otherwise. 0.0 disables it.
    Needs self_collision."""
    reward_joint_stand_position_weight : float = 0.0
    """Reward for the controlled joints being at their homing position, only in the blind episodes (see
    blind_episodes_ratio): without seeing the object, the arm should stay at home. It is exp(-m/0.05), with m
    the mean distance of the normalized joint positions from homing, so 1 at homing."""
    reward_joint_stand_velocity_weight : float = 0.0
    """Penalty on the velocity of the controlled joints, as LocomotionVecEnv's, only in the blind episodes."""
    gripper_close_distance : float = 0.025
    """Distance scale, in meters, of the smooth gate used by reward_gripper_close_weight."""
    reward_object_pose_gate : Literal["hand", "lift"] | None = "hand"
    """Gate applied to the object pose reward, so that it does not count for an object left in place. The goal
    follows the body (see EpisodeGraspingConfiguration.goal_object_pose), so without it moving the body would
    bring the goal onto the object.
    "hand": a smooth gate on the object-gripper distance, with scale reward_object_pose_gate_distance.
    "lift": the object's lift (see reward_object_lift_weight) over reward_object_lift_height, capped at 1. The
    lowest goals are then raised by reward_object_lift_height, so that they can be reached with the gate open.
    None disables the gate."""
    reward_object_pose_gate_distance : float = 0.05
    """Distance scale, in meters, of the "hand" reward_object_pose_gate."""
    drop_command : bool = False
    """The policy can be told to drop the object: a drop flag, observed by the actor and by the critic, switches on
    during the episodes (see drop_start_probability, drop_rate_per_sec and drop_rate_at_goal_per_sec, or set_drop) and
    stays on until the episode ends. While it is on, the object rewards (object pose, gripper pose, gripper close,
    gripper grasp, object lift) are held at their maximum, as when holding the object at its goal, so that being told to
    drop it costs nothing and the policy has no reason to avoid it (drop_rate_at_goal_per_sec makes it depend on the
    object position), and the drop rewards (reward_drop_*) count; see drop_gates_rewards to disable this. Off, the flag
    is not observed, and the drop rates and rewards must be zero."""
    drop_gates_rewards : bool = True
    """Whether the drop flag changes the object and drop rewards as drop_command describes. Off, all of them are always
    computed as they are, whatever the flag, and choosing which ones count is left to the training (see
    DropStreamsAugmentor)."""
    split_rewards : bool = False
    """Give each enabled reward separately, as a reward vector labelled with their names, instead of their sum."""
    drop_start_probability : float = 0.0
    """Probability that the drop flag is already on when an episode starts."""
    drop_rate_per_sec : float = 0.0
    """Rate, per second, at which the drop flag switches on during an episode: at each step it does with probability
    1-exp(-rate*step length). drop_rate_at_goal_per_sec replaces it while the object is near its goal."""
    drop_rate_at_goal_per_sec : float = 0.0
    """The drop_rate_per_sec while the object is within drop_goal_distance of its goal."""
    drop_goal_distance : float = 0.05
    """Object-goal distance, in meters, within which drop_rate_at_goal_per_sec applies."""
    success_goal_distance : float = 0.05
    """Object-goal distance, in meters, within which the object counts as being at its goal. The success info is 1
    while it is there with the drop flag off, and while it lies on its surface (see on_ground_max_lift) with the flag
    on. The ep_goal_reached info is 1 once ep_min_obj2goal_dist gets below this distance, whatever the flag."""
    held_max_hand_distance : float = 0.06
    """Object-gripper distance, in meters, within which a lifted object counts as held. An episode that starts without
    reinitializing the robot (see init_on_reset_ratio) leaves a held object in the gripper, and only gets a new goal."""
    on_ground_max_lift : float = 0.01
    """Lift, in meters (see reward_object_lift_weight), up to which the object counts as lying on its surface: the
    drop_correct info is 1 while it does with the drop flag on, and while it does not with the flag off. Without
    drop_command the flag counts as off."""
    reward_drop_contact_weight : float = 0.0
    """Penalty, while the drop flag is on, for the gripper touching the object: -1 while any gripper link does."""
    reward_drop_release_weight : float = 0.0
    """Reward, while the drop flag is on, for the gripper being away from the object: the object-gripper distance over
    drop_release_distance, capped at 1."""
    drop_release_distance : float = 0.05
    """Object-gripper distance, in meters, at which reward_drop_release_weight reaches its maximum."""
    reward_drop_object_xyvel_weight : float = 0.0
    """Penalty, while the drop flag is on, on the object's horizontal speed: -tanh(speed/drop_object_speed_scale), with
    the speed from the object's world position over the last step."""
    drop_object_speed_scale : float = 0.1
    """Speed, in m/s, at which the reward_drop_object_xyvel_weight penalty reaches tanh(1) (0.76) of its maximum."""
    gripper_closes_at_lower_limit : bool = True
    """Whether the gripper joints are closed at their lower control limit (and open at the upper
    one). Set to False for grippers with the opposite convention."""
    gripper_link_transforms : (list[tuple[float,float,float,float,float,float,float]]
                               | list[list[tuple[float,float,float,float,float,float,float]]] | None) = None
    """Per gripper-link transforms that define the gripper's points.

    Either one transform per entry in ``gripper_links``, or a list of K transforms per entry (the
    same K for all of them). Each is expressed in the corresponding gripper link frame as
    ``(x, y, z, qx, qy, qz, qw)``. Gripper point k is the average over the links of each link's
    k-th transformed position, so it can be placed e.g. in the middle of the fingertips instead of
    at the link origins reported by the robot description.

    The gripper position is the average of the K points. The distance of the object from the
    gripper (obj2hand) is measured from the points: from the point itself with one, from the
    segment between them with two, from the polyline through them with more. So with a segment
    the object is equally well placed anywhere along it.
    If ``None``, an identity transform is used for every gripper link.
    """
    obs_camera_resolution : int = 64
    obs_camera_render_resolution : int = 64
    gripper_ground_collision : bool = True
    """The manipulator links (manipulator_all_links) collide with the ground, and with the table with spawn_table.
    Off, they pass through both."""


@dataclass
class GraspAdapterData:
    """Raw per-step data read from the adapter by GraspVecEnv, wrapping the RobotVecEnv data."""
    robot_data : RobotAdapterData
    current_object_pose : th.Tensor
    current_gripper_poses : th.Tensor
    current_object_linvel_angvel : th.Tensor
    current_gripper_linvel_angvel : th.Tensor
    current_feetbottom_linvel_angvel : th.Tensor
    feet_touching_ground : th.Tensor
    gripper_touching_object : th.Tensor
    manipulator_touching_ground : th.Tensor
    """One column per manipulator link, ordered as manipulator_all_links."""
    knees_touching_ground : th.Tensor
    """One column per knee link, ordered as knee_contact_links, or a single zero column without any."""
    self_touching : th.Tensor
    """(vec_size, 1): whether the robot touches itself, always 0 without self_collision."""
    obs_gray_image : th.Tensor | None
    obs_depth_image : th.Tensor | None
    obs_unaltered_depth_image : th.Tensor | None
    """The depth before the stereo degradation, processed like obs_depth_image. Only produced when
    privileged_unaltered_depth is set."""
    obs_unaltered_gray_image : th.Tensor | None
    """The grayscale image without visual randomizations. Only produced when privileged_unaltered_camera is set."""
    object_view_pixels : th.Tensor | None
    """Pixels of the head camera render that show the object, shape (vec,). Only produced with object_position_needs_view,
    or with object_position_from_red_cube, as the pixels the cube was located from (zero when it was not found)."""
    located_object_pos : th.Tensor | None = None
    """The object position relative to the main body as red_cube_locator finds it, shape (vec, 3), zero when it is not
    found. Only produced with object_position_from_red_cube."""
    delayed_object_pos : th.Tensor | None = None
    """The object position relative to the main body when the head camera frame object_view_pixels is counted on was
    captured, shape (vec, 3). Only produced with object_position_needs_view and obs_camera_fps."""

KYON_HEAD_CAMERA_FRAME = "zed_front_down_left_camera_frame"
"""The front-down ZED X Mini's left imager frame, where kyon's head camera is. Attached to the pelvis by fixed joints."""

def _camera_hfov_deg(camera_model : str | None) -> float:
    """Horizontal field of view of the observation camera: the real camera's, or a generic 70 deg."""
    return 70.0 if camera_model is None else stereo_camera_hfov_degrees(camera_model)


def _fov_deg(full_hfov_deg : float, extent_px : int, render_width_px : int) -> float:
    """Field of view spanned by extent_px pixels of a render render_width_px wide, in degrees.

    One focal length serves both axes, so each side of a window gets its own field of view.
    """
    return math.degrees(2*math.atan(math.tan(math.radians(full_hfov_deg)/2)*extent_px/render_width_px))


class GraspVecEnv(RobotVecEnv):
    STATE_GRASPING = "grasp"
    STATE_GRASPING_OBS = "grasp_obs"
    STATE_VIEWED_OBJECT = "viewed_object"
    STATE_GRASPING_VELOCITIES = "grasp_velocities"
    STATE_FEET = "feet"
    STATE_GRIPPER = "gripper"
    STATE_KNEES = "knees"
    STATE_SELF_COLLISION = "self_collision"
    STATE_GRIPPER_POINTS = "gripper_points"
    STATE_OBJECT_LIFT = "object_lift"
    STATE_CAMERA = "camera"
    STATE_DEPTH = "depth"
    STATE_DEPTH_UNALTERED = "depth_unaltered"
    STATE_CAMERA_UNALTERED = "camera_unaltered"
    STATE_BLIND = "blind"
    STATE_DROP = "drop"
    STATE_VISUAL_RANDOMIZATIONS = "visual_randomizations"

    SCENE_VISUAL_RANDOMIZATIONS = ("ground_tint","object_color","light_tilt_deg","light_intensity","light_ambient",
                                   "camera_pos_m","camera_rot_deg")
    """The visual randomizations that change what gets rendered, the others alter the rendered image."""

    CAMERA_ONLY_ARGS = ("obs_camera_fps", "obs_camera_latency_mean_sec", "obs_camera_latency_std_sec",
                        "privileged_unaltered_depth", "privileged_unaltered_camera", "blind_episodes_ratio",
                        "randomized_ground_tint", "randomized_object_color", "randomized_light_tilt_deg",
                        "randomized_light_intensity", "randomized_light_ambient", "randomized_camera_pos_m",
                        "randomized_camera_rot_deg", "image_brightness", "image_contrast", "image_gamma",
                        "image_noise_std", "randomized_depth_scale")
    """The GrapVecEnvInitArgs fields that only act on the camera images, ignored without observe_camera, except the
    CAMERA_TIMING_ARGS with object_position_needs_view."""

    CAMERA_TIMING_ARGS = ("obs_camera_fps", "obs_camera_latency_mean_sec", "obs_camera_latency_std_sec")
    """The CAMERA_ONLY_ARGS that also act on the object position object_position_needs_view observes, which is seen in
    the same frames."""

    HEAD_CAMERA_DELAY = "head_camera"
    """The adapter's delay stream of the head camera's frames, and of the object position seen in them."""

    @property
    def _object_pose_from_adapter(self) -> bool:
        """Whether the object pose comes from the adapter (see GrapVecEnvInitArgs.object_pose_from_adapter)."""
        return self._grasping_conf.grasping_init_args.object_pose_from_adapter

    @property
    def _link_velocities_from_adapter(self) -> bool:
        """Whether the object, gripper and feet velocities come from the adapter
        (see GrapVecEnvInitArgs.link_velocities_from_adapter)."""
        return self._grasping_conf.grasping_init_args.link_velocities_from_adapter

    @dataclass
    class GraspingConfiguration:
        obs_camera_render_resolution_hw : tuple[int,int]
        obs_camera_resolution_hw : tuple[int,int]
        ui_camera_resolution_hw : tuple[int,int]
        init_obj_area_minmax_xy : th.Tensor
        goal_obj_area_minmax_xy : th.Tensor
        table_link : tuple[str,str]
        use_head_cam_as_ui_camera : bool
        use_external_head_camera : bool
        split_rewards : bool
        gripper_link_transforms : th.Tensor
        """Shape (gripper links, points, 7), see GrapVecEnvInitArgs.gripper_link_transforms."""
        show_gripper_marker : bool
        show_goal_marker : bool
        grasping_init_args : GrapVecEnvInitArgs
        table_height : DistributionDefTh
        use_depth_cam : bool
        use_gray_cam : bool
        obs_camera_crop : float | None
        obs_camera_model : str | None
        depth_stereo_sim : StereoDepthSimParams | None
        """Resolved from GrapVecEnvInitArgs' obs_camera_model when stereo_degradation_ratio > 0."""
        privileged_unaltered_depth : bool

    @dataclass
    class SubRewards:
        health : th.Tensor
        joint_actacc : th.Tensor
        joint_actdiff : th.Tensor
        joint_power : th.Tensor
        joint_torque : th.Tensor
        joint_position : th.Tensor
        joint_position_limit : th.Tensor
        safety_triggered : th.Tensor
        object_pose : th.Tensor
        gripper_pose : th.Tensor
        height_position : th.Tensor
        pitchnroll : th.Tensor
        velocity_tracking : th.Tensor
        yaw_vel_track : th.Tensor
        feet_slip : th.Tensor
        gripper_close : th.Tensor
        gripper_grasp : th.Tensor
        manipulator_ground_contact : th.Tensor
        feet_ground_contact : th.Tensor
        knee_ground_contact : th.Tensor
        self_collision : th.Tensor
        object_lift : th.Tensor
        joint_stand_position : th.Tensor
        joint_stand_velocity : th.Tensor
        drop_contact : th.Tensor
        drop_release : th.Tensor
        drop_object_xyvel : th.Tensor


    @dataclass
    class VisualRandomization:
        """One group of quantities inside the visual randomization state, which holds deviations from nominal."""
        labels : list[str]
        distribution : DistributionDefTh
        nominal : th.Tensor
        half_width : th.Tensor
        start : int

    @dataclass
    class EpisodeGraspingConfiguration:
        initial_object_pose : th.Tensor
        goal_object_pose : th.Tensor
        """The goal in the body's heading frame: x and y relative to the body's horizontal position and
        heading (the frame levelled with gravity), z as the absolute height. It follows the body, so
        no absolute localization is needed to reach it."""
        table_height : th.Tensor
        object_rest_half_height : th.Tensor
        """Half the object's extent along the world z as spawned, resting on the face it was spawned on."""
        blind : th.Tensor
        """1 in the blind episodes, 0 in the others, see blind_episodes_ratio."""
        depth_degraded : th.Tensor
        """1 in the episodes whose depth is degraded, 0 in the others, see stereo_degradation_ratio."""
        drop : th.Tensor
        """1 while the policy is told to drop the object, 0 otherwise, see drop_command."""

    GRASPING_POSES = IntEnum(       "GRASPING_POSES", [
                                    "GOAL_POSE",
                                    "OBJECT_POSE",
                                    "ABS_OBJECT_POSE",
                                    "GRIPPER_POSE",
                                    "INITIAL_OBJ_POSE"
                                    ], start=0)
    # The observed part of the grasping poses. Orientations are given as the x and y axes of the frame,
    # which unlike a quaternion are unique and continuous. The goal's orientation is not observed, and its
    # position is observed in the heading frame (see EpisodeGraspingConfiguration.goal_object_pose).
    GRASPING_OBS = IntEnum(         "GRASPING_OBS", [
                                    "GOAL_POS",
                                    "OBJECT_POS",
                                    "OBJECT_ROT_X",
                                    "OBJECT_ROT_Y",
                                    "INITIAL_OBJ_POS",
                                    "INITIAL_OBJ_ROT_X",
                                    "INITIAL_OBJ_ROT_Y",
                                    "GRIPPER_POS",
                                    "GRIPPER_ROT_X",
                                    "GRIPPER_ROT_Y",
                                    "VIEWED_OBJECT_POS", # the object position observe_object_position observes: as last seen by the head camera with object_position_needs_view, else the true one
                                    "OBJECT_POS_IN_GOAL_FRAME" # see privileged_object_pos_in_goal_frame
                                    ], start=0)
    # VIEWED_OBJECT_POS with its history, observed instead of it with object_position_history_length > 1: the history
    # length is the same for a whole substate, and the rest of GRASPING_OBS has none.
    VIEWED_OBJECT = IntEnum("VIEWED_OBJECT", ["POS"], start=0)
    GRASPING_VELOCITIES = IntEnum(  "GRASPING_VELOCITIES", [
                                    "OBJECT_LINVEL",
                                    "OBJECT_ANGVEL",
                                    "GRIPPER_LINVEL",
                                    "GRIPPER_ANGVEL"
                                    ], start=0)
    FEET = IntEnum("FEET", [        "FEET_VEL_X",
                                    "FEET_VEL_Y",
                                    "FEET_ON_GROUND"], start=0)

    GRIPPER = IntEnum("GRIPPER", [  "OBJECT_CONTACT",
                                    "GROUND_CONTACT"], start=0)

    KNEES = IntEnum("KNEES", [      "GROUND_CONTACT"], start=0)

    SELF_COLLISION = IntEnum("SELF_COLLISION", ["CONTACT"], start=0)

    BLIND = IntEnum("BLIND", [      "BLIND"], start=0)

    DROP = IntEnum("DROP", [        "DROP"], start=0)

    OBJECT_LIFT = IntEnum("OBJECT_LIFT", ["LIFT"], start=0)

    CAMERA_FIELDS = IntEnum("CAMERA_FIELDS",   ["IMAGE"], start=0)


    def __init__(self,  grasp_init_args : GrapVecEnvInitArgs):
        if not grasp_init_args.observe_camera:
            # Without images these have nothing to act on: back to their defaults, so that the same
            # arguments work with and without the camera.
            camera_only_args = [name for name in self.CAMERA_ONLY_ARGS
                                if not (grasp_init_args.object_position_needs_view and name in self.CAMERA_TIMING_ARGS)]
            camera_only_defaults = {f.name: f.default for f in dataclasses.fields(GrapVecEnvInitArgs)
                                    if f.name in camera_only_args}
            ignored = {k: v for k, v in camera_only_defaults.items() if getattr(grasp_init_args, k) != v}
            if ignored:
                ggLog.warn(f"observe_camera is off, ignoring the camera-only arguments "
                           f"{', '.join(f'{k}={getattr(grasp_init_args, k)}' for k in ignored)}")
                grasp_init_args = dataclasses.replace(grasp_init_args, **ignored)
        robot_init_args = grasp_init_args.robot_init_args
        adapter = robot_init_args.adapter
        num_envs = adapter.vec_size()
        th_device = robot_init_args.th_device
        self._th_device = th_device
        self._obs_dtype = th.float32
        self._all_vecs = th.ones((num_envs,), device=th_device, dtype=th.bool)
        self._no_vecs = th.zeros((num_envs,), device=th_device, dtype=th.bool)
        self._unit_3d_vector = self._thtens([1.0, 0.0, 0.0])
        self._unit_quaternion = self._thtens([0.0, 0.0, 0.0, 1.0])
        self._zero = self._thtens([0.0])
        # ITU-R 601 luma weights, folded with the uint8->[0,1] scale; precomputed once (avoids per-step H2D)
        self._rgb_to_gray_w = self._thtens([0.299, 0.587, 0.114])
        self._head_camera_name = "head_camera"
        self._grasp_ui_camera_name = "ui_camera"
        self._cube_base_size = 0.04
        # The rotations putting each axis of the object's frame up (see randomized_object_face), as +z, -z,
        # +x, -x, +y, -y, and the index of that axis
        s = math.sqrt(0.5)
        self._object_face_quats_xyzw = self._thtens([[ 0.0, 0.0, 0.0, 1.0],
                                                     [ 1.0, 0.0, 0.0, 0.0],
                                                     [ 0.0,  -s, 0.0,   s],
                                                     [ 0.0,   s, 0.0,   s],
                                                     [   s, 0.0, 0.0,   s],
                                                     [  -s, 0.0, 0.0,   s]])
        self._object_face_up_axis = th.tensor([2, 2, 0, 0, 1, 1], device=th_device, dtype=th.long)
        manipulation_area_minmax_xy = [list(xy) for xy in grasp_init_args.object_spawn_area_minmax_xy]

        self._obj_pose_placeholder = ((manipulation_area_minmax_xy[0][0]+manipulation_area_minmax_xy[1][0])/2,
                                   (manipulation_area_minmax_xy[0][1]+manipulation_area_minmax_xy[1][1])/2,
                                   0.0,   
                                   0.0, 0.0, 0.0, 1.0)

        num_gripper_links = len(grasp_init_args.manipulator_tip_links)
        if grasp_init_args.gripper_link_transforms is None:
            gripper_link_transforms = th.zeros((num_gripper_links, 1, 7), device=th_device, dtype=th.float32)
            gripper_link_transforms[:, :, 6] = 1.0 # identity quaternion (qw = 1)
        else:
            gripper_link_transforms = self._thtens(grasp_init_args.gripper_link_transforms)
            if gripper_link_transforms.dim() == 2:
                gripper_link_transforms = gripper_link_transforms.unsqueeze(1) # one point per link
            if (gripper_link_transforms.dim() != 3 or gripper_link_transforms.shape[0] != num_gripper_links
                or gripper_link_transforms.shape[1] < 1 or gripper_link_transforms.shape[2] != 7):
                raise ValueError(f"gripper_link_transforms must have shape ({num_gripper_links}, 7) or "
                                 f"({num_gripper_links}, K, 7) (one or K (x,y,z,qx,qy,qz,qw) transforms per "
                                 f"gripper link), got {tuple(th.as_tensor(grasp_init_args.gripper_link_transforms).shape)}")
        obs_cam_render_resolution_hw = (grasp_init_args.obs_camera_render_resolution,
                                        int(grasp_init_args.obs_camera_render_resolution*16/10))
        if not 0.0 <= grasp_init_args.stereo_degradation_ratio <= 1.0:
            raise ValueError(f"stereo_degradation_ratio must be in [0,1], got {grasp_init_args.stereo_degradation_ratio}")
        if not 0.0 <= grasp_init_args.depth_range_m[0] < grasp_init_args.depth_range_m[1]:
            raise ValueError(f"depth_range_m must be (min, max) with 0 <= min < max, got {grasp_init_args.depth_range_m}")
        if grasp_init_args.obs_depth_uint8 and not grasp_init_args.use_depth_cam:
            raise ValueError(f"obs_depth_uint8 needs use_depth_cam")
        if grasp_init_args.obs_camera_fps is None:
            if grasp_init_args.obs_camera_latency_mean_sec != 0.0 or grasp_init_args.obs_camera_latency_std_sec != 0.0:
                raise ValueError(f"obs_camera_latency_mean_sec={grasp_init_args.obs_camera_latency_mean_sec} and "
                                 f"obs_camera_latency_std_sec={grasp_init_args.obs_camera_latency_std_sec} need "
                                 f"obs_camera_fps: without a frame rate the camera has no frames to delay")
        elif grasp_init_args.obs_camera_fps <= 0 or grasp_init_args.obs_camera_latency_std_sec < 0:
            raise ValueError(f"obs_camera_fps needs a positive frame rate and a non-negative "
                             f"obs_camera_latency_std_sec, got obs_camera_fps={grasp_init_args.obs_camera_fps}, "
                             f"obs_camera_latency_std_sec={grasp_init_args.obs_camera_latency_std_sec}")
        depth_stereo_sim = None
        if grasp_init_args.stereo_degradation_ratio > 0:
            if grasp_init_args.obs_camera_model is None:
                raise ValueError("stereo_degradation_ratio > 0 needs obs_camera_model: the degradation is defined by "
                                 "the camera it imitates")
            # Resolved here because the sensor parameters depend on the render resolution, which this
            # class defines.
            depth_stereo_sim = stereo_camera_params(grasp_init_args.obs_camera_model,
                                                    obs_cam_render_resolution_hw[1])
        if grasp_init_args.privileged_unaltered_depth and not (grasp_init_args.observe_camera
                                                               and grasp_init_args.use_depth_cam
                                                               and grasp_init_args.stereo_degradation_ratio > 0):
            raise ValueError(f"privileged_unaltered_depth needs observe_camera, use_depth_cam and "
                             f"stereo_degradation_ratio > 0, got observe_camera={grasp_init_args.observe_camera}, "
                             f"use_depth_cam={grasp_init_args.use_depth_cam}, "
                             f"stereo_degradation_ratio={grasp_init_args.stereo_degradation_ratio}: without a degraded "
                             f"depth there is no unaltered one to keep apart")
        if grasp_init_args.privileged_unaltered_camera and not (grasp_init_args.observe_camera
                                                                and (grasp_init_args.use_gray_cam or not grasp_init_args.use_depth_cam)):
            raise ValueError(f"privileged_unaltered_camera needs the grayscale image to be observed, got "
                             f"observe_camera={grasp_init_args.observe_camera}, use_gray_cam={grasp_init_args.use_gray_cam}, "
                             f"use_depth_cam={grasp_init_args.use_depth_cam}")
        # Set by _check_published_camera when a real camera publishes at a larger resolution than the render,
        # whose frames are then downscaled to the render resolution before anything else
        self._published_camera_hw : tuple[int,int] | None = None
        # The crop is a fixed window on a fixed render resolution, so resolve it once here.
        self._obs_camera_crop_rows_cols : tuple[slice,slice] | None = None
        if grasp_init_args.obs_camera_crop is not None:
            crop = grasp_init_args.obs_camera_crop
            if crop <= 0:
                raise ValueError(f"obs_camera_crop must be positive, got {crop}")
            render_h, render_w = obs_cam_render_resolution_hw
            # The window is square until it runs out of frame, and then only widens.
            side = max(1, int(round(crop*render_h)))
            crop_h, crop_w = min(side, render_h), min(side, render_w)
            row0, col0 = (render_h-crop_h)//2, (render_w-crop_w)//2
            self._obs_camera_crop_rows_cols = (slice(row0, row0+crop_h), slice(col0, col0+crop_w))
            full_hfov = _camera_hfov_deg(grasp_init_args.obs_camera_model)
            hfov = _fov_deg(full_hfov, crop_w, render_w)
            vfov = _fov_deg(full_hfov, crop_h, render_w)
            ggLog.info(f"obs camera: keeping {crop_h}x{crop_w} of the {render_h}x{render_w} render "
                       f"(crop={crop}), {full_hfov:.1f} deg hfov -> {hfov:.1f} deg horizontal, "
                       f"{vfov:.1f} deg vertical"
                       + (", squashed into the square observation" if crop_w != crop_h else "")
                       + ". The real images must be cropped to the same field of view.")
        self._grasping_conf = GraspVecEnv.GraspingConfiguration(
                        obs_camera_render_resolution_hw = obs_cam_render_resolution_hw,
                        obs_camera_resolution_hw = (grasp_init_args.obs_camera_resolution, grasp_init_args.obs_camera_resolution),
                        ui_camera_resolution_hw = (480,480),
                        init_obj_area_minmax_xy = self._thtens(manipulation_area_minmax_xy),
                        goal_obj_area_minmax_xy = self._thtens([list(xy) for xy in grasp_init_args.goal_area_minmax_xy]),
                        table_link = ("table","cube"),
                        use_head_cam_as_ui_camera = False,
                        use_external_head_camera = False,
                        split_rewards = grasp_init_args.split_rewards,
                        gripper_link_transforms = gripper_link_transforms,
                        show_gripper_marker = True, # spawn a small cube and place it at the computed gripper pose when rendering
                        show_goal_marker = True, # spawn a small cube and place it at the object goal pose when rendering
                        grasping_init_args = grasp_init_args,
                        table_height = self._distr_to_tensor(grasp_init_args.table_height, size=(num_envs,)),
                        use_depth_cam = grasp_init_args.use_depth_cam,
                        use_gray_cam = grasp_init_args.use_gray_cam,
                        obs_camera_crop = grasp_init_args.obs_camera_crop,
                        obs_camera_model = grasp_init_args.obs_camera_model,
                        depth_stereo_sim = depth_stereo_sim,
                        privileged_unaltered_depth = grasp_init_args.privileged_unaltered_depth)

        self._observation_camera = self._head_camera_name if grasp_init_args.observe_camera else None
        self._ignore_camera_fov_mismatch = grasp_init_args.ignore_camera_fov_mismatch
        self._ui_camera = self._head_camera_name if self._grasping_conf.use_head_cam_as_ui_camera else self._grasp_ui_camera_name

        self._sub_rewards_weights2 = GraspVecEnv.SubRewards(
                health = self._thtens(grasp_init_args.reward_health_weight),
                joint_actacc = self._thtens(grasp_init_args.reward_joint_actacc_weight),
                joint_actdiff = self._thtens(grasp_init_args.reward_joint_actdiff_weight),
                joint_power = self._thtens(grasp_init_args.reward_joint_power_weight),
                joint_torque = self._thtens(grasp_init_args.reward_joint_torque_weight),
                joint_position_limit = self._thtens(grasp_init_args.reward_joint_position_limit_weight),
                joint_position = self._thtens(grasp_init_args.reward_joint_position_weight),
                safety_triggered = self._thtens(grasp_init_args.reward_safety_weight),
                object_pose = self._thtens(grasp_init_args.reward_object_pose_weight),
                gripper_pose = self._thtens(grasp_init_args.reward_gripper_pose_weight),
                height_position = self._thtens(grasp_init_args.reward_height_position_weight),
                pitchnroll = self._thtens(grasp_init_args.reward_pitchnroll_weight),
                velocity_tracking = self._thtens(grasp_init_args.reward_velocity_tracking_weight),
                yaw_vel_track = self._thtens(grasp_init_args.reward_yaw_vel_track_weight),
                feet_slip = self._thtens(grasp_init_args.reward_feet_slip_weight),
                gripper_close = self._thtens(grasp_init_args.reward_gripper_close_weight),
                gripper_grasp = self._thtens(grasp_init_args.reward_gripper_grasp_weight),
                manipulator_ground_contact = self._thtens(grasp_init_args.reward_manipulator_ground_contact_weight),
                feet_ground_contact = self._thtens(grasp_init_args.reward_feet_ground_contact_weight),
                knee_ground_contact = self._thtens(grasp_init_args.reward_knee_ground_contact_weight),
                self_collision = self._thtens(grasp_init_args.reward_self_collision_weight),
                object_lift = self._thtens(grasp_init_args.reward_object_lift_weight),
                joint_stand_position = self._thtens(grasp_init_args.reward_joint_stand_position_weight),
                joint_stand_velocity = self._thtens(grasp_init_args.reward_joint_stand_velocity_weight),
                drop_contact = self._thtens(grasp_init_args.reward_drop_contact_weight),
                drop_release = self._thtens(grasp_init_args.reward_drop_release_weight),
                drop_object_xyvel = self._thtens(grasp_init_args.reward_drop_object_xyvel_weight)
        )
        self._sub_rewards_enabled = {k:v for k,v in dataclasses.asdict(self._sub_rewards_weights2).items() if v!=0.0}
        self._sub_rewards_enabled_weights_th = self._thtens([v for v in self._sub_rewards_enabled.values()])
        if self._grasping_conf.split_rewards:
            robot_init_args.single_reward_space = ThBox(low=float("-inf"), high=float("+inf"),
                                                        shape=(len(self._sub_rewards_enabled),),
                                                        torch_device=th_device,
                                                        labels=np.array(list(self._sub_rewards_enabled), dtype=object))
        if robot_init_args.just_health_reward:
            rews_num = len(self._sub_rewards_enabled)
            self._fixed_sub_rewards = {k:self._thones((num_envs,))/rews_num for k in self._sub_rewards_enabled}
            if self._grasping_conf.split_rewards:
                self._fixed_reward = self._thones((num_envs, rews_num))/rews_num
            else:
                self._fixed_reward = self._thones((num_envs, 1))

        self._grasping_episode_config = GraspVecEnv.EpisodeGraspingConfiguration(
                                                        initial_object_pose = self._thzeros((num_envs, 7)),
                                                        goal_object_pose = self._thzeros((num_envs, 7)),
                                                        table_height = self._thzeros((num_envs,)),
                                                        object_rest_half_height = self._thzeros((num_envs,)),
                                                        blind = self._thzeros((num_envs,)),
                                                        depth_degraded = self._thzeros((num_envs,)),
                                                        drop = self._thzeros((num_envs,)))
        # The envs whose current episode started with the object left in the gripper, see held_max_hand_distance
        self._object_kept = self._thzeros((num_envs,), dtype=th.bool)
        if not grasp_init_args.drop_command:
            drop_settings = {name : getattr(grasp_init_args, name)
                             for name in ("drop_start_probability", "drop_rate_per_sec", "drop_rate_at_goal_per_sec",
                                          "reward_drop_contact_weight", "reward_drop_release_weight",
                                          "reward_drop_object_xyvel_weight")}
            if any(v != 0.0 for v in drop_settings.values()):
                raise ValueError(f"The drop rates and rewards need drop_command, got {drop_settings}")
        if grasp_init_args.object_position_needs_view:
            if not grasp_init_args.observe_object_position or grasp_init_args.observe_object_pose:
                raise ValueError(f"object_position_needs_view needs observe_object_position, and not observe_object_pose: what "
                                 f"the camera sees gives no orientation. Got observe_object_position="
                                 f"{grasp_init_args.observe_object_position}, observe_object_pose={grasp_init_args.observe_object_pose}")
            if not grasp_init_args.object_pose_from_adapter or not isinstance(adapter, BaseVecSimulationAdapter):
                raise ValueError(f"object_position_needs_view needs a simulation adapter that reports the object pose, got a "
                                 f"{type(adapter).__name__} with object_pose_from_adapter={grasp_init_args.object_pose_from_adapter}")
            render_h, render_w = obs_cam_render_resolution_hw
            # Square pixels, as the simulated camera has
            self._object_view_fx = (render_w/2)/math.tan(math.radians(_camera_hfov_deg(grasp_init_args.obs_camera_model))/2)
            # Pixels around the projection of the object's centre that are checked: enough for the cube scaled up to
            # 1.5 times and 10cm from the camera, so that all of it is checked in any pose it can reach.
            radius_px = min(math.ceil(self._object_view_fx*1.5*self._cube_base_size*math.sqrt(3)/2/0.1), max(render_h, render_w))
            self._object_view_window_offsets = th.arange(-radius_px, radius_px+1, device=th_device)
            self._last_seen_object_pos = self._thtens(self._obj_pose_placeholder[:3]).repeat(num_envs, 1)
            self._object_in_view = self._thzeros((num_envs,))
        if grasp_init_args.object_position_from_red_cube:
            if grasp_init_args.object_position_needs_view:
                raise ValueError("object_position_from_red_cube and object_position_needs_view are mutually exclusive: the "
                                 "first finds the object in a real camera's images, the second in a simulated camera's view")
            if not grasp_init_args.observe_object_position or grasp_init_args.observe_object_pose:
                raise ValueError(f"object_position_from_red_cube needs observe_object_position, and not observe_object_pose: "
                                 f"the locator gives no orientation. Got observe_object_position="
                                 f"{grasp_init_args.observe_object_position}, observe_object_pose={grasp_init_args.observe_object_pose}")
            if num_envs != 1 or not hasattr(adapter, "get_camera_info"):
                raise ValueError(f"object_position_from_red_cube needs a single environment and an adapter that gets the head "
                                 f"camera from a real camera (get_camera_info), got {num_envs} environments and a "
                                 f"{type(adapter).__name__}")
            if robot_init_args.robot_name != "kyon":
                raise ValueError(f"object_position_from_red_cube is only implemented for kyon, whose head camera is fixed to "
                                 f"the body, got {robot_init_args.robot_name}")
            self._last_seen_object_pos = self._thtens(self._obj_pose_placeholder[:3]).repeat(num_envs, 1)
            self._object_in_view = self._thzeros((num_envs,))
            self._located_object_err = -self._thones((num_envs,))
            self._red_cube_camera = None # the head camera's intrinsics and body-relative pose, taken at the first frame
        # Env time since the capture of the camera frame last used (the observed one, or the one the red cube was
        # located in), -1 before any: reported in the info as cam_frame_age
        self._camera_frame_age = -self._thones((num_envs,))
        if robot_init_args.enable_link_collisions is None:
            robot_init_args.enable_link_collisions = []
        cube_colliding_links = ([self._grasping_conf.table_link] if grasp_init_args.spawn_table
                                else [robot_init_args.ground_link])
        cube_colliding_links += self._grasping_conf.grasping_init_args.manipulator_all_links
        robot_init_args.enable_link_collisions.append((self._grasping_conf.grasping_init_args.target_object_link, cube_colliding_links))
        # The manipulator must not pass through the floor, or the table, either
        if self._grasping_conf.grasping_init_args.gripper_ground_collision:
            manipulator_colliding_links = ([robot_init_args.ground_link, self._grasping_conf.table_link]
                                           if grasp_init_args.spawn_table else [robot_init_args.ground_link])
            for link in self._grasping_conf.grasping_init_args.manipulator_all_links:
                robot_init_args.enable_link_collisions.append((link, manipulator_colliding_links))
        elif grasp_init_args.reward_manipulator_ground_contact_weight != 0.0:
            raise ValueError("reward_manipulator_ground_contact_weight needs gripper_ground_collision: without it the "
                             "manipulator links pass through the ground and never touch it")
        if grasp_init_args.reward_feet_ground_contact_weight != 0.0 and len(grasp_init_args.feet_contact_links) == 0:
            raise ValueError("reward_feet_ground_contact_weight needs feet_contact_links: without them no foot is checked")
        if grasp_init_args.reward_knee_ground_contact_weight != 0.0 and len(grasp_init_args.knee_contact_links) == 0:
            raise ValueError("reward_knee_ground_contact_weight needs knee_contact_links: without them no knee is checked")
        if grasp_init_args.reward_self_collision_weight != 0.0 and not grasp_init_args.self_collision:
            raise ValueError("reward_self_collision_weight needs self_collision: without it the robot's links pass "
                             "through each other and never touch")
        # Enable physical collisions between each foot and the ground so the feet (e.g. the legs,
        # when spawned) rest on the floor instead of passing through it.
        for foot in grasp_init_args.feet_contact_links:
            robot_init_args.enable_link_collisions.append((foot, [robot_init_args.ground_link]))
        # Keep the base at its homing spot (zero-width spawn box = no body-position randomization)
        _homing_xyz = tuple(robot_init_args.homing_body_pose_xyz_xyzw[:3])
        robot_init_args.randomized_homing_body_position_minmax_xyz=(_homing_xyz, _homing_xyz)
        robot_init_args.noise_abs_obs_linacc_ep_mustd_step_std=(0.0,0.0,0.0)
        object_link = grasp_init_args.target_object_link
        object_mass_distr = grasp_init_args.randomized_object_mass_ratios
        object_mass_randomized = object_mass_distr is not None and not distr_is_constant(object_mass_distr)
        # Only a simulation has the object as a body whose mass can be altered
        alter_object_mass = object_mass_distr is not None and is_full_simulation(adapter)
        if object_mass_randomized and not alter_object_mass:
            raise ValueError(f"randomized_object_mass_ratios needs a simulation adapter, got {type(adapter).__name__}")
        if alter_object_mass:
            # The object joins the robot's mass randomization, so the same alter_model call applies it;
            # _set_current_ep_config then replaces its sampled ratio with one from its own distribution.
            if object_link not in robot_init_args.randomized_mass_links:
                robot_init_args.randomized_mass_links = list(robot_init_args.randomized_mass_links) + [object_link]
        # Square roots of reward_joint_torque_joint_weights, in the order of joints_agent_controlled, which is only
        # resolved by super().__init__: None until then, and with no weights
        self._joint_torque_weights_sqrt : th.Tensor | None = None
        # Set before super().__init__, which already samples the first episode configuration
        self._object_mass_ratio_distribution : DistributionDefTh | None = (
            distr_to_tensor(object_mass_distr, device=th_device, dtype=th.float32)
            if alter_object_mass and object_mass_distr is not None else None)
        self._object_mass_ratio_col : int | None = None # column in link_masses_ratios, found at the first sampling
        object_scale_distr = grasp_init_args.randomized_object_scale_ratios
        self._object_scaled = object_scale_distr is not None
        if self._object_scaled:
            if not is_full_simulation(adapter):
                raise ValueError(f"randomized_object_scale_ratios needs a simulation adapter that alters models, got "
                                 f"{type(adapter).__name__}")
            if len(robot_init_args.randomized_scale_links) > 0:
                raise ValueError(f"randomized_object_scale_ratios sets the scale randomization, but randomized_scale_links "
                                 f"is already set to {robot_init_args.randomized_scale_links}")
            robot_init_args.randomized_scale_links = [object_link]
            robot_init_args.randomized_scale_ratios = object_scale_distr
            robot_init_args.randomized_scale_uniform = grasp_init_args.randomized_object_scale_uniform
        super().__init__(robot_init_args) # starts the adapter up
        torque_joint_weights = grasp_init_args.reward_joint_torque_joint_weights
        if torque_joint_weights is not None:
            controlled_joints = self._configuration.joints_agent_controlled
            if isinstance(torque_joint_weights, dict):
                unknown = [k for k in torque_joint_weights if k != "default" and k not in controlled_joints]
                if unknown:
                    raise ValueError(f"reward_joint_torque_joint_weights has joints that are not agent-controlled: {unknown}, "
                                     f"the controlled ones are {list(controlled_joints)}")
            weights_dict = expand_default_dict(float(torque_joint_weights) if not isinstance(torque_joint_weights, dict)
                                               else torque_joint_weights, controlled_joints)
            if any(w < 0 for w in weights_dict.values()):
                raise ValueError(f"reward_joint_torque_joint_weights must be non-negative, got {weights_dict}")
            self._joint_torque_weights_sqrt = th.sqrt(self._thtens([weights_dict[jn] for jn in controlled_joints]))
            ggLog.info(f"joint torque penalty weights: {weights_dict}")
        if object_mass_randomized and not self._model_randomization_enabled:
            raise ValueError("randomized_object_mass_ratios rides on the robot's model randomization, which is "
                             "disabled: no mass, friction, com or dof randomization is set")
        if self._object_scaled and not self._model_randomization_enabled:
            # A constant scale with nothing else randomized would never reach alter_model
            raise ValueError(f"randomized_object_scale_ratios={object_scale_distr} is constant and no other model "
                             f"randomization is enabled, so it would not be applied: change the object's nominal size instead")
        self._check_published_camera()

    CAMERA_FOV_TOLERANCE_DEG = 1.0
    """How far a real camera's field of view may be from the simulated one before it is refused."""
    CAMERA_ASPECT_TOLERANCE = 0.01
    """Relative difference allowed between the aspect ratio a real camera publishes at and the render's, when it
    publishes at a larger resolution that is downscaled to the render's."""

    def _check_published_camera(self):
        """Check the camera an adapter publishes against the simulated one it stands in for.

        Only adapters that get their images from a real camera can answer (get_camera_info); a
        simulation renders the camera this class defines, so there is nothing to disagree with. A
        lens or resolution mismatch feeds the policy images it was never trained on, which is far
        easier to understand here than as a policy that merely behaves oddly.
        """
        if self._observation_camera is None:
            return
        get_camera_info = getattr(self._adapter, "get_camera_info", None)
        if get_camera_info is None:
            return
        info = get_camera_info(self._observation_camera)
        render_hw = self._grasping_conf.obs_camera_render_resolution_hw
        gray_enabled, depth_enabled = self._camera_modalities()
        sim_fovy = _fov_deg(_camera_hfov_deg(self._grasping_conf.obs_camera_model),
                            render_hw[0], render_hw[1])
        if (info.height, info.width) != tuple(render_hw):
            aspect_err = abs((info.width/info.height)/(render_hw[1]/render_hw[0]) - 1)
            if info.height < render_hw[0] or info.width < render_hw[1] or aspect_err > self.CAMERA_ASPECT_TOLERANCE:
                raise RuntimeError(f"camera '{self._observation_camera}' is published at {info.width}x{info.height} "
                                   f"(width x height), but the policy is trained on a {render_hw[1]}x{render_hw[0]} "
                                   f"render: publish at that resolution, or at a larger one with the same aspect "
                                   f"ratio (within {self.CAMERA_ASPECT_TOLERANCE:.0%}), which is downscaled to it here")
            self._published_camera_hw = (info.height, info.width)
            ggLog.info(f"camera '{self._observation_camera}' frames are downscaled from {info.width}x{info.height} "
                       f"to the {render_hw[1]}x{render_hw[0]} render resolution")
        if abs(info.fovy_deg - sim_fovy) > self.CAMERA_FOV_TOLERANCE_DEG:
            msg = (f"camera '{self._observation_camera}' has a {info.fovy_deg:.2f} deg vertical field "
                   f"of view, but the simulated one has {sim_fovy:.2f} deg (obs_camera_model="
                   f"{self._grasping_conf.obs_camera_model}): the lens does not match the one trained on")
            if not self._ignore_camera_fov_mismatch:
                raise RuntimeError(msg)
            ggLog.warn(f"{msg}. Going on anyway, as ignore_camera_fov_mismatch is set")
        if depth_enabled and not info.has_depth:
            raise RuntimeError(f"camera '{self._observation_camera}' publishes no depth, but use_depth_cam is set")
        if gray_enabled and info.rgb_channels == 0:
            raise RuntimeError(f"camera '{self._observation_camera}' publishes no color, but a grayscale "
                               f"observation is requested")
        ggLog.info(f"camera '{self._observation_camera}' checked against the simulated one: {info.height}x{info.width}, "
                   f"{info.fovy_deg:.2f} deg vertical fov (simulated {sim_fovy:.2f}), rgb_channels="
                   f"{info.rgb_channels}, has_depth={info.has_depth}")

    @override
    def _build_stats(self):
        self._stats = {}
        self._buff_sizes = int(self._configuration.init_args.maxStepsPerEpisode/10)
        self._stats["obj2hand_dist"] = self._thzeros((self._configuration.vec_size, self._buff_sizes))
        self._stats["obj2goal_dist"] = self._thzeros((self._configuration.vec_size, self._buff_sizes))
        self._stats["ep_obj2hand_dist"] = self._thzeros((self._configuration.vec_size,))
        self._stats["ep_obj2goal_dist"] = self._thzeros((self._configuration.vec_size,))
        self._stats["ep_obj_travel"] = self._thzeros((self._configuration.vec_size,))
        self._stats["ep_avg_obj_z"] = self._thzeros((self._configuration.vec_size,))
        self._stats["ep_obj_in_view"] = self._thzeros((self._configuration.vec_size,))
        self._stats["ep_min_obj2goal_dist"] = self._thzeros((self._configuration.vec_size,))
        self._stats["ep_goal_reached"] = self._thzeros((self._configuration.vec_size,))

    @override
    def _build(self):
        # Monitored collision pairs must be registered before the scenario is built (super()._build()).
        # They provide the feet-vs-ground contact signal used to gate the feet-slip penalty.
        # Gripper-vs-object contact drives the contact-gated grasping reward, and manipulator-vs-ground
        # contact the ground-contact penalty, knee-vs-ground contact the knee penalty. check_colliding_links()
        # returns their columns in this order: feet, gripper-object, manipulator-ground, knee-ground, and with the
        # table manipulator-table, which counts as manipulator-ground contact.
        self._num_feet_collision_pairs = len(self._grasping_conf.grasping_init_args.feet_contact_links)
        gripper_object_collision_pairs = [(self._grasping_conf.grasping_init_args.target_object_link, link)
                                          for link in self._grasping_conf.grasping_init_args.manipulator_all_links]
        self._num_gripper_collision_pairs = len(gripper_object_collision_pairs)
        manipulator_ground_collision_pairs = [(link, self._configuration.init_args.ground_link)
                                              for link in self._grasping_conf.grasping_init_args.manipulator_all_links]
        knee_ground_collision_pairs = [(knee, self._configuration.init_args.ground_link)
                                       for knee in self._grasping_conf.grasping_init_args.knee_contact_links]
        self._num_knee_collision_pairs = len(knee_ground_collision_pairs)
        manipulator_table_collision_pairs = ([(link, self._grasping_conf.table_link)
                                              for link in self._grasping_conf.grasping_init_args.manipulator_all_links]
                                             if self._grasping_conf.grasping_init_args.spawn_table else [])
        self._self_collision_col : int | None = None
        if is_full_simulation(self._adapter):
            feet_ground_collision_pairs =[(foot, self._configuration.init_args.ground_link)
                                           for foot in self._grasping_conf.grasping_init_args.feet_contact_links]
            monitored_pairs = (feet_ground_collision_pairs + gripper_object_collision_pairs
                               + manipulator_ground_collision_pairs + knee_ground_collision_pairs
                               + manipulator_table_collision_pairs)
            if self._grasping_conf.grasping_init_args.self_collision:
                # The robot against itself is one more column, last: any contact between two of its links
                robot_name = self._configuration.init_args.robot_name
                self._adapter.set_self_collisions([robot_name],
                                                  self._grasping_conf.grasping_init_args.self_collision_excluded_pairs)
                self._self_collision_col = len(monitored_pairs)
                monitored_pairs = monitored_pairs + [(robot_name, robot_name)]
            self._adapter.set_monitored_collision_pairs(monitored_pairs)
        super()._build()
        # Resolve the gripper joints into their column in STATE_ROBOT (ordered as joints_agent_controlled).
        controlled_joints = [tuple(j) for j in self._configuration.joints_agent_controlled]
        gripper_joints = [tuple(j) for j in self._grasping_conf.grasping_init_args.gripper_joints]
        missing_gripper_joints = [j for j in gripper_joints if j not in controlled_joints]
        if len(missing_gripper_joints) > 0:
            raise RuntimeError(f"gripper_joints {missing_gripper_joints} are not agent-controlled joints. "
                               f"Agent-controlled joints are {controlled_joints}")
        self._gripper_joint_idxs = [controlled_joints.index(j) for j in gripper_joints]
        self._gripper_joint_idxs_th = th.as_tensor(self._gripper_joint_idxs, dtype=th.long, device=self._th_device)
        # The object is a model of its own, which a real robot does not have: it is monitored only
        # if the adapter is asked for its pose or its velocity.
        object_links = ([self._grasping_conf.grasping_init_args.target_object_link]
                        if self._object_pose_from_adapter or self._link_velocities_from_adapter else [])
        # With a camera frame rate the head camera's frames arrive late, and with object_position_needs_view the
        # object position is seen in the same frames: the object and the body are sampled with them, so that the
        # position is where the object was relative to the body when the frame was captured.
        self._delayed_camera = self._grasping_conf.grasping_init_args.obs_camera_fps is not None
        self._delayed_object_view = self._delayed_camera and self._grasping_conf.grasping_init_args.object_position_needs_view
        if self._delayed_camera and not is_full_simulation(self._adapter):
            raise RuntimeError(f"obs_camera_fps needs a simulation adapter with delays, a real camera has a timing of its own. "
                               f"Got a {type(self._adapter).__name__}")
        delayed_view_links = ([tuple(self._grasping_conf.grasping_init_args.target_object_link),
                               tuple(self._configuration.main_body_link)]
                              if self._delayed_object_view else [])
        self._adapter.set_monitored_links(self._adapter.get_monitored_links() +
                                          object_links +
                                          self._grasping_conf.grasping_init_args.manipulator_tip_links + 
                                          self._grasping_conf.grasping_init_args.feet_bottom_links,
                                          delays = {link : self.HEAD_CAMERA_DELAY for link in delayed_view_links})
        # The object, then the body
        self._delayed_view_link_ids = (self._adapter.get_monitored_links_ids(delayed_view_links)
                                       if self._delayed_object_view else None)
        self._object_link_id = self._adapter.get_monitored_links_ids(object_links) if object_links else None
        self._gripper_link_ids = self._adapter.get_monitored_links_ids(self._grasping_conf.grasping_init_args.manipulator_tip_links)
        self._feet_bottom_link_ids = self._adapter.get_monitored_links_ids(self._grasping_conf.grasping_init_args.feet_bottom_links)
        self._obj_and_gripper_and_feetbottom_link_ids = self._adapter.get_monitored_links_ids(object_links+
                                                                                              self._grasping_conf.grasping_init_args.manipulator_tip_links+
                                                                                              self._grasping_conf.grasping_init_args.feet_bottom_links)
        monitored_cameras = []
        if (self._grasping_conf.grasping_init_args.observe_camera or self._grasping_conf.use_head_cam_as_ui_camera
                or self._grasping_conf.grasping_init_args.object_position_needs_view
                or self._grasping_conf.grasping_init_args.object_position_from_red_cube):
            monitored_cameras.append(self._head_camera_name)
        if not self._grasping_conf.use_head_cam_as_ui_camera:
            monitored_cameras.append(self._grasp_ui_camera_name)
        ggLog.info(f"setting monitored_cameras to {monitored_cameras}")
        self._adapter.set_monitored_cameras(monitored_cameras,
                                            delays = {self._head_camera_name : self.HEAD_CAMERA_DELAY} if self._delayed_camera else None)
        if self._delayed_camera:
            latency_std_sec = self._grasping_conf.grasping_init_args.obs_camera_latency_std_sec
            # Each episode draws its mean latency, each frame its own latency around it
            self._adapter.define_delay(self.HEAD_CAMERA_DELAY,
                                       fps = self._grasping_conf.grasping_init_args.obs_camera_fps,
                                       latency = ("normal", (0.0, latency_std_sec)) if latency_std_sec > 0 else 0.0,
                                       latency_offset = self._grasping_conf.grasping_init_args.obs_camera_latency_mean_sec,
                                       seed = self._configuration.init_args.seed)

        if ((self._grasping_conf.grasping_init_args.observe_camera or self._grasping_conf.grasping_init_args.object_position_needs_view)
                and hasattr(self._adapter, "set_link_camera_visibility")):
            detected_links = list(self._adapter.get_detected_links())
            detected_models = {l[0] for l in detected_links}
            hidden_models = {"goal_axes", "goal_marker_cube", "axes", "gripper_marker"}
            hidden_links : set[tuple[str,str]] = set()
            if self._grasping_conf.grasping_init_args.camera_hide_robot:
                # Ablation for how much the arm occluding the object hurts: the observation camera
                # stops seeing the robot entirely. The policy still knows where the arm is from
                # proprioception, and the UI camera is left untouched.
                robot_model = self._configuration.init_args.robot_name
                if robot_model not in detected_models:
                    raise RuntimeError(f"camera_hide_robot is set, but the robot model '{robot_model}' is not among the "
                                       f"detected models {sorted(detected_models)}, so the robot would not be hidden")
                hidden_models.add(robot_model)
            else:
                # The camera sits at the ZED's left imager, which is *inside* the housing mesh (its
                # front wall is ~25mm ahead of it), so without this it renders the inside of its own
                # body rather than the scene. Only the *_camera_center links carry that geometry;
                # the UI camera and the collision model keep it. A real camera does not see its own
                # housing either: it looks out through an aperture the mesh does not model.
                robot_model = self._configuration.init_args.robot_name
                hidden_links = {l for l in detected_links
                                if l[0] == robot_model and l[1].endswith("_camera_center")}
            # A model with some links hidden cannot be named as a whole, so it is expanded link by
            # link; the others stay as model names.
            partly_hidden_models = {l[0] for l in hidden_links}
            visible_items : list = sorted(detected_models - hidden_models - partly_hidden_models)
            visible_items += sorted(l for l in detected_links
                                    if l[0] in partly_hidden_models and l not in hidden_links)
            ggLog.info(f"setting head camera visibility to {visible_items}"
                       + (f", hiding {sorted(hidden_links)}" if hidden_links else ""))
            self._adapter.set_link_camera_visibility([(self._head_camera_name, visible_items)])
    



    def _build_state_helper(self, adapter : BaseVecJointImpedanceAdapter):
        super()._build_state_helper(adapter)
        init_args = self._grasping_conf.grasping_init_args
        if init_args.observe_object_pose and init_args.observe_object_position:
            raise ValueError("observe_object_pose and observe_object_position are mutually exclusive: the first "
                             "observes the object position and orientation, the second the position only")
        if init_args.object_position_history_length < 1:
            raise ValueError(f"object_position_history_length must be at least 1, got {init_args.object_position_history_length}")
        if not self._object_pose_from_adapter:
            if ((init_args.observe_object_pose or init_args.observe_object_position or init_args.observe_initial_object_pose)
                    and not init_args.allow_object_pose_placeholder):
                raise ValueError(f"observe_object_pose={init_args.observe_object_pose}, "
                                 f"observe_object_position={init_args.observe_object_position} and "
                                 f"observe_initial_object_pose={init_args.observe_initial_object_pose}, but "
                                 f"object_pose_from_adapter is off, so the observation would carry the "
                                 f"placeholder pose. Turn them off, or set allow_object_pose_placeholder.")
            ggLog.warn("object_pose_from_adapter is off: the object pose is a placeholder, the gripper pose comes "
                       "from forward kinematics, and every object-derived reward is zeroed. The privileged "
                       "observation group carries the placeholder and must not be used here.")
        if not self._link_velocities_from_adapter:
            if init_args.observe_object_pose and not init_args.allow_link_velocity_placeholder:
                raise ValueError("observe_object_pose observes the object velocity too, but "
                                 "link_velocities_from_adapter is off, so the observation would carry zero "
                                 "velocities. Turn it off, or set allow_link_velocity_placeholder.")
            ggLog.warn("link_velocities_from_adapter is off: the object, gripper and feet velocities are zero, and "
                       "the feet-slip reward is zeroed. The privileged observation group carries the zero "
                       "velocities and must not be used here.")
        # The poses are kept here as position+quaternion for the rewards, and observed through STATE_GRASPING_OBS
        grasping_state_helper = ThBoxStateHelper( field_names=[e for e in self.GRASPING_POSES],
                                                    dtype=self._obs_dtype,
                                                    th_device=self._th_device,
                                                    field_size=(7,),
                                                    fields_minmax={ 
                                                        self.GRASPING_POSES.GOAL_POSE :         [-10, 10],
                                                        self.GRASPING_POSES.OBJECT_POSE :       [-10, 10],
                                                        self.GRASPING_POSES.ABS_OBJECT_POSE :   [-10, 10],
                                                        self.GRASPING_POSES.INITIAL_OBJ_POSE :  [-10, 10],
                                                        self.GRASPING_POSES.GRIPPER_POSE :      [-10, 10]},
                                                    vec_size=adapter.vec_size(),
                                                    history_length=2,
                                                    observation_definitions={
                                                        "base": ThBoxStateHelper.SimpleObsDef(
                                                            obs_history_length=1,
                                                            observable_fields=None,
                                                            observable_subfields=None),
                                                        "privileged": ThBoxStateHelper.SimpleObsDef(
                                                            obs_history_length=1,
                                                            observable_fields=None,
                                                            observable_subfields=None),
                                                            })
        self._state_helper = self._state_helper.add_substate(GraspVecEnv.STATE_GRASPING,
                                                            grasping_state_helper,
                                                        obs_defs={"base":{"observable":False,"concatenate":False,"noise":None},
                                                                  "privileged":{"observable":False,"concatenate":False,"noise":None}})

        base_observable_fields = [  self.GRASPING_OBS.GOAL_POS,
                                    self.GRASPING_OBS.GRIPPER_POS,
                                    self.GRASPING_OBS.GRIPPER_ROT_X,
                                    self.GRASPING_OBS.GRIPPER_ROT_Y]
        if self._grasping_conf.grasping_init_args.observe_object_pose:
            base_observable_fields += [ self.GRASPING_OBS.OBJECT_POS,
                                        self.GRASPING_OBS.OBJECT_ROT_X,
                                        self.GRASPING_OBS.OBJECT_ROT_Y]
        # Without history the object position stays in STATE_GRASPING_OBS, so that the observation has the labels of
        # the policies trained before the history was added: SAC refuses to load a model with different ones.
        self._viewed_object_history = init_args.observe_object_position and init_args.object_position_history_length > 1
        if init_args.observe_object_position and not self._viewed_object_history:
            base_observable_fields += [ self.GRASPING_OBS.VIEWED_OBJECT_POS]
        if self._grasping_conf.grasping_init_args.observe_initial_object_pose:
            base_observable_fields += [ self.GRASPING_OBS.INITIAL_OBJ_POS,
                                        self.GRASPING_OBS.INITIAL_OBJ_ROT_X,
                                        self.GRASPING_OBS.INITIAL_OBJ_ROT_Y]
        # The true object position, not the one last seen
        privileged_unobserved_fields = [self.GRASPING_OBS.VIEWED_OBJECT_POS]
        if not init_args.privileged_object_pos_in_goal_frame:
            privileged_unobserved_fields.append(self.GRASPING_OBS.OBJECT_POS_IN_GOAL_FRAME)
        grasping_obs_state_helper = ThBoxStateHelper( field_names=[e for e in self.GRASPING_OBS],
                                                    dtype=self._obs_dtype,
                                                    th_device=self._th_device,
                                                    field_size=(3,),
                                                    fields_minmax={f : ([-1, 1] if f.name.endswith(("_ROT_X", "_ROT_Y")) else [-10, 10])
                                                                   for f in self.GRASPING_OBS},
                                                    vec_size=adapter.vec_size(),
                                                    history_length=1,
                                                    observation_definitions={
                                                        "base": ThBoxStateHelper.SimpleObsDef(
                                                            obs_history_length=1,
                                                            observable_fields=base_observable_fields,
                                                            observable_subfields=None),
                                                        "privileged": ThBoxStateHelper.SimpleObsDef(
                                                            obs_history_length=1,
                                                            observable_fields=[f for f in self.GRASPING_OBS
                                                                               if f not in privileged_unobserved_fields],
                                                            observable_subfields=None),
                                                            })
        object_pos_noise = self._grasping_conf.grasping_init_args.noise_object_pos_ep_mustd_step_std
        def _object_pos_noise_generator(state_helper : ThBoxStateHelper, fields : list, pos_field) -> StateNoiseGenerator | None:
            """The noise of the observed object position, on the pos_field of a substate with the given fields."""
            if all(v == 0 for v in object_pos_noise):
                return None
            object_pos_idx = fields.index(pos_field)
            # The generator's noise is normalized by dividing it by the field's range, while the observation is
            # normalized to the normalization range: scaling by that range's width makes the noise in meters.
            norm_min, norm_max = state_helper._normalization_range
            noise_scale = norm_max - norm_min
            ep_mustd = th.zeros((2, len(fields), 3))
            ep_mustd[0, object_pos_idx] = object_pos_noise[0]*noise_scale
            ep_mustd[1, object_pos_idx] = object_pos_noise[1]*noise_scale
            step_std = th.zeros((len(fields), 3))
            step_std[object_pos_idx] = object_pos_noise[2]*noise_scale
            return StateNoiseGenerator(state_helper, self._rng,
                                       episode_mu_std=ep_mustd, step_std=step_std,
                                       dtype=self._obs_dtype, device=self._th_device)
        observed_pos_field = (self.GRASPING_OBS.OBJECT_POS if init_args.observe_object_pose
                              else self.GRASPING_OBS.VIEWED_OBJECT_POS)
        grasping_obs_base_noise = (_object_pos_noise_generator(grasping_obs_state_helper, [f for f in self.GRASPING_OBS],
                                                               observed_pos_field)
                                   if observed_pos_field in base_observable_fields else None)
        self._state_helper = self._state_helper.add_substate(GraspVecEnv.STATE_GRASPING_OBS,
                                                            grasping_obs_state_helper,
                                                        obs_defs={"base":{"observable":True,"concatenate":True,"noise":grasping_obs_base_noise},
                                                                  "privileged":{"observable":True,"concatenate":True,"noise":None}})

        if self._viewed_object_history:
            viewed_object_state_helper = ThBoxStateHelper( field_names=[e for e in self.VIEWED_OBJECT],
                                                        dtype=self._obs_dtype,
                                                        th_device=self._th_device,
                                                        field_size=(3,),
                                                        fields_minmax={self.VIEWED_OBJECT.POS : [-10, 10]},
                                                        vec_size=adapter.vec_size(),
                                                        history_length=init_args.object_position_history_length,
                                                        observation_definitions={
                                                            "base": ThBoxStateHelper.SimpleObsDef(
                                                                obs_history_length=init_args.object_position_history_length,
                                                                observable_fields=None,
                                                                observable_subfields=None),
                                                            # Not observed: the privileged group has the true object position
                                                            "privileged": ThBoxStateHelper.SimpleObsDef(
                                                                obs_history_length=1,
                                                                observable_fields=None,
                                                                observable_subfields=None),
                                                                })
            viewed_object_base_noise = _object_pos_noise_generator(viewed_object_state_helper, [f for f in self.VIEWED_OBJECT],
                                                                   self.VIEWED_OBJECT.POS)
            self._state_helper = self._state_helper.add_substate(GraspVecEnv.STATE_VIEWED_OBJECT,
                                                                 viewed_object_state_helper,
                                                                 obs_defs={
                                                                    "base":{"observable":True,"concatenate":True,"noise":viewed_object_base_noise},
                                                                    "privileged":{"observable":False,"concatenate":False,"noise":None}})

        # The gripper velocities are not in the base group: only a simulation can report them, on a real
        # robot they are zero, as _get_adapter_data_raw does not have them.
        vel_base_observable_fields = []
        vel_privileged_observable_fields = [    self.GRASPING_VELOCITIES.OBJECT_LINVEL,
                                                self.GRASPING_VELOCITIES.OBJECT_ANGVEL,
                                                self.GRASPING_VELOCITIES.GRIPPER_LINVEL,
                                                self.GRASPING_VELOCITIES.GRIPPER_ANGVEL]
        velocities_state_helper = ThBoxStateHelper( field_names=[e for e in self.GRASPING_VELOCITIES],
                                                    dtype=self._obs_dtype,
                                                    th_device=self._th_device,
                                                    field_size=(3,),
                                                    fields_minmax={ self.GRASPING_VELOCITIES.OBJECT_LINVEL :  [-10, 10],
                                                                    self.GRASPING_VELOCITIES.OBJECT_ANGVEL :  [-10, 10],
                                                                    self.GRASPING_VELOCITIES.GRIPPER_LINVEL : [-10, 10],
                                                                    self.GRASPING_VELOCITIES.GRIPPER_ANGVEL : [-10, 10]},
                                                    vec_size=adapter.vec_size(),
                                                    history_length=1,
                                                    observation_definitions={
                                                        "base": ThBoxStateHelper.SimpleObsDef(
                                                            obs_history_length=1,
                                                            observable_fields=vel_base_observable_fields,
                                                            observable_subfields=None),
                                                        "privileged": ThBoxStateHelper.SimpleObsDef(
                                                            obs_history_length=1,
                                                            observable_fields=vel_privileged_observable_fields,
                                                            observable_subfields=None),
                                                            })
        self._state_helper = self._state_helper.add_substate(GraspVecEnv.STATE_GRASPING_VELOCITIES,
                                                             velocities_state_helper,
                                                             obs_defs={
                                                                "base":{"observable":len(vel_base_observable_fields)>0,
                                                                        "concatenate":len(vel_base_observable_fields)>0,
                                                                        "noise":None},
                                                                "privileged":{"observable":True,"concatenate":True,"noise":None}})

        num_feet = len(self._grasping_conf.grasping_init_args.feet_bottom_links)
        feet_state_helper = ThBoxStateHelper( field_names=[e for e in self.FEET],
                                              dtype=self._obs_dtype,
                                              th_device=self._th_device,
                                              field_size=(num_feet,),
                                              fields_minmax={ self.FEET.FEET_VEL_X :    [-10, 10],
                                                              self.FEET.FEET_VEL_Y :    [-10, 10],
                                                              self.FEET.FEET_ON_GROUND: [0, 1]},
                                              vec_size=adapter.vec_size(),
                                              history_length=1,
                                              observation_definitions={
                                                "base": ThBoxStateHelper.SimpleObsDef(
                                                        obs_history_length=1,
                                                        observable_fields=None,
                                                        observable_subfields=None),
                                                "privileged": ThBoxStateHelper.SimpleObsDef(
                                                        obs_history_length=1,
                                                        observable_fields=None,
                                                        observable_subfields=None)})
        # Feet horizontal velocity and ground contact drive the feet rewards, and are observed only with privileged_feet_state.
        observe_feet = init_args.privileged_feet_state
        self._state_helper = self._state_helper.add_substate(GraspVecEnv.STATE_FEET,
                                                             feet_state_helper,
                                                             obs_defs={"base":{"observable":False,"concatenate":False,"noise":None},
                                                                       "privileged":{"observable":observe_feet,"concatenate":observe_feet,"noise":None}})

        num_gripper_pairs = max(len(self._grasping_conf.grasping_init_args.manipulator_all_links), 1)
        gripper_state_helper = ThBoxStateHelper( field_names=[e for e in self.GRIPPER],
                                              dtype=self._obs_dtype,
                                              th_device=self._th_device,
                                              field_size=(num_gripper_pairs,),
                                              fields_minmax={ self.GRIPPER.OBJECT_CONTACT: [0, 1],
                                                              self.GRIPPER.GROUND_CONTACT: [0, 1]},
                                              vec_size=adapter.vec_size(),
                                              history_length=1,
                                              observation_definitions={
                                                "base": ThBoxStateHelper.SimpleObsDef(
                                                        obs_history_length=1,
                                                        observable_fields=None,
                                                        observable_subfields=None),
                                                "privileged": ThBoxStateHelper.SimpleObsDef(
                                                        obs_history_length=1,
                                                        observable_fields=None,
                                                        observable_subfields=None)})
        # Gripper-object and manipulator-ground contacts only drive rewards, so they are not observed.
        self._state_helper = self._state_helper.add_substate(GraspVecEnv.STATE_GRIPPER,
                                                             gripper_state_helper,
                                                             obs_defs={"base":{"observable":False,"concatenate":False,"noise":None},
                                                                       "privileged":{"observable":False,"concatenate":False,"noise":None}})

        knees_state_helper = ThBoxStateHelper( field_names=[e for e in self.KNEES],
                                              dtype=self._obs_dtype,
                                              th_device=self._th_device,
                                              field_size=(max(len(self._grasping_conf.grasping_init_args.knee_contact_links), 1),),
                                              fields_minmax={ self.KNEES.GROUND_CONTACT: [0, 1]},
                                              vec_size=adapter.vec_size(),
                                              history_length=1,
                                              observation_definitions={
                                                "base": ThBoxStateHelper.SimpleObsDef(
                                                        obs_history_length=1,
                                                        observable_fields=None,
                                                        observable_subfields=None),
                                                "privileged": ThBoxStateHelper.SimpleObsDef(
                                                        obs_history_length=1,
                                                        observable_fields=None,
                                                        observable_subfields=None)})
        # Knee-ground contacts only drive the knee contact penalty, so they are not observed.
        self._state_helper = self._state_helper.add_substate(GraspVecEnv.STATE_KNEES,
                                                             knees_state_helper,
                                                             obs_defs={"base":{"observable":False,"concatenate":False,"noise":None},
                                                                       "privileged":{"observable":False,"concatenate":False,"noise":None}})

        self_collision_state_helper = ThBoxStateHelper( field_names=[e for e in self.SELF_COLLISION],
                                              dtype=self._obs_dtype,
                                              th_device=self._th_device,
                                              field_size=(1,),
                                              fields_minmax={ self.SELF_COLLISION.CONTACT: [0, 1]},
                                              vec_size=adapter.vec_size(),
                                              history_length=1,
                                              observation_definitions={
                                                "base": ThBoxStateHelper.SimpleObsDef(
                                                        obs_history_length=1,
                                                        observable_fields=None,
                                                        observable_subfields=None),
                                                "privileged": ThBoxStateHelper.SimpleObsDef(
                                                        obs_history_length=1,
                                                        observable_fields=None,
                                                        observable_subfields=None)})
        # The robot touching itself only drives the self collision penalty, so it is not observed.
        self._state_helper = self._state_helper.add_substate(GraspVecEnv.STATE_SELF_COLLISION,
                                                             self_collision_state_helper,
                                                             obs_defs={"base":{"observable":False,"concatenate":False,"noise":None},
                                                                       "privileged":{"observable":False,"concatenate":False,"noise":None}})

        # The gripper's points, in the body frame as the grasping poses. They are fixed with respect to
        # the gripper pose, which is observed, and only drive the obj2hand distance: not observed.
        self.GRIPPER_POINTS = IntEnum("GRIPPER_POINTS",
                                      [f"POINT_{k}" for k in range(self._grasping_conf.gripper_link_transforms.shape[1])],
                                      start=0)
        gripper_points_state_helper = ThBoxStateHelper( field_names=[e for e in self.GRIPPER_POINTS],
                                              dtype=self._obs_dtype,
                                              th_device=self._th_device,
                                              field_size=(3,),
                                              fields_minmax={p : [-10, 10] for p in self.GRIPPER_POINTS},
                                              vec_size=adapter.vec_size(),
                                              history_length=1,
                                              observation_definitions={
                                                "base": ThBoxStateHelper.SimpleObsDef(
                                                        obs_history_length=1,
                                                        observable_fields=None,
                                                        observable_subfields=None),
                                                "privileged": ThBoxStateHelper.SimpleObsDef(
                                                        obs_history_length=1,
                                                        observable_fields=None,
                                                        observable_subfields=None)})
        self._state_helper = self._state_helper.add_substate(GraspVecEnv.STATE_GRIPPER_POINTS,
                                                             gripper_points_state_helper,
                                                             obs_defs={"base":{"observable":False,"concatenate":False,"noise":None},
                                                                       "privileged":{"observable":False,"concatenate":False,"noise":None}})

        # How much higher the object's center is than when it rests on its surface. It depends on the episode's
        # table height and object size, so it is computed with the state rather than in the reward, where
        # at the end of an episode the configuration may already be the next one's. Only drives a reward.
        object_lift_state_helper = ThBoxStateHelper( field_names=[e for e in self.OBJECT_LIFT],
                                              dtype=self._obs_dtype,
                                              th_device=self._th_device,
                                              field_size=(1,),
                                              fields_minmax={self.OBJECT_LIFT.LIFT : [-10, 10]},
                                              vec_size=adapter.vec_size(),
                                              history_length=1,
                                              observation_definitions={
                                                "base": ThBoxStateHelper.SimpleObsDef(
                                                        obs_history_length=1,
                                                        observable_fields=None,
                                                        observable_subfields=None),
                                                "privileged": ThBoxStateHelper.SimpleObsDef(
                                                        obs_history_length=1,
                                                        observable_fields=None,
                                                        observable_subfields=None)})
        self._state_helper = self._state_helper.add_substate(GraspVecEnv.STATE_OBJECT_LIFT,
                                                             object_lift_state_helper,
                                                             obs_defs={"base":{"observable":False,"concatenate":False,"noise":None},
                                                                       "privileged":{"observable":False,"concatenate":False,"noise":None}})
        
        



        if self._grasping_conf.grasping_init_args.blind_episodes_ratio > 0:
            blind_state_helper = ThBoxStateHelper(field_names=[e for e in self.BLIND],
                                                  dtype=self._obs_dtype,
                                                  th_device=self._th_device,
                                                  field_size=(1,),
                                                  fields_minmax={self.BLIND.BLIND: [0, 1]},
                                                  vec_size=adapter.vec_size(),
                                                  history_length=1,
                                                  observation_definitions={
                                                    "privileged": ThBoxStateHelper.SimpleObsDef(
                                                            obs_history_length=1,
                                                            observable_fields=None,
                                                            observable_subfields=None)})
            # The actor gets this from the black image, the critic does not see the images.
            self._state_helper = self._state_helper.add_substate(GraspVecEnv.STATE_BLIND,
                                                                 blind_state_helper,
                                                                 obs_defs={"privileged":{"observable":True,"concatenate":True,"noise":None}})

        if self._grasping_conf.grasping_init_args.drop_command:
            drop_state_helper = ThBoxStateHelper(field_names=[e for e in self.DROP],
                                                 dtype=self._obs_dtype,
                                                 th_device=self._th_device,
                                                 field_size=(1,),
                                                 fields_minmax={self.DROP.DROP: [0, 1]},
                                                 vec_size=adapter.vec_size(),
                                                 history_length=1,
                                                 observation_definitions={
                                                    "base": ThBoxStateHelper.SimpleObsDef(
                                                            obs_history_length=1,
                                                            observable_fields=None,
                                                            observable_subfields=None),
                                                    "privileged": ThBoxStateHelper.SimpleObsDef(
                                                            obs_history_length=1,
                                                            observable_fields=None,
                                                            observable_subfields=None)})
            # The command: the actor has to see it to follow it
            self._state_helper = self._state_helper.add_substate(GraspVecEnv.STATE_DROP,
                                                                 drop_state_helper,
                                                                 obs_defs={"base":{"observable":True,"concatenate":True,"noise":None},
                                                                           "privileged":{"observable":True,"concatenate":True,"noise":None}})

        self._build_visual_randomizations()
        if len(self._visual_randomizations) > 0:
            observe_visual = self._grasping_conf.grasping_init_args.observe_visual_randomizations
            merge_privileged = self._configuration.init_args.merge_privileged
            visual_obsdef = (ThBoxStateHelper.SimpleObsDef.fully_observable(1) if observe_visual else
                             ThBoxStateHelper.SimpleObsDef.not_observable())
            half_widths = th.cat([v.half_width for v in self._visual_randomizations.values()])
            visual_state_helper = ThBoxStateHelper(
                    field_names=[e for e in self.RANDOMIZATIONS_FIELDS],
                    field_size=(half_widths.numel(),),
                    subfield_names=[label for v in self._visual_randomizations.values() for label in v.labels],
                    fields_minmax={self.RANDOMIZATIONS_FIELDS.FULL_RANDOMIZATION_STATE : th.stack([-half_widths, half_widths])},
                    history_length=1, # constant within an episode
                    dtype=th.float32,
                    th_device=self._th_device,
                    vec_size=adapter.vec_size(),
                    observation_definitions={
                        # with merge_privileged the actor's observation is the privileged one
                        "base" : visual_obsdef if merge_privileged else ThBoxStateHelper.SimpleObsDef.not_observable(),
                        "privileged" : visual_obsdef})
            self._state_helper = self._state_helper.add_substate(GraspVecEnv.STATE_VISUAL_RANDOMIZATIONS,
                                                                 visual_state_helper,
                                                                 obs_defs={"base":{"observable":observe_visual and merge_privileged,
                                                                                   "concatenate":observe_visual and merge_privileged,
                                                                                   "noise":None},
                                                                           "privileged":{"observable":observe_visual,
                                                                                         "concatenate":observe_visual,
                                                                                         "noise":None}})

        if self._grasping_conf.grasping_init_args.observe_camera:
            gray_enabled, depth_enabled = self._camera_modalities()
            # One substate per modality, each with its natural dtype and value range. ObsConverter
            # stacks the resulting image observations on the channel dimension and normalizes each
            # channel by its own range, so grayscale and depth mix without rescaling either.
            camera_substates = []
            if gray_enabled:
                camera_substates.append((GraspVecEnv.STATE_CAMERA, th.uint8,   [0, 255], "base"))
            depth_dtype, depth_minmax = ((th.uint8, [0, 255]) if self._grasping_conf.grasping_init_args.obs_depth_uint8
                                         else (th.float32, [0.0, 1.0]))
            if depth_enabled:
                camera_substates.append((GraspVecEnv.STATE_DEPTH, depth_dtype, depth_minmax, "base"))
            if self._grasping_conf.privileged_unaltered_depth:
                camera_substates.append((GraspVecEnv.STATE_DEPTH_UNALTERED, depth_dtype, depth_minmax, "privileged"))
            if self._grasping_conf.grasping_init_args.privileged_unaltered_camera:
                camera_substates.append((GraspVecEnv.STATE_CAMERA_UNALTERED, th.uint8, [0, 255], "privileged"))
            for substate_name, camera_dtype, camera_minmax, obs_group in camera_substates:
                camera_state_helper = ThBoxStateHelper( field_names=[e for e in self.CAMERA_FIELDS],
                                                        dtype=camera_dtype,
                                                        normalization_range=(camera_minmax[0],camera_minmax[1]),
                                                        th_device=self._th_device,
                                                        field_size=self._grasping_conf.obs_camera_resolution_hw,
                                                        fields_minmax={ self.CAMERA_FIELDS.IMAGE : camera_minmax},
                                                        vec_size=adapter.vec_size(),
                                                        observation_definitions={obs_group:
                                                                                ThBoxStateHelper.SimpleObsDef(  obs_history_length=1,
                                                                                                                observable_fields=None,
                                                                                                                observable_subfields=None,
                                                                                                                skip_history_dim=True)})
                self._state_helper = self._state_helper.add_substate(substate_name,
                                                                    camera_state_helper,
                                                                    obs_defs={  obs_group:{
                                                                                    "observable":True,
                                                                                    "concatenate":False,
                                                                                    "noise":None}
                                                                            }
                                                                                    )

        self._grav_xy_idx = self._state_helper.sub_helpers[self.STATE_EXTRINSIC].field_idx((self.EXTRINSIC_FIELDS.BODY_REL_GRAVITY_X,
                                                                                            self.EXTRINSIC_FIELDS.BODY_REL_GRAVITY_Y))
        self._abs_linvel_idx = self._state_helper.sub_helpers[self.STATE_EXTRINSIC].field_idx((self.EXTRINSIC_FIELDS.BODY_ABS_LINVEL_X,
                                                                                            self.EXTRINSIC_FIELDS.BODY_ABS_LINVEL_Y,
                                                                                            self.EXTRINSIC_FIELDS.BODY_ABS_LINVEL_Z))
        
        ggLog.info(f"Built state/obs/action helpers")


    def _build_visual_randomizations(self):
        """Describe the visual randomization state: only what is actually randomized is part of it."""
        args = self._grasping_conf.grasping_init_args
        light_axes = ["r","g","b"] if args.randomized_light_per_channel else [""]
        components = {"ground_tint" :       (args.randomized_ground_tint, ["r","g","b"]),
                      "object_color" :      (args.randomized_object_color, ["r","g","b"]),
                      "light_tilt_deg" :    (args.randomized_light_tilt_deg, ["roll","pitch"]),
                      "light_intensity" :   (args.randomized_light_intensity, light_axes),
                      "light_ambient" :     (args.randomized_light_ambient, light_axes),
                      "camera_pos_m" :      (args.randomized_camera_pos_m, ["x","y","z"]),
                      "camera_rot_deg" :    (args.randomized_camera_rot_deg, ["roll","pitch","yaw"]),
                      "image_brightness" :  (args.image_brightness, [""]),
                      "image_contrast" :    (args.image_contrast, [""]),
                      "image_gamma" :       (args.image_gamma, [""]),
                      "image_noise_std" :   (args.image_noise_std, [""]),
                      "depth_scale" :       (args.randomized_depth_scale, [""])}
        self._visual_randomizations : dict[str, GraspVecEnv.VisualRandomization] = {}
        start = 0
        for name, (distribution, axes) in components.items():
            if distribution is None or distr_is_constant(distribution) or not is_full_simulation(self._adapter):
                continue
            if name == "depth_scale" and not args.use_depth_cam:
                raise ValueError(f"The {name} randomization needs use_depth_cam: there is no depth image to alter.")
            low, high = (th.broadcast_to(th.as_tensor(v, device=self._th_device, dtype=th.float32), (len(axes),))
                         for v in distr_minmax(distribution))
            self._visual_randomizations[name] = GraspVecEnv.VisualRandomization(
                    labels = [f"{name}.{axis}" if axis else name for axis in axes],
                    distribution = self._distr_to_tensor(distribution, size=(len(axes),)),
                    nominal = (high+low)/2,
                    half_width = ((high-low)/2).clamp(min=1e-6),
                    start = start)
            start += len(axes)
        self._visual_randomization_state_vec = self._thzeros((self.num_envs, start))
        self._scene_visuals_outdated = False

    def _visual_randomization(self, name : str) -> th.Tensor:
        """The values of a visual randomization in the current episodes, of shape (envs_num, components)."""
        randomization = self._visual_randomizations[name]
        return (self._visual_randomization_state_vec[:, randomization.start:randomization.start+len(randomization.labels)]
                + randomization.nominal)

    def _apply_scene_visuals(self):
        """Send the scene's visual randomizations to the simulator, if they changed since the last time.

        This is done when rendering rather than at reset: the first episode is sampled before the adapter starts up."""
        if not self._scene_visuals_outdated:
            return
        self._scene_visuals_outdated = False
        randomized = self._visual_randomizations
        if not any(name in randomized for name in self.SCENE_VISUAL_RANDOMIZATIONS):
            return
        def rpy_deg_to_quat(rpy_deg : th.Tensor) -> th.Tensor:
            return ros_rpy_to_quaternion_xyzw_th(rpy_deg*(math.pi/180))
        link_ids = lambda link: self._adapter.get_links_ids([link])
        def light_ratios(name : str) -> th.Tensor | None:
            return self._visual_randomization(name).expand(self.num_envs,3) if name in randomized else None
        camera_offset = None
        if "camera_pos_m" in randomized or "camera_rot_deg" in randomized:
            camera_offset = (self._observation_camera,
                             self._visual_randomization("camera_pos_m") if "camera_pos_m" in randomized
                                else self._thzeros((self.num_envs,3)),
                             rpy_deg_to_quat(self._visual_randomization("camera_rot_deg") if "camera_rot_deg" in randomized
                                             else self._thzeros((self.num_envs,3))))
        self._adapter.alter_visuals(
            link_colors = ((link_ids(self._grasping_conf.grasping_init_args.target_object_link),
                            self._visual_randomization("object_color").unsqueeze(1))
                           if "object_color" in randomized else None),
            link_material_tints = ((link_ids(self._configuration.init_args.ground_link),
                                    self._visual_randomization("ground_tint").unsqueeze(1))
                                   if "ground_tint" in randomized else None),
            lights_rotation_quatxyzw = (rpy_deg_to_quat(th.cat([self._visual_randomization("light_tilt_deg"),
                                                                self._thzeros((self.num_envs,1))], dim=1))
                                        if "light_tilt_deg" in randomized else None),
            lights_intensity_ratios = light_ratios("light_intensity"),
            lights_ambient_ratios = light_ratios("light_ambient"),
            camera_offset = camera_offset)

    def _augment_gray_image(self, gray : th.Tensor) -> th.Tensor:
        """Apply the image augmentations to a grayscale image in [0,1], of shape (envs_num, H, W)."""
        randomized = self._visual_randomizations
        per_env = lambda name: self._visual_randomization(name).view(self.num_envs,1,1)
        if "image_gamma" in randomized:
            gray = gray.clamp(min=0.0).pow(per_env("image_gamma"))
        if "image_contrast" in randomized:
            gray = (gray-0.5)*per_env("image_contrast")+0.5
        if "image_brightness" in randomized:
            gray = gray+per_env("image_brightness")
        if "image_noise_std" in randomized:
            gray = gray+self._thrandn(size=gray.shape)*per_env("image_noise_std")
        return gray.clamp(0.0, 1.0)

    def _camera_modalities(self) -> tuple[bool,bool]:
        """Which (grayscale, depth) camera channels are observed.

        Grayscale is the default when depth is not requested, so that the previous behaviour
        (grayscale unless use_depth_cam) is preserved.
        """
        depth = self._grasping_conf.use_depth_cam
        gray = self._grasping_conf.use_gray_cam or not depth
        return gray, depth

    def _gripper_poses_from_fk(self, robot_data : RobotAdapterData) -> th.Tensor:
        """Gripper link poses, in the body frame, from forward kinematics on the measured joints.

        Without a simulation there is no ground-truth link state, so the poses are computed from the
        joint positions the robot reports, the same way LocomotionVecEnv does for the feet. The
        result is already body-relative, which is the frame the grasping state keeps.
        """
        if self.num_envs != 1:
            raise NotImplementedError(f"Gripper poses from forward kinematics are only implemented for a "
                                      f"single environment, but num_envs={self.num_envs}")
        tip_links = self._grasping_conf.grasping_init_args.manipulator_tip_links
        jpos = robot_data.vec_jstates_j_pveae[0,:,0]
        self._robot_model.set_joint_pose_by_names({jn[1]:jpos[i] for i,jn
                                                   in enumerate(self._configuration.joints_agent_controlled)})
        fk_poses = self._robot_model.get_frame_poses_xyzxyzw(self._configuration.main_body_link[1],
                                                             [l[1] for l in tip_links])
        return self._thtens([fk_poses[l[1]] for l in tip_links]).unsqueeze(0) # (1, ntips, 7)

    def _crop_to_obs(self, img : th.Tensor) -> th.Tensor:
        """Centered crop of a (vec, H, W, ...) image, as obs_camera_crop asks for."""
        if self._obs_camera_crop_rows_cols is None:
            return img
        rows, cols = self._obs_camera_crop_rows_cols
        return img[:, rows, cols]

    def _resize_to_obs(self, img_vhwc : th.Tensor) -> th.Tensor:
        """Resize a (vec, H, W, C) image to obs_camera_resolution_hw."""
        img = img_vhwc.permute(0, 3, 1, 2) # to (vec, C, H, W)
        img = th.nn.functional.interpolate(img,
                                            size=self._grasping_conf.obs_camera_resolution_hw,
                                            mode="bilinear",
                                            align_corners=False,
                                            antialias=True)
        return img.permute(0, 2, 3, 1) # back to (vec, H, W, C)

    def _rendering_to_gray(self, rgb_vhwc : th.Tensor) -> th.Tensor:
        """Grayscale in [0,1] of shape (vec, H, W) from a rendering of shape (vec, H, W, C)."""
        if not rgb_vhwc.dtype.is_floating_point:
            rgb_vhwc = rgb_vhwc.to(th.float32) / 255.0
        if self._published_camera_hw is not None:
            # A real camera's larger frame, brought to the render resolution the crop is defined on
            rgb_vhwc = th.nn.functional.interpolate(rgb_vhwc.permute(0, 3, 1, 2),
                                                    size=self._grasping_conf.obs_camera_render_resolution_hw,
                                                    mode="area").permute(0, 2, 3, 1)
        # getRenderings gives HWC RGB (vec, H, W, 3); the CAMERA field is a single plane, so
        # collapse RGB -> one grayscale channel.
        return self._resize_to_obs(self._crop_to_obs(rgb_vhwc))[..., :3] @ self._rgb_to_gray_w

    @staticmethod
    def _rendering_to_metric_depth(depth_vhwc : th.Tensor) -> th.Tensor:
        """Metric depth of shape (vec, H, W) from a depth rendering of shape (vec, H, W, C)."""
        if not depth_vhwc.dtype.is_floating_point:
            depth_vhwc = depth_vhwc.to(th.float32)/1000.0 # convert mm->m
        return depth_vhwc[...,0].to(th.float32)

    def _range_gate(self, depth_m : th.Tensor) -> th.Tensor:
        """Drop the measurements nearer than depth_range_m, as the camera's minimum distance would,
        and keep the farther ones at its maximum. NaN and -inf, a real camera's missing and too close
        measurements, become invalid as INVALID_DEPTH does; +inf, too far, becomes the maximum."""
        depth_min, depth_max = self._grasping_conf.grasping_init_args.depth_range_m
        measured = (depth_m >= depth_min) & (depth_m > INVALID_DEPTH) # False for NaN
        return th.where(measured, th.clamp(depth_m, max=depth_max), th.full_like(depth_m, INVALID_DEPTH))

    def _depth_to_obs(self, depth_m : th.Tensor) -> th.Tensor:
        """The processing both depth observations share, so they cannot drift apart."""
        # Validity-weighted resize: a plain interpolation would average the invalid
        # pixels together with the valid ones, dragging the depth around every hole
        # towards 0. Cropped after any degradation: the artifacts belong to the whole
        # sensor frame, and the occlusion shadows need the neighbours a crop would cut.
        if self._published_camera_hw is not None:
            # A real camera's larger frame, brought to the render resolution the crop is defined on. After the
            # range gate, which has turned +inf into the range maximum, so the weighted mean stays finite.
            depth_m = resize_depth_masked(depth_m, self._grasping_conf.obs_camera_render_resolution_hw)
        depth_m = resize_depth_masked(self._crop_to_obs(depth_m), self._grasping_conf.obs_camera_resolution_hw)
        # Normalized over depth_range_m. The range gate leaves every measurement strictly
        # positive, so a 0 is always INVALID_DEPTH. As float32 the range minimum also maps to
        # 0, as uint8 the measurements take the codes 1 to 255 and stay apart from invalid.
        depth_min, depth_max = self._grasping_conf.grasping_init_args.depth_range_m
        measured = depth_m > INVALID_DEPTH
        normalized = th.clamp((depth_m - depth_min)/(depth_max - depth_min), 0.0, 1.0)
        if self._grasping_conf.grasping_init_args.obs_depth_uint8:
            return th.where(measured, th.round(normalized*254) + 1, 0.0).to(th.uint8)
        return th.where(measured, normalized, 0.0)

    def _object_view_pixels(self, depth_m : th.Tensor) -> th.Tensor:
        """Number of pixels of the head camera's exact depth render, of shape (vec, H, W) in meters, that show the
        target object, as a (vec,) float tensor.

        The object is the box of the scaled cube. A pixel shows it when the ray through the pixel's centre hits the
        box and the render there is not nearer than the box by more than object_view_depth_tolerance_m: whatever is
        in front of the object hides it, the object's own faces do not. Only a window around the projection of the
        object's centre is checked (see _object_view_window_offsets). The poses are those of the rendered frame."""
        vec_size, H, W = depth_m.shape
        cam_pose, obj_pose = self._adapter.get_camera_view_poses(self._head_camera_name,
                                                                 [self._grasping_conf.grasping_init_args.target_object_link],
                                                                 use_delayed=True)
        obj_pose = obj_pose[:, 0]
        fx = self._object_view_fx
        cx, cy = (W-1)/2, (H-1)/2
        basis = th.eye(3, device=depth_m.device).unsqueeze(0).expand(vec_size, 3, 3)
        def rotation_matrix(quat_xyzw : th.Tensor) -> th.Tensor:
            return th.stack([th_quat_rotate(basis[:, i], quat_xyzw) for i in range(3)], dim=-1)
        obj_rot = rotation_matrix(obj_pose[:, 3:7])
        cam_rot = rotation_matrix(cam_pose[:, 3:7]) # optical frame: x right, y down, z forward
        cam2obj = obj_rot.transpose(1, 2) @ cam_rot
        cam_in_obj = (obj_rot.transpose(1, 2) @ (cam_pose[:, :3] - obj_pose[:, :3]).unsqueeze(-1)).squeeze(-1)
        obj_in_cam = (cam_rot.transpose(1, 2) @ (obj_pose[:, :3] - cam_pose[:, :3]).unsqueeze(-1)).squeeze(-1)
        in_front = obj_in_cam[:, 2] > 1e-3
        z = obj_in_cam[:, 2].clamp(min=1e-3)
        u0 = th.round(fx*obj_in_cam[:, 0]/z + cx).to(th.long)
        v0 = th.round(fx*obj_in_cam[:, 1]/z + cy).to(th.long)
        offs = self._object_view_window_offsets
        win = len(offs)
        uu = (u0.unsqueeze(1) + offs).unsqueeze(1).expand(vec_size, win, win) # columns
        vv = (v0.unsqueeze(1) + offs).unsqueeze(2).expand(vec_size, win, win) # rows
        in_image = (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H) & in_front.view(vec_size, 1, 1)
        # Rays with a unit z, so that the ray parameter is the depth along the optical axis, as the render's is
        rays = th.stack([(uu - cx)/fx, (vv - cy)/fx, th.ones((vec_size, win, win), device=depth_m.device)], dim=-1).to(depth_m.dtype)
        rays_obj = th.einsum("vij,vabj->vabi", cam2obj, rays)
        # Slab test against the box. A component near zero only needs to keep the ray inside or outside its slab,
        # which a tiny positive value does whatever the sign.
        half = (self._cube_base_size/2*self._object_scales_xyz()).view(vec_size, 1, 1, 3)
        origin = cam_in_obj.view(vec_size, 1, 1, 3)
        rays_obj = th.where(rays_obj.abs() < 1e-9, th.full_like(rays_obj, 1e-9), rays_obj)
        t1 = (-half - origin)/rays_obj
        t2 = ( half - origin)/rays_obj
        t_near = th.minimum(t1, t2).amax(dim=-1)
        t_far = th.maximum(t1, t2).amin(dim=-1)
        hits = (t_far >= t_near) & (t_near > 0)
        rendered = depth_m[th.arange(vec_size, device=depth_m.device).view(vec_size, 1, 1), vv.clamp(0, H-1), uu.clamp(0, W-1)]
        tolerance = self._grasping_conf.grasping_init_args.object_view_depth_tolerance_m
        visible = in_image & hits & (rendered >= t_near - tolerance)
        return visible.sum(dim=(1, 2)).to(self._obs_dtype)

    def _get_adapter_data_raw(self):
        super_adapter_data =  super()._get_adapter_data_raw()
        num_gripper_links = len(self._grasping_conf.grasping_init_args.manipulator_tip_links)
        num_feet = len(self._grasping_conf.grasping_init_args.feet_bottom_links)
        # The links are ordered as [target_object] + manipulator_tip_links + feet_bottom_links (see _build),
        # the object being monitored whenever its pose or its velocity comes from the adapter
        link_ids = self._obj_and_gripper_and_feetbottom_link_ids
        feet_start = 1 + num_gripper_links
        links_state = None
        if self._link_velocities_from_adapter:
            links_state = self._adapter.getLinksState(link_ids, use_com_pose=False)
            current_object_linvel_angvel = links_state[:,0, 7:13]
            current_gripper_linvel_angvel = links_state[:,1:feet_start, 7:13]
            current_feetbottom_linvel_angvel = links_state[:,feet_start:, 7:13]
        else:
            # Link velocities are not measured (as in LocomotionVecEnv's feet fallback)
            current_object_linvel_angvel = self._thzeros((self.num_envs, 6))
            current_gripper_linvel_angvel = self._thzeros((self.num_envs, num_gripper_links, 6))
            current_feetbottom_linvel_angvel = self._thzeros((self.num_envs, num_feet, 6))
        if self._object_pose_from_adapter and super_adapter_data.vec_bodystates_13 is None:
            # Without the body pose (a real robot) the poses are taken as already relative to the body (see
            # _get_new_instantaneous_state): the gripper comes from forward kinematics, and only the object is
            # asked to the adapter, in the main body frame, so that an adapter holding it in another frame
            # refuses instead of passing a world pose as body-relative.
            current_gripper_poses = self._gripper_poses_from_fk(super_adapter_data)
            current_object_pose = self._adapter.getLinksPose(self._object_link_id, use_com_pose=False,
                                                             reference_frame=self._configuration.main_body_link[1])[:,0]
        elif self._object_pose_from_adapter:
            poses = (links_state[..., :7] if links_state is not None
                     else self._adapter.getLinksPose(link_ids, use_com_pose=False))
            current_object_pose = poses[:,0]
            current_gripper_poses = poses[:,1:feet_start]
        else:
            # The gripper comes from forward kinematics, and the object pose is the placeholder
            current_gripper_poses = self._gripper_poses_from_fk(super_adapter_data)
            current_object_pose = self._thtens(self._obj_pose_placeholder).unsqueeze(0).expand(self.num_envs,7)

        # Feet-vs-ground contact, used to gate the feet-slip penalty. check_colliding_links returns one column
        # per monitored pair, ordered as feet_contact_links, which must align 1:1 with feet_bottom_links.
        if is_full_simulation(self._adapter):
            collisions = self._adapter.check_colliding_links() # (vec_size, nfeet+ngripperpairs+ngripperpairs+nknees)
            gripper_pairs_end = self._num_feet_collision_pairs+self._num_gripper_collision_pairs
            manipulator_pairs_end = gripper_pairs_end+self._num_gripper_collision_pairs
            feet_touching_ground = collisions[:, :self._num_feet_collision_pairs]
            gripper_touching_object = collisions[:, self._num_feet_collision_pairs:gripper_pairs_end]
            manipulator_touching_ground = collisions[:, gripper_pairs_end:manipulator_pairs_end]
            knees_pairs_end = manipulator_pairs_end+self._num_knee_collision_pairs
            knees_touching_ground = collisions[:, manipulator_pairs_end:knees_pairs_end]
            if self._grasping_conf.grasping_init_args.spawn_table:
                # Touching the table counts as touching the ground: the arm must not lean on either
                manipulator_touching_table = collisions[:, knees_pairs_end:knees_pairs_end+self._num_gripper_collision_pairs]
                manipulator_touching_ground = th.maximum(manipulator_touching_ground, manipulator_touching_table)
            if self._self_collision_col is not None:
                self_touching = collisions[:, self._self_collision_col:self._self_collision_col+1]
            else:
                self_touching = self._thzeros((self.num_envs, 1))
        else:
            self_touching = self._thzeros((self.num_envs, 1))
            feet_touching_ground = self._thzeros((self.num_envs, self._num_feet_collision_pairs))
            gripper_touching_object = self._thzeros((self.num_envs, self._num_gripper_collision_pairs))
            manipulator_touching_ground = self._thzeros((self.num_envs, self._num_gripper_collision_pairs))
            knees_touching_ground = self._thzeros((self.num_envs, self._num_knee_collision_pairs))
        if self._num_knee_collision_pairs == 0:
            knees_touching_ground = self._thzeros((self.num_envs, 1)) # the knees state has one column at least
        # ggLog.info(f"feet_touching_ground = {feet_touching_ground}")
        # ggLog.info(f"current_feetbottom_linvel_angvel = {current_feetbottom_linvel_angvel}")

        if self._grasping_conf.grasping_init_args.observe_camera:
            gray_enabled, depth_enabled = self._camera_modalities()
            self._apply_scene_visuals()
            # One call renders both modalities in a single pass when both are enabled: mjx.render()
            # produces the color and the depth buffer together.
            renderings = self._adapter.get_camera_images([self._observation_camera],
                                                         rgb = gray_enabled,
                                                         depth = depth_enabled or self._grasping_conf.grasping_init_args.object_position_needs_view,
                                                         use_delayed = self._delayed_camera)
            self._update_camera_frame_age(renderings.times[:, 0])
            want_unaltered_gray = self._grasping_conf.grasping_init_args.privileged_unaltered_camera
            want_unaltered_depth = self._grasping_conf.privileged_unaltered_depth
            unaltered_renderings = renderings
            if ((want_unaltered_gray or want_unaltered_depth)
                    and any(name in self._visual_randomizations for name in self.SCENE_VISUAL_RANDOMIZATIONS)):
                # With obs_camera_fps, the same frame the observed images show and not the current state
                unaltered_renderings = self._adapter.get_original_visuals_camera_images([self._observation_camera],
                                                                                        rgb = want_unaltered_gray,
                                                                                        depth = want_unaltered_depth,
                                                                                        use_delayed = self._delayed_camera)
            if gray_enabled:
                gray_image = self._rendering_to_gray(renderings.rgb[0])
                # Back in [0,255], matching the uint8 substate
                obs_gray_image = (self._augment_gray_image(gray_image)*255).to(self._obs_dtype)
                obs_unaltered_gray_image = None
                if want_unaltered_gray:
                    if unaltered_renderings is not renderings:
                        gray_image = self._rendering_to_gray(unaltered_renderings.rgb[0])
                    obs_unaltered_gray_image = (gray_image*255).to(self._obs_dtype)
            else:
                obs_gray_image = None
                obs_unaltered_gray_image = None
            if depth_enabled:
                metric_depth = self._rendering_to_metric_depth(renderings.depth[0])
                measured_depth = metric_depth
                if "depth_scale" in self._visual_randomizations:
                    measured_depth = metric_depth*self._visual_randomization("depth_scale").view(self.num_envs,1,1)
                if self._grasping_conf.depth_stereo_sim is not None:
                    degraded_depth = stereo_depth_degradation(measured_depth, self._grasping_conf.depth_stereo_sim)
                    measured_depth = th.where(self._grasping_episode_config.depth_degraded.view(self.num_envs,1,1) > 0,
                                              degraded_depth, measured_depth)
                # The range gate comes after the degradation, which has to see the whole scene as the
                # real matcher does: a surface nearer than the range still casts its occlusion shadow.
                obs_depth_image = self._depth_to_obs(self._range_gate(measured_depth))
                obs_unaltered_depth_image = None
                if want_unaltered_depth:
                    if unaltered_renderings is not renderings:
                        metric_depth = self._rendering_to_metric_depth(unaltered_renderings.depth[0])
                    obs_unaltered_depth_image = self._depth_to_obs(self._range_gate(metric_depth))
            else:
                obs_depth_image = None
                obs_unaltered_depth_image = None
        else:
            obs_gray_image = None
            obs_depth_image = None
            obs_unaltered_depth_image = None
            obs_unaltered_gray_image = None

        object_view_pixels = None
        if self._grasping_conf.grasping_init_args.object_position_needs_view:
            # The exact depth, without the degradations of the observed one: the frame the observation shows when
            # the camera is observed, a render of the head camera otherwise
            if self._grasping_conf.grasping_init_args.observe_camera:
                view_depth = renderings.depth[0]
            else:
                view_depth = self._adapter.get_camera_images([self._head_camera_name], rgb=False, depth=True,
                                                             use_delayed=self._delayed_camera).depth[0]
            object_view_pixels = self._object_view_pixels(self._rendering_to_metric_depth(view_depth))
        delayed_object_pos = None
        if self._delayed_object_view:
            # Where the object was relative to the body at the capture of the frame the view is judged on
            delayed_object_body_poses = self._adapter.getLinksPose(self._delayed_view_link_ids, use_delayed=True)
            delayed_body_pose = delayed_object_body_poses[:, 1]
            delayed_object_pos = th_quat_rotate(delayed_object_body_poses[:, 0, :3] - delayed_body_pose[:, :3],
                                                th_quat_conj(delayed_body_pose[:, 3:7]))
        located_object_pos = None
        if self._grasping_conf.grasping_init_args.object_position_from_red_cube:
            located_object_pos, object_view_pixels = self._locate_red_cube()

        if self._grasping_conf.grasping_init_args.blind_episodes_ratio > 0:
            sighted = (1-self._grasping_episode_config.blind).view(self.num_envs,1,1)
            if object_view_pixels is not None:
                object_view_pixels = object_view_pixels*sighted.view(self.num_envs)
            if obs_gray_image is not None:
                obs_gray_image = obs_gray_image*sighted
            if obs_depth_image is not None:
                obs_depth_image = obs_depth_image*sighted
            if obs_unaltered_gray_image is not None:
                obs_unaltered_gray_image = obs_unaltered_gray_image*sighted
            if obs_unaltered_depth_image is not None:
                obs_unaltered_depth_image = obs_unaltered_depth_image*sighted

        return GraspAdapterData(robot_data = super_adapter_data,
                                current_object_pose = current_object_pose,
                                current_gripper_poses = current_gripper_poses,
                                current_object_linvel_angvel = current_object_linvel_angvel,
                                current_gripper_linvel_angvel = current_gripper_linvel_angvel,
                                current_feetbottom_linvel_angvel = current_feetbottom_linvel_angvel,
                                feet_touching_ground = feet_touching_ground,
                                gripper_touching_object = gripper_touching_object,
                                manipulator_touching_ground = manipulator_touching_ground,
                                knees_touching_ground = knees_touching_ground,
                                self_touching = self_touching,
                                obs_gray_image = obs_gray_image,
                                obs_depth_image = obs_depth_image,
                                obs_unaltered_depth_image = obs_unaltered_depth_image,
                                obs_unaltered_gray_image = obs_unaltered_gray_image,
                                object_view_pixels = object_view_pixels,
                                located_object_pos = located_object_pos,
                                delayed_object_pos = delayed_object_pos)

    def _update_camera_frame_age(self, frame_times : th.Tensor) -> None:
        """Set cam_frame_age from the sim times of the frames just fetched, shape (vec,): the env time elapsed since
        their capture."""
        self._camera_frame_age = (self._adapter.getEnvTimeFromStartup() - frame_times).to(self._camera_frame_age)

    def _locate_red_cube(self) -> tuple[th.Tensor, th.Tensor]:
        """Position of the red cube relative to the main body, as red_cube_locator finds it in the head camera's latest
        RGB-D frame, shape (1, 3), and the number of pixels it was found from, shape (1,). Both are zero when it is not
        found. See object_position_from_red_cube."""
        if self._red_cube_camera is None:
            info = self._adapter.get_camera_info(self._head_camera_name)
            if info.rgb_channels != 3 or not info.has_depth:
                raise RuntimeError(f"object_position_from_red_cube needs color and depth from camera '{self._head_camera_name}', "
                                   f"but it is published with rgb_channels={info.rgb_channels}, has_depth={info.has_depth}")
            # Fixed to the body, so the pose relative to it does not depend on the joints
            cam_pose = self._robot_model.get_frame_poses_xyzxyzw(self._configuration.main_body_link[1],
                                                                 [KYON_HEAD_CAMERA_FRAME])[KYON_HEAD_CAMERA_FRAME]
            self._red_cube_camera = (info.intrinsics, cam_pose)
            ggLog.info(f"locating the red cube in camera '{self._head_camera_name}' ({info.width}x{info.height}, "
                       f"{info.intrinsics}), at {cam_pose.round(4).tolist()} from {self._configuration.main_body_link[1]}")
        intrinsics, cam_pose = self._red_cube_camera
        renderings = self._adapter.get_camera_images([self._head_camera_name], rgb=True, depth=True)
        if not self._grasping_conf.grasping_init_args.observe_camera:
            self._update_camera_frame_age(renderings.times[:, 0])
        rgb = renderings.rgb[0][0].cpu().numpy()
        depth_m = renderings.depth[0][0, :, :, 0].cpu().numpy()
        cube_size = self._cube_base_size*float(self._object_scales_xyz()[0].mean())
        found = locate_red_cube(rgb, depth_m, intrinsics.fx, intrinsics.fy, intrinsics.cx, intrinsics.cy,
                                cam_pose_xyzxyzw=cam_pose, cube_size=cube_size)
        if found is None:
            return self._thzeros((1, 3)), self._thzeros((1,))
        position, pixels = found
        return self._thtens(position).view(1, 3), self._thtens([float(pixels)])

    @override
    def _get_new_instantaneous_state(self, adapter_data):
        super_adapter_data                = adapter_data.robot_data
        current_object_pose               = adapter_data.current_object_pose
        current_gripper_poses             = adapter_data.current_gripper_poses
        current_object_linvel_angvel      = adapter_data.current_object_linvel_angvel
        current_gripper_linvel_angvel     = adapter_data.current_gripper_linvel_angvel
        current_feetbottom_linvel_angvel  = adapter_data.current_feetbottom_linvel_angvel
        feet_touching_ground              = adapter_data.feet_touching_ground
        gripper_touching_object           = adapter_data.gripper_touching_object
        manipulator_touching_ground       = adapter_data.manipulator_touching_ground
        knees_touching_ground             = adapter_data.knees_touching_ground
        self_touching                     = adapter_data.self_touching
        obs_gray_image                    = adapter_data.obs_gray_image
        obs_depth_image                   = adapter_data.obs_depth_image
        new_inst_state = super()._get_new_instantaneous_state(super_adapter_data)

        # Apply the per-link transforms (expressed in each gripper link frame) before
        # averaging the link positions. This allows moving the reference points, e.g. to
        # the middle of the fingertips instead of the link origin reported by the robot.
        # Each link has the same number of transforms: averaging the k-th one of every link gives
        # the gripper's k-th point, and the gripper position is the average of the points.
        vec_size = current_gripper_poses.shape[0]
        num_gripper_links = current_gripper_poses.shape[1]
        num_gripper_points = self._grasping_conf.gripper_link_transforms.shape[1]
        link_pos = current_gripper_poses[:,:,:3]
        link_quat = current_gripper_poses[:,:,3:7]
        transforms = self._grasping_conf.gripper_link_transforms.unsqueeze(0).expand(vec_size, num_gripper_links, num_gripper_points, 7)
        link_quat_per_point = link_quat.unsqueeze(2).expand(vec_size, num_gripper_links, num_gripper_points, 4)
        # transform translations expressed in world frame, (vec_size, links, points, 3)
        link_offset_world = th_quat_rotate(transforms[...,:3].reshape(-1,3),
                                           link_quat_per_point.reshape(-1,4)).view(vec_size, num_gripper_links, num_gripper_points, 3)
        gripper_points = (link_pos.unsqueeze(2) + link_offset_world).mean(dim=1) # (vec_size, points, 3)

        gripper_pos = gripper_points.mean(dim=1)
        # For now just take the first gripper link's orientation as the gripper orientation, averaging can be weird if the
        # gripper is closed and the fingers are in contact with the object, resulting in noisy orientations
        gripper_quat = quat_mul_xyzw(link_quat[:,0], transforms[:,0,0,3:7])
        current_gripper_pose = th.cat([gripper_pos, gripper_quat], dim=1)
        # Velocity of the transformed (rigidly-attached) point: v_point = v_link + omega x r, with each
        # link's r being the average of its points. The angular velocity is unchanged by a rigid offset.
        link_linvel = current_gripper_linvel_angvel[:,:,:3]
        link_angvel = current_gripper_linvel_angvel[:,:,3:6]
        transformed_link_linvel = link_linvel + th.linalg.cross(link_angvel, link_offset_world.mean(dim=2), dim=-1)
        gripper_linvel = transformed_link_linvel.mean(dim=1)
        gripper_angvel = link_angvel.mean(dim=1)

        if super_adapter_data.vec_bodystates_13 is not None:
            # The object cannot be below the ground. Only for world poses: body-relative ones (no body pose)
            # have the object below the body, at a negative z.
            current_object_pose = current_object_pose.clamp(min=self._thtens([float('-inf'), float('-inf'), 0.0,
                                                                              float('-inf'), float('-inf'), float('-inf'), float('-inf')]))

        # ggLog.info(f"current_object_pose = {current_object_pose}")
        # ggLog.info(f"current_gripper_pose = {current_gripper_pose}")
        # Express the object/goal/gripper poses in the robot's body reference frame (the same frame
        # used for the extrinsic body-relative quantities), so they are seen relative to the robot:
        # the position is rotated into the body frame and the orientation is made relative to it.
        # vec_bodystates_13 (body pose+vel) comes from the base RobotVecEnv adapter data.
        # The same rigid transform is applied to all three, so the reward distances are unchanged.
        def _pose_to_frame(pose_v7, frame_pose_v7):
            conj_frame_quat = th_quat_conj(frame_pose_v7[:, 3:7])
            pos_rel  = th_quat_rotate(pose_v7[:, :3] - frame_pose_v7[:, :3], conj_frame_quat)
            quat_rel = quat_mul_xyzw(conj_frame_quat, pose_v7[:, 3:7])
            return th.cat([pos_rel, quat_rel], dim=1)
        body_state_13 = super_adapter_data.vec_bodystates_13
        if body_state_13 is None:
            # Adapters without a body pose (real robots) give the object and gripper poses already
            # body-relative. The body-relative goal, used by the rewards, is then taken with the body at
            # the pose it has at the start of the episode.
            ep_body_pose = self._current_episode_config.vec_body_pose_xyzxyzw
            goal_pose    = _pose_to_frame(self._goal_to_world(self._grasping_episode_config.goal_object_pose, ep_body_pose),
                                          ep_body_pose)
            object_pose  = current_object_pose
            gripper_pose = current_gripper_pose
            world_object_pose = th.cat([ep_body_pose[:, :3] + th_quat_rotate(object_pose[:, :3].expand(vec_size, 3), ep_body_pose[:, 3:7]),
                                        quat_mul_xyzw(ep_body_pose[:, 3:7], object_pose[:, 3:7].expand(vec_size, 4))], dim=1)
            object_pos_in_goal_frame = self._world_to_goal(world_object_pose, ep_body_pose)[:, :3]
        else:
            body_pose = body_state_13[:, :7]
            goal_pose    = _pose_to_frame(self._goal_to_world(self._grasping_episode_config.goal_object_pose, body_pose),
                                          body_pose)
            object_pose  = _pose_to_frame(current_object_pose, body_pose)
            gripper_pose = _pose_to_frame(current_gripper_pose, body_pose)
            object_pos_in_goal_frame = self._world_to_goal(current_object_pose, body_pose)[:, :3]
        new_grasping_state = {self.GRASPING_POSES.GOAL_POSE   : goal_pose.expand(self.num_envs,7),
                              self.GRASPING_POSES.OBJECT_POSE : object_pose.expand(self.num_envs,7),
                              self.GRASPING_POSES.ABS_OBJECT_POSE : current_object_pose.expand(self.num_envs,7),
                              self.GRASPING_POSES.INITIAL_OBJ_POSE : self._grasping_episode_config.initial_object_pose.expand(self.num_envs,7),
                              self.GRASPING_POSES.GRIPPER_POSE : gripper_pose.expand(self.num_envs,7)}
        new_inst_state[self.STATE_GRASPING] = new_grasping_state
        x_axis = self._thtens([1.0, 0.0, 0.0]).expand(self.num_envs, 3)
        y_axis = self._thtens([0.0, 1.0, 0.0]).expand(self.num_envs, 3)
        def _rot_axes(quat_xyzw):
            quat_xyzw = quat_xyzw.expand(self.num_envs, 4)
            return th_quat_rotate(x_axis, quat_xyzw), th_quat_rotate(y_axis, quat_xyzw)
        grasp_init_args = self._grasping_conf.grasping_init_args
        if grasp_init_args.object_position_needs_view or grasp_init_args.object_position_from_red_cube:
            # Held relative to the body while the object is not seen, as the robot holds its last detection
            # without odometry: the held value does not follow the body's motion
            if grasp_init_args.object_position_from_red_cube:
                # The locator applies its own minimum of pixels
                self._object_in_view = (adapter_data.object_view_pixels > 0).to(self._obs_dtype)
                seen_object_pos = adapter_data.located_object_pos
                if self._object_pose_from_adapter:
                    # Against the pose the adapter reports, e.g. the simulator's through simpleposes
                    self._located_object_err = th.where(self._object_in_view > 0,
                                                        th.linalg.norm(seen_object_pos - object_pose[:, :3], dim=1),
                                                        -th.ones_like(self._located_object_err))
            else:
                self._object_in_view = (adapter_data.object_view_pixels >=
                                        grasp_init_args.object_view_min_pixels).to(self._obs_dtype)
                seen_object_pos = (adapter_data.delayed_object_pos if adapter_data.delayed_object_pos is not None
                                   else object_pose[:, :3].expand(self.num_envs, 3))
            self._last_seen_object_pos = th.where(self._object_in_view.unsqueeze(1) > 0,
                                                  seen_object_pos,
                                                  self._last_seen_object_pos)
            viewed_object_pos = self._last_seen_object_pos
        else:
            viewed_object_pos = object_pose[:, :3]
        object_rot_x, object_rot_y = _rot_axes(object_pose[:, 3:7])
        initial_obj_pose = self._grasping_episode_config.initial_object_pose.expand(self.num_envs,7)
        initial_obj_rot_x, initial_obj_rot_y = _rot_axes(initial_obj_pose[:, 3:7])
        gripper_rot_x, gripper_rot_y = _rot_axes(gripper_pose[:, 3:7])
        new_inst_state[self.STATE_GRASPING_OBS] = {self.GRASPING_OBS.GOAL_POS          : self._grasping_episode_config.goal_object_pose[:, :3].expand(self.num_envs,3),
                                                   self.GRASPING_OBS.OBJECT_POS        : object_pose[:, :3].expand(self.num_envs,3),
                                                   self.GRASPING_OBS.OBJECT_ROT_X      : object_rot_x,
                                                   self.GRASPING_OBS.OBJECT_ROT_Y      : object_rot_y,
                                                   self.GRASPING_OBS.INITIAL_OBJ_POS   : initial_obj_pose[:, :3],
                                                   self.GRASPING_OBS.INITIAL_OBJ_ROT_X : initial_obj_rot_x,
                                                   self.GRASPING_OBS.INITIAL_OBJ_ROT_Y : initial_obj_rot_y,
                                                   self.GRASPING_OBS.GRIPPER_POS       : gripper_pose[:, :3].expand(self.num_envs,3),
                                                   self.GRASPING_OBS.GRIPPER_ROT_X     : gripper_rot_x,
                                                   self.GRASPING_OBS.GRIPPER_ROT_Y     : gripper_rot_y,
                                                   self.GRASPING_OBS.VIEWED_OBJECT_POS : viewed_object_pos.expand(self.num_envs,3),
                                                   self.GRASPING_OBS.OBJECT_POS_IN_GOAL_FRAME : object_pos_in_goal_frame.expand(self.num_envs,3)}
        if self._viewed_object_history:
            new_inst_state[self.STATE_VIEWED_OBJECT] = {self.VIEWED_OBJECT.POS : viewed_object_pos.expand(self.num_envs,3)}
        if body_state_13 is None:
            gripper_points_body = gripper_points # already body-relative, as the gripper pose
        else:
            gripper_points_body = th_quat_rotate((gripper_points - body_state_13[:, :3].unsqueeze(1)).reshape(-1,3),
                                                 th_quat_conj(body_state_13[:, 3:7]).unsqueeze(1).expand(vec_size, num_gripper_points, 4).reshape(-1,4)
                                                 ).view(vec_size, num_gripper_points, 3)
        new_inst_state[self.STATE_GRIPPER_POINTS] = {p : gripper_points_body[:,p].expand(self.num_envs,3) for p in self.GRIPPER_POINTS}
        new_inst_state[self.STATE_OBJECT_LIFT] = {self.OBJECT_LIFT.LIFT : self._object_lift(current_object_pose).view(self.num_envs,1).to(self._obs_dtype)}

        new_grasping_velocities = {self.GRASPING_VELOCITIES.OBJECT_LINVEL: current_object_linvel_angvel[:, :3].expand(self.num_envs,3),
                                   self.GRASPING_VELOCITIES.OBJECT_ANGVEL: current_object_linvel_angvel[:, 3:6].expand(self.num_envs,3),
                                   self.GRASPING_VELOCITIES.GRIPPER_LINVEL: gripper_linvel.expand(self.num_envs,3),
                                   self.GRASPING_VELOCITIES.GRIPPER_ANGVEL: gripper_angvel.expand(self.num_envs,3)}
        new_inst_state[self.STATE_GRASPING_VELOCITIES] = new_grasping_velocities

        # Horizontal feet velocity, along the axes of the body's heading frame, plus the ground-contact flag. The slip
        # penalty uses only its norm (as LocomotionVecEnv does), which is the same as in the world frame.
        feet_linvel = current_feetbottom_linvel_angvel[:, :, :3] # (vec_size, nfeet, 3)
        _, heading_quat = self._heading_frame(self._current_episode_config.vec_body_pose_xyzxyzw if body_state_13 is None
                                              else body_state_13[:, :7])
        feet_linvel_xy = th_quat_rotate(feet_linvel.reshape(-1, 3),
                                        th_quat_conj(heading_quat).unsqueeze(1).expand(feet_linvel.shape[0], feet_linvel.shape[1], 4).reshape(-1, 4)
                                        ).view(feet_linvel.shape)[:, :, :2] # (vec_size, nfeet, 2)
        new_inst_state[self.STATE_FEET] = {self.FEET.FEET_VEL_X:     feet_linvel_xy[:, :, 0].expand(self.num_envs, -1),
                                           self.FEET.FEET_VEL_Y:     feet_linvel_xy[:, :, 1].expand(self.num_envs, -1),
                                           self.FEET.FEET_ON_GROUND: feet_touching_ground.to(self._obs_dtype).expand(self.num_envs, -1)}
        new_inst_state[self.STATE_GRIPPER] = {self.GRIPPER.OBJECT_CONTACT:
                                              gripper_touching_object.to(self._obs_dtype).expand(self.num_envs, -1),
                                              self.GRIPPER.GROUND_CONTACT:
                                              manipulator_touching_ground.to(self._obs_dtype).expand(self.num_envs, -1)}
        new_inst_state[self.STATE_KNEES] = {self.KNEES.GROUND_CONTACT: knees_touching_ground.to(self._obs_dtype).expand(self.num_envs, -1)}
        new_inst_state[self.STATE_SELF_COLLISION] = {self.SELF_COLLISION.CONTACT: self_touching.to(self._obs_dtype).expand(self.num_envs, -1)}

        if obs_gray_image is not None:
            new_inst_state[self.STATE_CAMERA] = {self.CAMERA_FIELDS.IMAGE: obs_gray_image}
        if obs_depth_image is not None:
            new_inst_state[self.STATE_DEPTH] = {self.CAMERA_FIELDS.IMAGE: obs_depth_image}
        if adapter_data.obs_unaltered_depth_image is not None:
            new_inst_state[self.STATE_DEPTH_UNALTERED] = {self.CAMERA_FIELDS.IMAGE: adapter_data.obs_unaltered_depth_image}
        if adapter_data.obs_unaltered_gray_image is not None:
            new_inst_state[self.STATE_CAMERA_UNALTERED] = {self.CAMERA_FIELDS.IMAGE: adapter_data.obs_unaltered_gray_image}
        if self._grasping_conf.grasping_init_args.blind_episodes_ratio > 0:
            new_inst_state[self.STATE_BLIND] = {self.BLIND.BLIND: self._grasping_episode_config.blind.view(self.num_envs,1).to(self._obs_dtype)}
        if self._grasping_conf.grasping_init_args.drop_command:
            new_inst_state[self.STATE_DROP] = {self.DROP.DROP: self._grasping_episode_config.drop.view(self.num_envs,1).to(self._obs_dtype)}
        if len(self._visual_randomizations) > 0:
            # constant within an episode: refreshed by _set_current_ep_config, not recomputed here
            new_inst_state[self.STATE_VISUAL_RANDOMIZATIONS] = self._visual_randomization_state_vec.unsqueeze(1)
        return new_inst_state





    @staticmethod
    def _flattened_penalty_reward(x, max_rew, exponent : float, flattening_scale : float):
        """A penalty produced by raising abs(x) at the power of exponent, and flattening it with
            a flipped exponential, scaled with flattening_scale. With exponent=15 and
            flattening_scale=0.1 results in an x^1.5 that is quite flat below 0.1.
            This then is squashed with a tanh to be under max_rew.
            In formulas (not squashed): x^exponent * (-e^(-x^2/flattening_scale)+1)
        """
        return th.tanh((th.mean(th.pow(th.abs(x),exponent)*(1-th.exp(-(x/flattening_scale)**2)), dim=1))/max_rew)*max_rew

    @staticmethod
    def _penalty_reward(x, max_rew, exponent : float):
        """A penalty produced by raising abs(x) at the power of exponent, and squashing
            it with a tanh to be under max_rew.
        """
        return th.tanh(th.mean(th.pow(th.abs(x),exponent),dim=1)/max_rew)*max_rew


    @override
    def compute_rewards(self,   state : dict[str,th.Tensor],
                                sub_rewards_return : dict[str,th.Tensor] | None = None) -> th.Tensor:
        if sub_rewards_return is None:
            sub_rewards_return = {}
        if self._configuration.init_args.just_health_reward:
            sub_rewards_return.update(self._fixed_sub_rewards)
            return self._fixed_reward
        record_region_start("GraspVecEnv.compute_rewards")
        rewards, sub_rewards_dict = self._compute_rewards(state) # Avoid input mutation for compiled function
        sub_rewards_return.update(sub_rewards_dict)
        record_region_end("GraspVecEnv.compute_rewards")
        return rewards

    @adarl.utils.utils.th_compile_ext(copy_outs=True, mode="max-autotune",
                                      fullgraph=True,
                                    #   skip_eval_unsafe_warmup=100, skip_eval_unsafe_manual_arg_guard=0,
                                      disable=disable_compile)
    def _compute_rewards(self,   state : dict[str,th.Tensor]) -> tuple[th.Tensor, dict[str,th.Tensor]]:
        record_time("GraspVecEnv.compute_rewards: start")
        sub_rewards_return = {}
        max_rew = self._configuration.reward_penalties_max
        current_state_internal = state[self.STATE_INTERNAL][:, 0,:,0]
        curr_state_extr_vec =    state[self.STATE_EXTRINSIC][:, 0,:,0]
        state_action_raw_vec = state[self.STATE_ACT_RAW_HIST]
        state_stats_v_h_j_minmaxavgstd_pvaeep = state[self.STATE_JOINT_STEP_STATS].view(self.num_envs, 1, -1, 4, 6)
        last_step_dt = current_state_internal[:,self.INTERNAL_FIELDS.LAST_STEP_DT].view((self.num_envs,))
        record_time("GraspVecEnv.compute_rewards: state unpack")

        lims = self._state_helper.sub_helpers[self.STATE_ROBOT].get_limits()
        normhoming = normalize(self._configuration.homing_ctrl_joints_position, lims[0,:,0], lims[1,:,0])
        state_robot = state[self.STATE_ROBOT]
        state_robot_norm        = self._state_helper.sub_helpers[self.STATE_ROBOT].normalize(state_robot, warn_limits_violation=False)
        longterm_stats_pos_norm = self._state_helper.sub_helpers[self.STATE_JOINT_LONGTERM_STATS].normalize(state[self.STATE_JOINT_LONGTERM_STATS],
                                                                                                      warn_limits_violation=False)
        joints_num = state_robot_norm.size()[2]
        norm_posstathomingdiff    = longterm_stats_pos_norm[:,0,0] - normhoming
        actdiff             = th.flatten((state_action_raw_vec[:,0] - state_action_raw_vec[:,1])/2, start_dim=1) # divide by 2 to keep it in [-1,1]
        prev_actdiff        = th.flatten((state_action_raw_vec[:,1] - state_action_raw_vec[:,2])/2, start_dim=1)
        act_acc             = (actdiff - prev_actdiff)/2
        state_robot_safenorm = self._state_helper.sub_helpers[self.STATE_ROBOT].normalize(state_robot, self._safety_limits, warn_limits_violation=False)
        state_robot_ctrlnorm = self._state_helper.sub_helpers[self.STATE_ROBOT].normalize(state_robot, self._ctrl_limits, warn_limits_violation=False)
        position_ctrlnorm   = state_robot_ctrlnorm[:,0,:,0]

        record_time("GraspVecEnv.compute_rewards: state normalization")

        # ---------------- JOINT-LEVEL PENALTIES ----------------

        reward_position         = joint_penalty_reward(norm_posstathomingdiff,max_rew=max_rew, exponent=2.0)
        reward_actdiff          = joint_penalty_reward(actdiff,max_rew=1, exponent=2, presquash_factor=10)
        reward_actacc           = joint_penalty_reward(act_acc,max_rew=1, exponent=2, presquash_factor=100)
        reward_position_limit   = joint_penalty_reward(position_ctrlnorm,max_rew=1,exponent=50)

        avg_cmd_torque = state_stats_v_h_j_minmaxavgstd_pvaeep[:,0,:,2,3] # average torque of each joint over the simulation substeps
        avg_mechanical_power = state_stats_v_h_j_minmaxavgstd_pvaeep[:,0,:,2,5] # average power of each joint over the simulation substeps
        reward_power = norm_penalty(avg_mechanical_power, norm=1.0, power=1.0, squash_max=100000.0,
                                    squash_smoothness=4.0)/joints_num
        # We try to make it so that the cmdtorque reward expresses roughly the
        # motor copper power losses.
        # Following this logic
        # - K_t represents the "motor torque constant", in Nm/A, the ratio between torque and current, tau = K_t * I
        # - R   represents the "motor resistance", in Ohms, the ratio between voltage and current, so Power = I^2*R = (tau/K_t)^2 * R
        # - K_m represents the "motor constant", in Nm/sqrt(W), K_m = K_t/sqrt(R), so Power = (tau/K_m)^2
        # With this the L2 norm becomes the total copper loss of the motors, in W, same scale as the power reward
        K_m = 2.5 # reasonable froma B1-kyon sized quadruped, maybe, can be compensated by the reward weight
        if self._joint_torque_weights_sqrt is not None:
            # Each joint's squared torque weighted by reward_joint_torque_joint_weights
            avg_cmd_torque = avg_cmd_torque*self._joint_torque_weights_sqrt
        reward_cmdtorque = norm_penalty(avg_cmd_torque/K_m, norm=2.0, power=2.0, squash_max=100000.0,
                                        squash_smoothness=4.0)/joints_num

        record_time("GraspVecEnv.compute_rewards: joint-level penalties")

        # ---------------- SAFETY TRIGGERED REWARD ----------------
        # This is a penalty for triggering safety mechanisms
        safety_triggered = th.logical_or(state[self.STATE_INTERNAL][:,0,self.INTERNAL_FIELDS.SAFETY_POSREF_TRIGGERED,0],
                                         state[self.STATE_INTERNAL][:,0,self.INTERNAL_FIELDS.SAFETY_LIMITS_TRIGGERED,0])
        reward_safety_triggered = -1*safety_triggered

        # # FAILURE SCALING
        # failed = (curr_state_extr_vec[:,self.EXTRINSIC_FIELDS.BODY_HEIGHT_FROM_GROUND] < 0)
        # if self._configuration.fail_on_safety:
        #     failed = th.logical_or(failed, safety_triggered)
        record_time("GraspVecEnv.compute_rewards: safety-triggered reward")

        # ----------------- GRASPING REWARDS ----------------

        obj_position = state[self.STATE_GRASPING][:,0,self.GRASPING_POSES.OBJECT_POSE,:3]
        goal_position = state[self.STATE_GRASPING][:,0,self.GRASPING_POSES.GOAL_POSE,:3]
        obj2goal_dist = th.linalg.norm(obj_position - goal_position, dim = -1)
        obj2hand_dist = self._obj2hand_distance(state)
        obj2hand_dist_raw = obj2hand_dist # unshifted, used to gate the gripper-closing reward
        min_gripper_dist = 0.025 # Below this distance, the gripper is considered to be "touching" the object, and the reward is saturated
        obj2hand_dist = obj2hand_dist.clamp(min=min_gripper_dist)-min_gripper_dist

        max_dist = 1.0
        # reward_gripper_pose = 1-th.tanh(obj2hand_dist/max_dist)
        # reward_object_pose = 1-th.tanh(obj2goal_dist/max_dist)
        reward_gripper_pose = double_bell_reward(obj2hand_dist,
                                                 bell_width_a=0.5,
                                                 bell_width_b=0.03,
                                                 bell_b_weight=0.25)
        reward_object_pose = double_bell_reward(obj2goal_dist,
                                                 bell_width_a=0.6,
                                                 bell_width_b=0.1,
                                                 bell_b_weight=0.57) # enough of the wide bell to pull the object in from 10-30 cm
        object_pose_gate = self._grasping_conf.grasping_init_args.reward_object_pose_gate
        if object_pose_gate == "hand":
            reward_object_pose = reward_object_pose*(1-th.tanh(obj2hand_dist/self._grasping_conf.grasping_init_args.reward_object_pose_gate_distance))
        elif object_pose_gate == "lift":
            lift_gate = (state[self.STATE_OBJECT_LIFT][:,0,self.OBJECT_LIFT.LIFT,0]/self._grasping_conf.grasping_init_args.reward_object_lift_height).clamp(0.0, 1.0)
            reward_object_pose = reward_object_pose*lift_gate
        elif object_pose_gate is not None:
            raise ValueError(f"Unknown reward_object_pose_gate '{object_pose_gate}', expected 'hand', 'lift' or None")

        # ---- Gripper closing ----
        # Rewards commanding the gripper shut, but only where that is useful: near the object
        # (reward_gripper_close_weight) or actually touching it (reward_gripper_grasp_weight).
        if len(self._gripper_joint_idxs) > 0:
            # position_ctrlnorm is the joint position normalized over the control limits, in [-1,1],
            # so closure is 1 at the closed end of the range and 0 at the open one.
            gripper_norm_pos = position_ctrlnorm[:, self._gripper_joint_idxs_th]
            if self._grasping_conf.grasping_init_args.gripper_closes_at_lower_limit:
                closure = (1-gripper_norm_pos)/2
            else:
                closure = (1+gripper_norm_pos)/2
            closure = closure.clamp(0.0, 1.0).mean(dim=1)
            near_gate = 1-th.tanh(obj2hand_dist_raw/self._grasping_conf.grasping_init_args.gripper_close_distance)
            reward_gripper_close = closure*near_gate
            gripper_contact = state[self.STATE_GRIPPER][:,0,self.GRIPPER.OBJECT_CONTACT].amax(dim=1)
            reward_gripper_grasp = closure*gripper_contact
        else:
            reward_gripper_close = th.zeros_like(obj2hand_dist_raw)
            reward_gripper_grasp = th.zeros_like(obj2hand_dist_raw)

        # ---- Manipulator on the ground ----
        reward_manipulator_ground_contact = -state[self.STATE_GRIPPER][:,0,self.GRIPPER.GROUND_CONTACT].amax(dim=1)

        # ---- Feet on the ground, knees off it ----
        reward_feet_ground_contact = state[self.STATE_FEET][:,0,self.FEET.FEET_ON_GROUND].mean(dim=1)
        reward_knee_ground_contact = -state[self.STATE_KNEES][:,0,self.KNEES.GROUND_CONTACT].amax(dim=1)

        # ---- The robot touching itself ----
        reward_self_collision = -state[self.STATE_SELF_COLLISION][:,0,self.SELF_COLLISION.CONTACT].amax(dim=1)

        # ---- Object lifted ----
        object_lift = state[self.STATE_OBJECT_LIFT][:,0,self.OBJECT_LIFT.LIFT,0]
        reward_object_lift = (object_lift/self._grasping_conf.grasping_init_args.reward_object_lift_height).clamp(0.0, 1.0)

        # ---- Dropping the object, see drop_command ----
        grasp_init_args = self._grasping_conf.grasping_init_args
        if grasp_init_args.drop_command:
            if grasp_init_args.drop_gates_rewards:
                drop = state[self.STATE_DROP][:,0,self.DROP.DROP,0]
                hold = 1-drop
                # Held at their maximum of 1 while dropping, see drop_command
                reward_object_pose = reward_object_pose*hold + drop
                reward_gripper_pose = reward_gripper_pose*hold + drop
                reward_gripper_close = reward_gripper_close*hold + drop
                reward_gripper_grasp = reward_gripper_grasp*hold + drop
                reward_object_lift = reward_object_lift*hold + drop
            else:
                drop = th.ones_like(reward_object_lift)
            object_contact = state[self.STATE_GRIPPER][:,0,self.GRIPPER.OBJECT_CONTACT].amax(dim=1)
            reward_drop_contact = -object_contact*drop
            reward_drop_release = (obj2hand_dist_raw/grasp_init_args.drop_release_distance).clamp(0.0, 1.0)*drop
            abs_obj_xy = state[self.STATE_GRASPING][:,:2,self.GRASPING_POSES.ABS_OBJECT_POSE,:2] # now and the step before
            obj_xy_speed = th.linalg.norm(abs_obj_xy[:,0]-abs_obj_xy[:,1], dim=-1)/last_step_dt.clamp(min=1e-6)
            reward_drop_object_xyvel = -th.tanh(obj_xy_speed/grasp_init_args.drop_object_speed_scale)*drop
        else:
            reward_drop_contact = th.zeros_like(reward_object_lift)
            reward_drop_release = th.zeros_like(reward_object_lift)
            reward_drop_object_xyvel = th.zeros_like(reward_object_lift)

        record_time("GraspVecEnv.compute_rewards: grasping rewards")
        # ------------------ BODY POSTURE REWARDS ----------------
        
        # ---- Height ----
        # Height of the body
        height_err = curr_state_extr_vec[:,self.EXTRINSIC_FIELDS.BODY_HEIGHT_FROM_GROUND]-self._grasping_conf.grasping_init_args.neutral_body_height
        reward_height_position = -height_err**2
        record_time("GraspVecEnv.compute_rewards: body posture rewards: height")
        # ---- Pitch and Roll ----
        # Pitch and Roll of the body
        pitchnroll_err = th.linalg.norm(curr_state_extr_vec[:,self._grav_xy_idx], dim=-1)
        reward_pitchnroll = -pitchnroll_err**2
        record_time("GraspVecEnv.compute_rewards: body posture rewards: pitch and roll")

        # ---- Linear Velocity ----
        # Linear velocity of the body
        linvel = th.linalg.norm(curr_state_extr_vec[:, self._abs_linvel_idx], dim=-1)
        reward_velocity_tracking = -linvel**2
        record_time("GraspVecEnv.compute_rewards: body posture rewards: linear velocity")

        # ---- Yaw Velocity Tracking ----
        # Yaw velocity of the pelvis
        yawvel = curr_state_extr_vec[:,self.EXTRINSIC_FIELDS.BODY_ABS_ANGVEL_Z]
        reward_yaw_vel_track = -yawvel**2
        record_time("GraspVecEnv.compute_rewards: body posture rewards: yaw velocity")

        # ---- Feet Slip ----
        # Penalize feet sliding while in contact with the ground: only the horizontal velocity counts, and only
        # for feet that are touching the ground. As LocomotionVecEnv's slip reward, but with a presquash factor:
        # here the feet creep at a few cm/s, which would cost nearly nothing without it.
        feet_state = state[self.STATE_FEET][:,0] # vec_size*history*fields*nfeet -> vec_size*fields*nfeet
        feet_linvels_xy = th.stack([feet_state[:,self.FEET.FEET_VEL_X],
                                    feet_state[:,self.FEET.FEET_VEL_Y]], dim=1) # vec_size*2*nfeet
        feet_speeds = th.linalg.norm(feet_linvels_xy, dim=1) # vec_size*2*nfeet -> vec_size*nfeet
        feet_on_ground = feet_state[:,self.FEET.FEET_ON_GROUND] # vec_size*nfeet
        feet_sliding_speed = feet_speeds*feet_on_ground
        reward_feet_slip = joint_penalty_reward(feet_sliding_speed, max_rew=1, exponent=2, presquash_factor=100)
        # reward_feet_slip = th.zeros_like(reward_yaw_vel_track)
        record_time("GraspVecEnv.compute_rewards: body posture rewards: feet sliding")


        if not self._link_velocities_from_adapter:
            # The feet velocities are zero here, which would score as feet that never slide
            reward_feet_slip = th.zeros_like(reward_feet_slip)
        if not self._object_pose_from_adapter:
            # Every one of these is a function of the object pose, which is OBJECT_POSE_PLACEHOLDER
            # here: zero is honest, a plausible-looking number is not.
            reward_object_pose = th.zeros_like(reward_object_pose)
            reward_gripper_pose = th.zeros_like(reward_gripper_pose)
            reward_gripper_close = th.zeros_like(reward_gripper_close)
            reward_gripper_grasp = th.zeros_like(reward_gripper_grasp)
            reward_object_lift = th.zeros_like(reward_object_lift)
            reward_drop_release = th.zeros_like(reward_drop_release)
            reward_drop_object_xyvel = th.zeros_like(reward_drop_object_xyvel)
        if self._grasping_conf.grasping_init_args.blind_episodes_ratio > 0:
            # Read from the state: at the end of an episode the configuration may already be the next one's
            sighted = 1-state[self.STATE_BLIND][:,0,self.BLIND.BLIND,0]
            reward_object_pose = reward_object_pose*sighted
            reward_gripper_pose = reward_gripper_pose*sighted
            reward_gripper_close = reward_gripper_close*sighted
            reward_gripper_grasp = reward_gripper_grasp*sighted
            reward_object_lift = reward_object_lift*sighted
            reward_drop_contact = reward_drop_contact*sighted
            reward_drop_release = reward_drop_release*sighted
            reward_drop_object_xyvel = reward_drop_object_xyvel*sighted

        # ---- Standing still, in the blind episodes ----
        if self._grasping_conf.grasping_init_args.blind_episodes_ratio > 0:
            blind = state[self.STATE_BLIND][:,0,self.BLIND.BLIND,0]
        else:
            blind = th.zeros_like(reward_position)
        stand_scale = 0.05
        reward_stand_position = blind*th.exp(-th.mean(th.abs(state_robot_norm[:,0,:,0] - normhoming), dim=1)/stand_scale)
        reward_stand_velocity = blind*joint_penalty_reward(state_robot_norm[:,0,:,1], max_rew=max_rew, exponent=2.0)

        raw_rewards = GraspVecEnv.SubRewards(
            health = th.ones_like(reward_position),
            joint_actacc = reward_actacc,
            joint_actdiff = reward_actdiff,
            joint_power = reward_power,
            joint_torque = reward_cmdtorque,
            safety_triggered = reward_safety_triggered,
            object_pose = reward_object_pose,
            gripper_pose = reward_gripper_pose,
            joint_position_limit = reward_position_limit,
            joint_position = reward_position,
            height_position = reward_height_position,
            pitchnroll = reward_pitchnroll,
            velocity_tracking = reward_velocity_tracking,
            yaw_vel_track = reward_yaw_vel_track,
            feet_slip = reward_feet_slip,
            gripper_close = reward_gripper_close,
            gripper_grasp = reward_gripper_grasp,
            manipulator_ground_contact = reward_manipulator_ground_contact,
            feet_ground_contact = reward_feet_ground_contact,
            knee_ground_contact = reward_knee_ground_contact,
            self_collision = reward_self_collision,
            object_lift = reward_object_lift,
            joint_stand_position = reward_stand_position,
            joint_stand_velocity = reward_stand_velocity,
            drop_contact = reward_drop_contact,
            drop_release = reward_drop_release,
            drop_object_xyvel = reward_drop_object_xyvel
        )
        sub_rew_unscaled = th.stack([dataclass2dict(raw_rewards)[k] for k in self._sub_rewards_enabled], dim=1)
        sub_rew_scaled = sub_rew_unscaled*self._sub_rewards_enabled_weights_th.unsqueeze(0)*self._grasping_conf.grasping_init_args.reward_scale

        record_time("GraspVecEnv.compute_rewards: sub-rewards scaling")

        sub_rewards_return.update({k:sub_rew_scaled[:,i] for i,k in enumerate(self._sub_rewards_enabled.keys())})
        if self._grasping_conf.split_rewards:
            reward = sub_rew_scaled
            dbg_check_size(reward, (self._adapter.vec_size(),len(sub_rewards_return)), f"Unexpected reward size")
        else:
            reward = th.sum(sub_rew_scaled, dim =1, keepdim=True)
            dbg_check_size(reward, (self._adapter.vec_size(),1), f"Unexpected reward size")
        reward = th.clamp(reward, -self._configuration.reward_clamp, self._configuration.reward_clamp)

        dbg_check_finite(sub_rewards_return, async_assert=True, assert_msg="Nonfinite sub rewards detected")
        record_time("GraspVecEnv.compute_rewards: end")

        return reward, sub_rewards_return




    def _update_stats(self, state):
        super()._update_stats(state)
        step_counts = state[self.STATE_INTERNAL][:,0,self.INTERNAL_FIELDS.STEP_COUNT,0].to(th.long)
        starting_eps = step_counts==0
        self._stats["ep_obj_travel"] = self._thzeros((self._configuration.vec_size,))
        obj_pose  =      state[self.STATE_GRASPING][:,0,self.GRASPING_POSES.OBJECT_POSE]
        prev_obj_pose  = state[self.STATE_GRASPING][:,1,self.GRASPING_POSES.OBJECT_POSE]
        obj_travel = th.linalg.norm(obj_pose[:,:3]-prev_obj_pose[:,:3], dim = -1)
        self._stats["ep_obj_travel"]             = (self._stats["ep_obj_travel"] + obj_travel) # Elements with step_count == 0 will be inf
        masked_assign(self._stats["ep_obj_travel"],         starting_eps, obj_travel)

        # Average over the episode so far of the object's height, in the world frame
        obj_z = state[self.STATE_GRASPING][:,0,self.GRASPING_POSES.ABS_OBJECT_POSE,2]
        self._stats["ep_avg_obj_z"] = (self._stats["ep_avg_obj_z"]*(step_counts-1) + obj_z)/step_counts # Elements with step_count == 0 will be inf
        masked_assign(self._stats["ep_avg_obj_z"], starting_eps, obj_z)

        # Smallest object-goal distance of the episode so far, and whether it got within success_goal_distance
        goal_pose = state[self.STATE_GRASPING][:,0,self.GRASPING_POSES.GOAL_POSE]
        obj2goal_dist = th.linalg.norm(obj_pose[:,:3]-goal_pose[:,:3], dim = -1)
        self._stats["ep_min_obj2goal_dist"] = th.minimum(self._stats["ep_min_obj2goal_dist"], obj2goal_dist)
        masked_assign(self._stats["ep_min_obj2goal_dist"], starting_eps, obj2goal_dist)
        self._stats["ep_goal_reached"] = (self._stats["ep_min_obj2goal_dist"]
                                          < self._grasping_conf.grasping_init_args.success_goal_distance).to(obj2goal_dist.dtype)

        if (self._grasping_conf.grasping_init_args.object_position_needs_view
                or self._grasping_conf.grasping_init_args.object_position_from_red_cube):
            # Fraction of the episode so far in which the head camera saw the object
            self._stats["ep_obj_in_view"] = (self._stats["ep_obj_in_view"]*(step_counts-1) + self._object_in_view)/step_counts
            masked_assign(self._stats["ep_obj_in_view"], starting_eps, self._object_in_view)

        # self._stats["obj2hand_dist"] = self._thzeros((self._configuration.vec_size, self._buff_sizes))
        # self._stats["obj2goal_dist"] = self._thzeros((self._configuration.vec_size, self._buff_sizes))
        # self._stats["ep_obj2hand_dist"] = self._thzeros((self._configuration.vec_size,))
        # self._stats["ep_obj2goal_dist"] = self._thzeros((self._configuration.vec_size,))

        # goal_pose = self._current_state[self.STATE_GRASPING][:,0,self.GRASPING_POSES.GOAL_POSE]
        # gripper_pose = self._current_state[self.STATE_GRASPING][:,0,self.GRASPING_POSES.GRIPPER_POSE]
        # obj2goal_dist = th.linalg.norm(obj_pose[:,:3]-goal_pose[:,:3], dim = -1)
        # obj2hand_dist = th.linalg.norm(obj_pose[:,:3]-gripper_pose[:,:3], dim = -1)

        # dbg_check_size(step_counts, (self._adapter.vec_size(),))

        # # Update episode averages
        # self._stats["ep_obj2hand_dist"]          = (self._stats["ep_obj2hand_dist"]*(step_counts-1) + obj2hand_dist)/step_counts # Elements with step_count == 0 will be inf
        # self._stats["ep_obj2goal_dist"]          = (self._stats["ep_obj2goal_dist"]*(step_counts-1) + obj2goal_dist)/step_counts # Elements with step_count == 0 will be inf
        # # Correct the episode averages for episodes that have just started
        # masked_assign(self._stats["ep_obj2hand_dist"],      starting_eps, obj2hand_dist)
        # masked_assign(self._stats["ep_obj2goal_dist"],      starting_eps, obj2goal_dist)
        # # Fill the buffers for episodes that have just staretd
        # masked_assign(self._stats["obj2hand_dist"],     step_counts==0, obj2hand_dist.unsqueeze(1).expand(-1, self._buff_sizes))
        # masked_assign(self._stats["obj2goal_dist"],     step_counts==0, obj2goal_dist.unsqueeze(1).expand(-1, self._buff_sizes))

        # # Update the buffers
        # # idxs = step_counts%self._buff_sizes
        # idxs = step_counts%self._stats["obj2hand_dist"].size()[1]
        # # print(f"torch.is_grad_enabled()) = {th.is_grad_enabled()}")
        # # print(f"idx.size() = {idxs.size()}, idx = {idxs}")
        # # print(f"vel_error_vec.size() = {vel_error_vec.size()}, {vel_error_vec}")
        # self._stats["obj2hand_dist"][:,idxs] = obj2hand_dist
        # self._stats["obj2goal_dist"][:,idxs] = obj2goal_dist

    @override
    def get_infos(self,state, labels : dict[str, th.Tensor] | None = None) -> dict[Any,Any]:
        i = super().get_infos(state=state, labels=labels)

        obj_position = state[self.STATE_GRASPING][:,0,self.GRASPING_POSES.OBJECT_POSE,:3]
        goal_position = state[self.STATE_GRASPING][:,0,self.GRASPING_POSES.GOAL_POSE,:3]
        obj2goal_dist = th.linalg.norm(obj_position - goal_position, dim = -1)
        obj2hand_dist = self._obj2hand_distance(state)
        i["obj2hand_dist"] = obj2hand_dist
        i["obj2goal_dist"] = obj2goal_dist
        i["ep_avg_obj_z"] = self._stats["ep_avg_obj_z"] # reported also with minimal_infos, which leaves the stats out
        i["ep_min_obj2goal_dist"] = self._stats["ep_min_obj2goal_dist"]
        i["ep_goal_reached"] = self._stats["ep_goal_reached"]
        # Whether the object is where the drop flag wants it, see success_goal_distance and on_ground_max_lift
        at_goal = obj2goal_dist < self._grasping_conf.grasping_init_args.success_goal_distance
        on_ground = (state[self.STATE_OBJECT_LIFT][:,0,self.OBJECT_LIFT.LIFT,0]
                     <= self._grasping_conf.grasping_init_args.on_ground_max_lift)
        if self._grasping_conf.grasping_init_args.drop_command:
            told_to_drop = state[self.STATE_DROP][:,0,self.DROP.DROP,0] > 0.5
        else:
            told_to_drop = th.zeros_like(on_ground)
        i["success"] = th.where(told_to_drop, on_ground, at_goal).to(obj2goal_dist.dtype)
        i["drop_correct"] = (on_ground == told_to_drop).to(obj2goal_dist.dtype)
        if (self._grasping_conf.grasping_init_args.object_position_needs_view
                or self._grasping_conf.grasping_init_args.object_position_from_red_cube):
            i["ep_obj_in_view"] = self._stats["ep_obj_in_view"]
        if self._grasping_conf.grasping_init_args.object_position_from_red_cube and self._object_pose_from_adapter:
            # Distance of the located position from the one the adapter reports, -1 when the cube was not found
            i["located_obj_err"] = self._located_object_err
        if (self._grasping_conf.grasping_init_args.observe_camera
                or self._grasping_conf.grasping_init_args.object_position_from_red_cube):
            # Env time since the capture of the camera frame last used, -1 before any
            i["cam_frame_age"] = self._camera_frame_age
        if self._grasping_conf.grasping_init_args.drop_command:
            # 1 while the policy is told to drop the object
            i["drop"] = state[self.STATE_DROP][:,0,self.DROP.DROP,0]

        sub_rews = {}
        self.compute_rewards(state, sub_rews)
        i["rewards"] = th.stack(list(sub_rews.values()), dim = 1)
        # ggLog.info(f"i['rewards'] = {i['rewards'].size()}")
        if labels is not None:
            labels["rewards"] = to_string_tensor(list(sub_rews.keys()))

        if self._configuration.init_args.verbose_infos:
            statenorm = self._state_helper.normalize(state)
            for substate in [self.STATE_GRASPING, self.STATE_GRASPING_OBS]:
                i["state_"+substate] = self._state_helper.sub_helpers[substate].flatten(state[substate])
                i["statenorm_"+substate] = self._state_helper.sub_helpers[substate].flatten(statenorm[substate])
                # Would make sense to put the labels in the info_space definition, maybe make an info_helper?
                if labels is not None:
                    labels["state_"+substate] =  to_string_tensor(self._state_helper.sub_helpers[substate].flat_state_names())
                    labels["statenorm_"+substate] = to_string_tensor(self._state_helper.sub_helpers[substate].flat_state_names())

        return i

    @override
    def _build_randomization_blocks(self) -> list[RobotVecEnv.RandomizationBlock]:
        """The base class normalizes every mass ratio over the robot's mass distribution: the object's
        column gets the nominal value and range of its own distribution instead."""
        blocks = super()._build_randomization_blocks()
        object_mass_distr = self._grasping_conf.grasping_init_args.randomized_object_mass_ratios
        if self._object_mass_ratio_distribution is None or distr_is_constant(object_mass_distr):
            return blocks
        mass_block = next((b for b in blocks if b.name == "mass_ratio"), None)
        if mass_block is None:
            # The block holds the whole link_masses_ratios field, so the object cannot have one of its own
            raise ValueError("Observing randomized_object_mass_ratios needs randomized_mass_ratios to be randomized too: "
                             "without it the masses get no randomization block to observe the object's ratio in")
        col = self._configuration.randomized_mass_links.index(self._grasping_conf.grasping_init_args.target_object_link)
        low, high = (th.as_tensor(v, device=self._th_device, dtype=self._obs_dtype) for v in distr_minmax(object_mass_distr))
        mass_block.nominal = mass_block.nominal.clone()
        mass_block.half_width = mass_block.half_width.clone()
        mass_block.nominal[col] = (high+low)/2
        mass_block.half_width[col] = ((high-low)/2).clamp(min=1e-6)
        return blocks

    @override
    def _set_current_ep_config(self, vec_mask : th.Tensor, reset_options : dict = {}):
        # The base class samples the model randomization first, so the object's size is known for placing it
        super()._set_current_ep_config(vec_mask=vec_mask, reset_options=reset_options)
        if (self._object_mass_ratio_distribution is not None and self._model_randomization_enabled
                and not (self._tot_init_counter > 1 and self._configuration.init_args.randomization_recycle_model_alterations)):
            # Same condition under which the base class sampled the masses, so the alter_model it runs uses this
            if self._object_mass_ratio_col is None:
                self._object_mass_ratio_col = self._configuration.randomized_mass_links.index(
                                                        self._grasping_conf.grasping_init_args.target_object_link)
            masses_ratios = self._current_episode_config.link_masses_ratios.clone()
            masses_ratios[:, self._object_mass_ratio_col] = self._sample_distr((self.num_envs,), self._object_mass_ratio_distribution)
            # Only where the model gets altered, as in the base class
            reinit_vecs = th.logical_and(self._current_episode_config.vec_init_on_reset, vec_mask)
            masked_assign(self._current_episode_config.link_masses_ratios, reinit_vecs, masses_ratios)
            self._fill_randomization_state(vec_mask)
        blind_episodes_ratio = self._grasping_conf.grasping_init_args.blind_episodes_ratio
        if blind_episodes_ratio > 0:
            blind = (self._thrand((self.num_envs,)) < blind_episodes_ratio).to(self._grasping_episode_config.blind.dtype)
            masked_assign(self._grasping_episode_config.blind, vec_mask, blind)
        # Without a reinitialization a held object stays in the gripper. Not in the blind episodes, which are about
        # standing still without seeing the object. The state is still the last one of the previous episode.
        object_kept = (th.logical_not(self._current_episode_config.vec_init_on_reset)
                       & self._object_held(self._current_state)
                       & (self._grasping_episode_config.blind < 0.5))
        masked_assign(self._object_kept, vec_mask, object_kept)
        if self._grasping_conf.grasping_init_args.drop_command:
            drop = (self._thrand((self.num_envs,)) < self._grasping_conf.grasping_init_args.drop_start_probability)
            masked_assign(self._grasping_episode_config.drop, vec_mask, drop.to(self._grasping_episode_config.drop.dtype))
        if (self._grasping_conf.grasping_init_args.object_position_needs_view
                or self._grasping_conf.grasping_init_args.object_position_from_red_cube):
            # Until the object is first seen, the middle of the manipulation area, as with an adapter that cannot report it
            self._last_seen_object_pos = th.where((vec_mask & ~self._object_kept).unsqueeze(1),
                                                  self._thtens(self._obj_pose_placeholder[:3]).expand(self.num_envs, 3),
                                                  self._last_seen_object_pos)
        stereo_degradation_ratio = self._grasping_conf.grasping_init_args.stereo_degradation_ratio
        if stereo_degradation_ratio > 0:
            depth_degraded = (self._thrand((self.num_envs,)) < stereo_degradation_ratio).to(self._grasping_episode_config.depth_degraded.dtype)
            masked_assign(self._grasping_episode_config.depth_degraded, vec_mask, depth_degraded)
        for randomization in self._visual_randomizations.values():
            width = len(randomization.labels)
            sampled = self._sample_distr((self.num_envs, width), randomization.distribution)
            masked_assign(self._visual_randomization_state_vec[:, randomization.start:randomization.start+width],
                          vec_mask,
                          sampled - randomization.nominal)
            self._scene_visuals_outdated = True
        table_height = self._sample_distr((self.num_envs), self._grasping_conf.table_height)
        # record_time("GraspVecEnv._set_current_ep_config: sampled table height")
        if self._grasping_conf.grasping_init_args.randomized_object_face:
            object_face = (self._thrand((self.num_envs,))*6).long().clamp(max=5)
        else:
            object_face = th.zeros((self.num_envs,), device=self._th_device, dtype=th.long)
        object_up_axis = self._object_face_up_axis[object_face]
        object_rest_half_height = self._cube_base_size/2*self._object_scales_xyz().gather(1, object_up_axis.unsqueeze(1)).squeeze(1)
        # A kept object is not placed again: its lift stays measured from where it was resting
        table_height = th.where(self._object_kept, self._grasping_episode_config.table_height, table_height)
        object_rest_half_height = th.where(self._object_kept, self._grasping_episode_config.object_rest_half_height,
                                           object_rest_half_height)
        min_obj_z = table_height + object_rest_half_height + 0.005
        init_obj_minmax_z = min_obj_z.view(self.num_envs,1,1).expand(self.num_envs,2,1)
        init_obj_area_minmax_xyz = th.cat([self._grasping_conf.init_obj_area_minmax_xy.expand(self.num_envs,2,2),
                                           init_obj_minmax_z], dim=2)
        if "goal_pose" in reset_options:
            sampled_goal_obj_pose_v_xyzxyzw = self._thtens(reset_options["goal_pose"])
            # record_time("GraspVecEnv._set_current_ep_config: using provided goal pose")
        else:
            goal_obj_area_minmax_xyz = self._goal_area_minmax_xyz(table_height, object_rest_half_height)
            sampled_goal_obj_pose_v_xyz = unnormalize(self._thrand((self.num_envs,3))*2-1,
                                                            goal_obj_area_minmax_xyz[:,0],
                                                            goal_obj_area_minmax_xyz[:,1])
            goal_obj_quat = ros_rpy_to_quaternion_xyzw_th(self._thrand((self.num_envs,3))*math.pi*2)
            # Sampled in the world over goal_obj_area_minmax_xy, and expressed in the heading frame of the
            # body's initial pose
            sampled_goal_obj_pose_v_xyzxyzw = self._world_to_goal(th.cat([sampled_goal_obj_pose_v_xyz, goal_obj_quat], dim=1).view((self.num_envs,7)),
                                                                  self._current_episode_config.vec_body_pose_xyzxyzw)
            # record_time("GraspVecEnv._set_current_ep_config: sampled goal pose")
        sampled_initial_object_position = unnormalize(self._thrand((self.num_envs,3))*2-1,
                                                      init_obj_area_minmax_xyz[:,0],
                                                      init_obj_area_minmax_xyz[:,1])
        # record_time("GraspVecEnv._set_current_ep_config: sampled initial object position")
        sampled_initial_object_yaw = self._thrand((self.num_envs,))*math.pi*2
        # record_time("GraspVecEnv._set_current_ep_config: sampled initial object yaw")
        # The face rotation first, in the object's frame, then the yaw about the world z
        sampled_initial_obj_quat = quat_mul_xyzw(pure_yaw_quaternion_xyzw_th(sampled_initial_object_yaw),
                                                 self._object_face_quats_xyzw[object_face])
        # record_time("GraspVecEnv._set_current_ep_config: sampled initial object quat")
        sampled_initial_obj_pose = th.cat([sampled_initial_object_position,
                                   sampled_initial_obj_quat], dim=1).view((self.num_envs,7))
        sampled_initial_obj_pose = th.where(self._object_kept.unsqueeze(1),
                                            self._grasping_episode_config.initial_object_pose, sampled_initial_obj_pose)
        # record_time("GraspVecEnv._set_current_ep_config: sampled initial object pose")
        masked_assign(self._grasping_episode_config.table_height, vec_mask, table_height)
        masked_assign(self._grasping_episode_config.object_rest_half_height, vec_mask, object_rest_half_height)
        masked_assign(self._grasping_episode_config.initial_object_pose, vec_mask, sampled_initial_obj_pose)
        # masked_assign(self._grasping_episode_config.goal_object_pose, vec_mask, sampled_goal_obj_pose_v_xyzxyzw)
        self.set_max_episode_steps(reset_options.get("reset_options",self._current_episode_config.vec_max_ep_steps))
        self.set_goals(sampled_goal_obj_pose_v_xyzxyzw, vec_mask=vec_mask)

    def set_goals(self, goal_object_pose_vec_xyzxyzw : th.Tensor, reference_framce : Literal["absolute","relative"] = "absolute",
                  vec_mask : th.Tensor | None = None):
        """Set the goal object poses, in the heading frame (see EpisodeGraspingConfiguration.goal_object_pose).
        With reference_framce="relative" they are offsets from the current goals."""
        if vec_mask is None:
            vec_mask = self._all_vecs
        if reference_framce == "relative":
            goal_object_pose_vec_xyzxyzw[:,:3] = goal_object_pose_vec_xyzxyzw[:,:3] + self._grasping_episode_config.goal_object_pose[:,:3]
            goal_object_pose_vec_xyzxyzw[:,3:7] = quat_mul_xyzw(goal_object_pose_vec_xyzxyzw[:,3:7], self._grasping_episode_config.goal_object_pose[:,3:7])
        # self._grasping_episode_config.goal_object_pose = goal_object_pose_vec_xyzxyzw
        masked_assign(self._grasping_episode_config.goal_object_pose, vec_mask, goal_object_pose_vec_xyzxyzw)

    def get_goals(self):
        return self._grasping_episode_config.goal_object_pose

    def _goal_area_minmax_xyz(self, table_height : th.Tensor, object_rest_half_height : th.Tensor) -> th.Tensor:
        """The world box the goal object positions are sampled in, shape (envs, 2, 3) as (min, max) xyz:
        goal_area_minmax_xy, and from just above the object's rest height on its surface (plus
        reward_object_lift_height with the lift gate) up to max_reach_height. The heights have shape (envs,)."""
        min_goal_z = table_height + object_rest_half_height + 0.005
        if self._grasping_conf.grasping_init_args.reward_object_pose_gate == "lift":
            min_goal_z = min_goal_z + self._grasping_conf.grasping_init_args.reward_object_lift_height
        max_goal_z = self._thtens(self._grasping_conf.grasping_init_args.max_reach_height).expand(self.num_envs)
        goal_minmax_z = th.stack([min_goal_z, max_goal_z], dim=1).unsqueeze(2) # (envs, 2, 1)
        return th.cat([self._grasping_conf.goal_obj_area_minmax_xy.expand(self.num_envs,2,2), goal_minmax_z], dim=2)

    def bound_goals_to_area(self, goal_object_pose_vec_xyzxyzw : th.Tensor, center : bool = False) -> th.Tensor:
        """Goal object poses, in the heading frame as set_goals takes them, with their positions brought into the
        world box the goals of the current episodes are sampled in (see _goal_area_minmax_xyz): clamped to it, or
        with center at its center. The orientations are kept."""
        goal_minmax_xyz = self._goal_area_minmax_xyz(self._grasping_episode_config.table_height,
                                                     self._grasping_episode_config.object_rest_half_height)
        body_pose = self._current_episode_config.vec_body_pose_xyzxyzw
        world_pose = self._goal_to_world(goal_object_pose_vec_xyzxyzw, body_pose)
        if center:
            world_xyz = goal_minmax_xyz.mean(dim=1)
        else:
            world_xyz = th.maximum(th.minimum(world_pose[:,:3], goal_minmax_xyz[:,1]), goal_minmax_xyz[:,0])
        return self._world_to_goal(th.cat([world_xyz, world_pose[:,3:7]], dim=1), body_pose)

    def set_drop(self, drop : bool | th.Tensor, vec_mask : th.Tensor | None = None):
        """Switch the drop flag (see GrapVecEnvInitArgs.drop_command) of the envs in vec_mask, all by default, on or
        off. The state shows it from the next step."""
        if not self._grasping_conf.grasping_init_args.drop_command:
            raise RuntimeError("set_drop needs drop_command")
        if vec_mask is None:
            vec_mask = self._all_vecs
        drop = th.as_tensor(drop, device=self._th_device).to(self._grasping_episode_config.drop.dtype).expand(self.num_envs)
        masked_assign(self._grasping_episode_config.drop, vec_mask, drop)

    def get_drop(self) -> th.Tensor:
        """The drop flag of each env, 1 while it is told to drop the object, shape (envs,), see drop_command."""
        return self._grasping_episode_config.drop

    @override
    def pre_step(self):
        super().pre_step()
        grasp_init_args = self._grasping_conf.grasping_init_args
        if grasp_init_args.drop_command and (grasp_init_args.drop_rate_per_sec > 0 or grasp_init_args.drop_rate_at_goal_per_sec > 0):
            # Once per step, from the state the step starts from: the flag switches on, and stays on
            grasping = self._current_state[self.STATE_GRASPING][:,0]
            obj2goal_dist = th.linalg.norm(grasping[:,self.GRASPING_POSES.OBJECT_POSE,:3]
                                           - grasping[:,self.GRASPING_POSES.GOAL_POSE,:3], dim=-1)
            rate = th.where(obj2goal_dist < grasp_init_args.drop_goal_distance,
                            grasp_init_args.drop_rate_at_goal_per_sec, grasp_init_args.drop_rate_per_sec)
            switch_on = self._thrand((self.num_envs,)) < 1-th.exp(-rate*self._intendedStepLength_sec)
            masked_assign(self._grasping_episode_config.drop, switch_on, 1.0)

    @override
    def are_states_terminal(self, states) -> th.Tensor:
        return super().are_states_terminal(states)

    def _object_lift(self, object_pose_xyz_xyzw : th.Tensor) -> th.Tensor:
        """How much higher the object's center is than when it rests, on the face it was spawned on, on the
        surface it lies on (the table, or the ground without one), shape (envs,)."""
        half_height = self._grasping_episode_config.object_rest_half_height
        if self._grasping_conf.grasping_init_args.spawn_table:
            surface_z = self._grasping_episode_config.table_height
        else:
            surface_z = th.zeros_like(half_height)
        return object_pose_xyz_xyzw[:,2] - (surface_z + half_height)

    def _heading_frame(self, body_pose_v7 : th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        """Position and orientation (xyzw) of the body's heading frame: at the body's horizontal position on
        the z=0 plane, levelled with gravity and rotated only by the body's yaw."""
        q = body_pose_v7[:, 3:7]
        yaw = th.atan2(2*(q[:,3]*q[:,2] + q[:,0]*q[:,1]), 1 - 2*(q[:,1]**2 + q[:,2]**2))
        position = th.cat([body_pose_v7[:, :2], th.zeros_like(body_pose_v7[:, 2:3])], dim=1)
        return position, pure_yaw_quaternion_xyzw_th(yaw)

    def _goal_to_world(self, goal_pose_v7 : th.Tensor, body_pose_v7 : th.Tensor) -> th.Tensor:
        """World pose of a goal given in the heading frame of body_pose_v7."""
        frame_pos, frame_quat = self._heading_frame(body_pose_v7)
        return th.cat([frame_pos + th_quat_rotate(goal_pose_v7[:, :3], frame_quat),
                       quat_mul_xyzw(frame_quat, goal_pose_v7[:, 3:7])], dim=1)

    def _world_to_goal(self, pose_v7 : th.Tensor, body_pose_v7 : th.Tensor) -> th.Tensor:
        """A world pose expressed in the heading frame of body_pose_v7, the inverse of _goal_to_world."""
        frame_pos, frame_quat = self._heading_frame(body_pose_v7)
        conj_frame_quat = th_quat_conj(frame_quat)
        return th.cat([th_quat_rotate(pose_v7[:, :3] - frame_pos, conj_frame_quat),
                       quat_mul_xyzw(conj_frame_quat, pose_v7[:, 3:7])], dim=1)

    def _object_scales_xyz(self) -> th.Tensor:
        """Per-env x, y, z factors the target object is scaled by in this episode, shape (envs, 3)."""
        if not self._object_scaled:
            return self._thones((self.num_envs, 3))
        col = self._configuration.randomized_scale_links.index(self._grasping_conf.grasping_init_args.target_object_link)
        return self._link_scales_xyz()[:, col, :]

    def _obj2hand_distance(self, state) -> th.Tensor:
        """Distance of the object from the gripper's points (see gripper_link_transforms): from the
        point with one of them, from the closest point of the polyline through them with more."""
        obj_position = state[self.STATE_GRASPING][:,0,self.GRASPING_POSES.OBJECT_POSE,:3]
        points = state[self.STATE_GRIPPER_POINTS][:,0] # (vec_size, points, 3)
        if points.shape[1] == 1:
            return th.linalg.norm(obj_position - points[:,0], dim=-1)
        segments_start = points[:,:-1]
        segments = points[:,1:] - segments_start # (vec_size, points-1, 3)
        from_start = obj_position.unsqueeze(1) - segments_start
        # how far along each segment the object projects, kept within the segment
        along = ((from_start*segments).sum(dim=-1)/(segments*segments).sum(dim=-1).clamp(min=1e-12)).clamp(min=0.0, max=1.0)
        closest = segments_start + along.unsqueeze(-1)*segments
        return th.linalg.norm(obj_position.unsqueeze(1) - closest, dim=-1).amin(dim=1)

    def _object_held(self, state) -> th.Tensor:
        """Whether the object is lifted and in the gripper, shape (envs,), see held_max_hand_distance."""
        lift = state[self.STATE_OBJECT_LIFT][:,0,self.OBJECT_LIFT.LIFT,0]
        return ((lift > self._grasping_conf.grasping_init_args.reward_object_lift_height)
                & (self._obj2hand_distance(state) < self._grasping_conf.grasping_init_args.held_max_hand_distance))

    def _set_gripper_marker_pose(self, vec_mask : th.Tensor):
        if is_full_simulation(self._adapter) and self._grasping_conf.show_gripper_marker:
            gripper_pose_body = self._current_state[self.STATE_GRASPING][:,0,self.GRASPING_POSES.GRIPPER_POSE]
            body_pose = self._adapter.getLinksState(self._main_body_mon_link_ids, use_com_pose=False)[:,0,:7]
            body_pos = body_pose[:, :3]
            body_quat = body_pose[:, 3:7]
            gripper_pos_world  = body_pos + th_quat_rotate(gripper_pose_body[:, :3], body_quat)
            gripper_quat_world = quat_mul_xyzw(body_quat, gripper_pose_body[:, 3:7])
            gripper_pose = th.cat([gripper_pos_world, gripper_quat_world], dim=1)
            self._adapter.setLinksStateDirect(  link_names=[self._gripper_marker_link],
                                                link_states_pose_vel=th.cat([gripper_pose,
                                                                             self._thzeros((self.num_envs,6,))], dim = 1).unsqueeze(1),
                                                vec_mask=vec_mask)

    def _set_goal_cube_marker_pose(self, vec_mask : th.Tensor):
        if is_full_simulation(self._adapter) and self._grasping_conf.show_goal_marker:
            body_pose = self._adapter.getLinksState(self._main_body_mon_link_ids, use_com_pose=False)[:,0,:7]
            goal_pose = self._goal_to_world(self._grasping_episode_config.goal_object_pose, body_pose)
            self._adapter.setLinksStateDirect(  link_names=[self._goal_cube_marker_link],
                                                link_states_pose_vel=th.cat([goal_pose,
                                                                             self._thzeros((self.num_envs,6,))], dim = 1).unsqueeze(1),
                                                vec_mask=vec_mask)

    @override
    def _simulation_initialization(self, vec_mask : th.Tensor):
        super()._simulation_initialization(vec_mask = vec_mask)
        if isinstance(self._adapter, BaseVecSimulationAdapter):
            if self._grasping_conf.grasping_init_args.spawn_table:
                table_state = self._thzeros((self.num_envs,1,13))
                table_state[:,0,0] = 0.8
                table_state[:,0,1] = 0.0
                table_state[:,0,2] = self._grasping_episode_config.table_height-0.5
                table_state[:,0,6] = 1.0
                self._adapter.setLinksStateDirect(link_names=[self._grasping_conf.table_link],
                                                  link_states_pose_vel=table_state,
                                                  vec_mask=vec_mask)
            
            obj_state = self._thzeros((self.num_envs,1,13))
            obj_state[:,0,:7] = self._grasping_episode_config.initial_object_pose[:]
            self._adapter.setLinksStateDirect(link_names=[self._grasping_conf.grasping_init_args.target_object_link],
                                              link_states_pose_vel=obj_state,
                                              vec_mask=vec_mask & ~self._object_kept)
            if is_full_simulation(self._adapter):
                # With obs_camera_fps the episode starts from a frame of its initial state, and draws its mean latency
                self._adapter.reset_delays(vec_mask)
        else:
            raise RuntimeError(f"Cannot run simulation initialization on non-simulated adapter")

    @override
    def _realworld_scene_initialization(self, vec_mask : th.Tensor):
        super()._realworld_scene_initialization(vec_mask = vec_mask)
        if self._grasping_conf.grasping_init_args.spawn_table:
            raise RuntimeError(f"spawn_table is set, but the scene set through the real-robot adapter has no table")
        obj_state = self._thzeros((self.num_envs,1,13))
        obj_state[:,0,:7] = self._grasping_episode_config.initial_object_pose[:]
        self._adapter.setLinksStateDirect(link_names=[self._grasping_conf.grasping_init_args.target_object_link],
                                          link_states_pose_vel=obj_state,
                                          vec_mask=vec_mask & ~self._object_kept)

    @override
    def get_ui_renderings(self, vec_mask : th.Tensor) -> tuple[list[th.Tensor], th.Tensor]:
        self.set_cam_pose((2.5, 30/180*3.14159, -200/180*3.14159))
        if isinstance(self._adapter, BaseVecSimulationAdapter):
            self._set_gripper_marker_pose(vec_mask=self._all_vecs)
            self._set_goal_cube_marker_pose(vec_mask=self._all_vecs)
        if th.any(vec_mask[1:]):
            raise RuntimeError(f"Can only render env #0 (because the camera can only be at one position across all sims)")
        try:
            head_imgs, head_times = self._adapter.getRenderings([self._ui_camera], vec_mask=vec_mask)
            return head_imgs, head_times
            external_imgs, external_times = super().get_ui_renderings(vec_mask=vec_mask)
            imgs = head_imgs + external_imgs
            times = th.cat([head_times,external_times], dim = -1)
            return imgs, times
        except Exception as e:
            ggLog.warn(f"Exception getting ui image: {adarl.utils.utils.exc_to_str(e)}")
            return [], th.empty((0,))

    @override
    def _get_spawn_defs(self):
        spawn_defs = super()._get_spawn_defs()
        if isinstance(self._adapter, VecSimJointImpedanceAdapterWrapper):
            subadapters = self._adapter.sub_adapters()
            is_pybullet = adarl.utils.utils.isinstance_noimport(subadapters[0], ("PyBulletJointImpedanceAdapter"))
        else:
            is_pybullet = False
        if not hasattr(self,"_cube_spawn_def"):
            self._cube_spawn_def = ModelSpawnDef( definition_string=Path(adarl.utils.utils.pkgutil_get_path("adarl_envs","models/cube.urdf.xacro")).read_text(),
                                            name="cube",
                                            pose=None,
                                            format="urdf.xacro",
                                            kwargs={"add_world_link":str(is_pybullet),
                                                    "size" : self._cube_base_size})
        spawn_defs.append(self._cube_spawn_def)
        # if not hasattr(self,"_axes_spawn_def"):
        #     self._axes_spawn_def = ModelSpawnDef(   definition_string=Path(adarl.utils.utils.pkgutil_get_path("adarl_envs","models/axes.urdf.xacro")).read_text(),
        #                                             name="goal_axes",
        #                                             pose=None,
        #                                             format="urdf.xacro",
        #                                             kwargs={"add_world_link":str(is_pybullet),
        #                                                     "size" : 0.2})
        #     if not is_pybullet:
        #         self._goal_marker_base_link = ("goal_axes","root")
        #     else:
        #         self._goal_marker_base_link = ("goal_axes","world")
        # spawn_defs.append(self._axes_spawn_def)
        if self._grasping_conf.show_gripper_marker:
            if not hasattr(self,"_gripper_marker_spawn_def"):
                self._gripper_marker_spawn_def = ModelSpawnDef( definition_string=Path(adarl.utils.utils.pkgutil_get_path("adarl_envs","models/cube.urdf.xacro")).read_text(),
                                                name="gripper_marker",
                                                pose=None,
                                                format="urdf.xacro",
                                                kwargs={"add_world_link":str(is_pybullet),
                                                        "size" :  0.01,
                                                        "red" :   0.0,
                                                        "green" : 0.0,
                                                        "blue" :  1.0,
                                                        "has_collision" : False})
                self._gripper_marker_link = ("gripper_marker","cube")
            spawn_defs.append(self._gripper_marker_spawn_def)
        if self._grasping_conf.show_goal_marker:
            if not hasattr(self,"_goal_cube_marker_spawn_def"):
                self._goal_cube_marker_spawn_def = ModelSpawnDef( definition_string=Path(adarl.utils.utils.pkgutil_get_path("adarl_envs","models/cube.urdf.xacro")).read_text(),
                                                name="goal_marker_cube",
                                                pose=None,
                                                format="urdf.xacro",
                                                kwargs={"add_world_link":str(is_pybullet),
                                                        "size" :  self._cube_base_size,
                                                        "red" :   0.0,
                                                        "green" : 1.0,
                                                        "blue" :  0.0,
                                                        "has_collision" : False})
                self._goal_cube_marker_link = ("goal_marker_cube","cube")
            spawn_defs.append(self._goal_cube_marker_spawn_def)
        if not hasattr(self,"_table_spawn_def"):
            self._table_spawn_def = ModelSpawnDef( definition_string=Path(adarl.utils.utils.pkgutil_get_path("adarl_envs","models/cube.urdf.xacro")).read_text(),
                                            name="table",
                                            pose=None,
                                            format="urdf.xacro",
                                            kwargs={"add_world_link":str(is_pybullet),
                                                    "size" :  1.0,
                                                    "red" :   0.5,
                                                    "green" : 0.5,
                                                    "blue" :  0.5,
                                                    "add_floating_joint" : False,
                                                    "add_fixed_joint" : True,
                                                    "fixed_joint_xyz" : f"0.0 0.0 0.0",
                                                    "fixed_joint_rpy" : "0 0 0"},)
        if self._grasping_conf.grasping_init_args.spawn_table:
            spawn_defs.append(self._table_spawn_def)
        if adarl.utils.utils.isinstance_noimport(self._adapter, ("MjxAdapter", "MujocoAdapter")):
            cam_file = "models/simple_camera.mjcf.xacro"
        else:
            cam_file = "models/simple_camera.sdf.xacro"
        full_view_cam_xyz =   "2.0   0      2.0"
        full_view_cam_wxyz =  "0.0  -0.383  0       0.924"
        table_view_xyz =  "1.0   0      1.25"
        table_view_wxyz = "0.0  -0.5  0.0     0.866"
        obs_camera_model = self._grasping_conf.obs_camera_model
        if not hasattr(self,"_head_camera"):
            if self._grasping_conf.use_external_head_camera:
                attachment_link = None
                obs_cam_kwargs={"position_xyz": table_view_xyz,
                                "orientation_wxyz": table_view_wxyz}
            elif self._configuration.init_args.robot_name == "centauro":
                attachment_link = ("centauro","D435_head_camera_link")
                obs_cam_kwargs : dict = {}
            elif self._configuration.init_args.robot_name == "kyon":
                # The front-down ZED X Mini's left imager: that is the frame the real camera's depth
                # is referenced to, so the sim camera must sit there to transfer. The frame follows
                # the ROS body convention (+x forward, +z up), which is what the camera model uses
                # too, so no offset or rotation is needed. It exists only when the head cameras are
                # spawned, through get_kyon_args' spawn_zed_cameras robot option.
                camera_frame = KYON_HEAD_CAMERA_FRAME
                if f'name="{camera_frame}"' not in self._configuration.init_args.robot_description_string:
                    raise RuntimeError(f"the observation camera attaches to '{camera_frame}', but the robot "
                                       f"description does not define it: set the kyon robot option "
                                       f"spawn_zed_cameras=True")
                attachment_link = ("kyon", camera_frame)
                obs_cam_kwargs = {}
            else:
                attachment_link = None
                obs_cam_kwargs={"position_xyz": full_view_cam_xyz,
                                "orientation_wxyz": full_view_cam_wxyz}
            obs_cam_kwargs.update({ "camera_width":self._grasping_conf.obs_camera_render_resolution_hw[1],
                                    "camera_height":self._grasping_conf.obs_camera_render_resolution_hw[0],
                                    "frame_rate":1/self._intendedStepLength_sec,
                                    "camera_name": self._head_camera_name,
                                    # The real camera's own field of view, so that what the policy
                                    # sees matches it in extent as well as in depth.
                                    "horizontal_fov_degrees": _camera_hfov_deg(obs_camera_model)})
            self._obs_cam_spawn_def = ModelSpawnDef( definition_string=Path(adarl.utils.utils.pkgutil_get_path("adarl",cam_file)).read_text(),
                                            name=self._head_camera_name,
                                            pose=None,
                                            format="sdf.xacro",
                                            kwargs=obs_cam_kwargs,
                                            attachment_link=attachment_link)
        spawn_defs.append(self._obs_cam_spawn_def)
        self._ui_cam_spawn_def = ModelSpawnDef( definition_string=Path(adarl.utils.utils.pkgutil_get_path("adarl",cam_file)).read_text(),
                                        name=self._grasp_ui_camera_name,
                                        pose=None,
                                        format="sdf.xacro",
                                        kwargs={"camera_width":self._grasping_conf.ui_camera_resolution_hw[0],
                                                "camera_height":self._grasping_conf.ui_camera_resolution_hw[1],
                                                "frame_rate":1/self._intendedStepLength_sec,
                                                "camera_name": self._grasp_ui_camera_name,
                                                "position_xyz": full_view_cam_xyz,
                                                "orientation_wxyz": full_view_cam_wxyz},)
        spawn_defs.append(self._ui_cam_spawn_def)
        return spawn_defs
