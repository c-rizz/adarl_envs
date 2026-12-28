"""Reward terms of GraspVecEnv, on the kyon env of solve_grasp_env.

Each test takes the state right after a reset, overwrites only the fields a term reads, and checks
how the term responds: when it is zero, its sign, and how it orders states. Exact values are left
out, so tuning the reward shapes and weights does not break these tests. Every term is enabled, so
the ones solve_grasp_env leaves at zero weight are checked too.
"""
import dataclasses
import importlib.util
import math

import pytest
import torch as th

# checked without importing it: adarl picks the MuJoCo GL backend before mujoco's first import
if importlib.util.find_spec("mujoco") is None:
    pytest.skip("mujoco is not installed", allow_module_level=True)
from _env_builders import build_grasp_env, field_index, sub_rewards
from adarl.utils.vec_state_helper import observation_columns

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]

# disabled in solve_grasp_env, enabled here so the terms show up in the sub-rewards
REWARD_WEIGHTS = {
    "reward_health_weight" :                1.0,
    "reward_joint_power_weight" :           1.0,
    "reward_joint_actacc_weight" :          1.0,
    "reward_joint_position_limit_weight" :  1.0,
    "reward_gripper_grasp_weight" :         1.0,
    "reward_velocity_tracking_weight" :     1.0,
    "reward_yaw_vel_track_weight" :         1.0,
    "reward_feet_slip_weight" :             1.0,
    "reward_safety_weight" :                1.0,
    # the drop command, with the rewards gated by its flag
    "drop_command" :                        True,
    "drop_gates_rewards" :                  True,
    "split_rewards" :                       False,
    "reward_drop_contact_weight" :          1.0,
    "reward_drop_release_weight" :          1.0,
    "reward_drop_object_xyvel_weight" :     1.0,
    # the reset state, which the tests edit, without the drop flag: the tests that need it set it
    "drop_start_probability" :              0.0,
    "drop_rate_per_sec" :                   0.0,
    "drop_rate_at_goal_per_sec" :           0.0,
}


@pytest.fixture(scope="module")
def grasp(tmp_path_factory):
    return build_grasp_env(str(tmp_path_factory.mktemp("grasp")), REWARD_WEIGHTS)


def _rew(grasp, state, name : str) -> float:
    return sub_rewards(grasp.env, state)[name]


def _set_extrinsic(grasp, state, field, value : float):
    env = grasp.env
    state[env.STATE_EXTRINSIC][:, 0, field_index(env, env.STATE_EXTRINSIC, field), 0] = value


def test_rewards_on_the_reset_state_are_finite_and_complete(grasp):
    env = grasp.env
    assert env._object_pose_from_adapter and env._link_velocities_from_adapter, \
        "the grasping and feet-slip terms are zero without the object pose and the link velocities"
    rews = sub_rewards(env, grasp.fresh_state())
    assert set(rews) == {f.name for f in dataclasses.fields(env.SubRewards)}
    assert all(math.isfinite(v) for v in rews.values()), rews


class TestGraspingPoses:

    def _gripper_pose(self, grasp, distance : float) -> float:
        env = grasp.env
        state = grasp.fresh_state()
        poses = state[env.STATE_GRASPING]
        obj = field_index(env, env.STATE_GRASPING, env.GRASPING_POSES.OBJECT_POSE)
        gripper = field_index(env, env.STATE_GRASPING, env.GRASPING_POSES.GRIPPER_POSE)
        poses[:, 0, gripper, :3] = poses[:, 0, obj, :3] + th.tensor([distance, 0.0, 0.0])
        # obj2hand is measured from the gripper points
        state[env.STATE_GRIPPER_POINTS][:, 0] = poses[:, 0, obj, :3].unsqueeze(1) + th.tensor([distance, 0.0, 0.0])
        return _rew(grasp, state, "gripper_pose")

    def _object_pose(self, grasp, distance : float) -> float:
        env = grasp.env
        state = grasp.fresh_state()
        poses = state[env.STATE_GRASPING]
        obj = field_index(env, env.STATE_GRASPING, env.GRASPING_POSES.OBJECT_POSE)
        goal = field_index(env, env.STATE_GRASPING, env.GRASPING_POSES.GOAL_POSE)
        poses[:, 0, obj, :3] = poses[:, 0, goal, :3] + th.tensor([0.0, distance, 0.0])
        return _rew(grasp, state, "object_pose")

    def test_gripper_pose_grows_as_the_gripper_nears_the_object(self, grasp):
        assert self._gripper_pose(grasp, 0.0) > self._gripper_pose(grasp, 0.1) > self._gripper_pose(grasp, 0.5) > 0.0

    def test_object_pose_grows_as_the_object_nears_the_goal(self, grasp):
        assert self._object_pose(grasp, 0.0) > self._object_pose(grasp, 0.1) > self._object_pose(grasp, 0.5) > 0.0


class TestGripperClosing:
    """gripper_close pays for closing near the object, gripper_grasp for closing while touching it."""

    def _state(self, grasp, closed : bool, distance : float, contact : float):
        env = grasp.env
        if len(env._gripper_joint_idxs) == 0:
            pytest.skip("this robot config has no gripper joints")
        state = grasp.fresh_state()
        closes_at_lower = env._grasping_conf.grasping_init_args.gripper_closes_at_lower_limit
        closed_end = 0 if closes_at_lower else 1
        end = closed_end if closed else 1-closed_end
        for j in env._gripper_joint_idxs:
            state[env.STATE_ROBOT][:, 0, j, 0] = env._ctrl_limits[end, j, 0]
        poses = state[env.STATE_GRASPING]
        obj = field_index(env, env.STATE_GRASPING, env.GRASPING_POSES.OBJECT_POSE)
        gripper = field_index(env, env.STATE_GRASPING, env.GRASPING_POSES.GRIPPER_POSE)
        poses[:, 0, gripper, :3] = poses[:, 0, obj, :3] + th.tensor([distance, 0.0, 0.0])
        # obj2hand is measured from the gripper points
        state[env.STATE_GRIPPER_POINTS][:, 0] = poses[:, 0, obj, :3].unsqueeze(1) + th.tensor([distance, 0.0, 0.0])
        state[env.STATE_GRIPPER][:, 0, field_index(env, env.STATE_GRIPPER, env.GRIPPER.OBJECT_CONTACT)] = contact
        return state

    def test_closing_is_rewarded_near_the_object(self, grasp):
        close_distance = grasp.env._grasping_conf.grasping_init_args.gripper_close_distance
        closed_near = _rew(grasp, self._state(grasp, closed=True, distance=0.0, contact=0.0), "gripper_close")
        closed_far = _rew(grasp, self._state(grasp, closed=True, distance=2*close_distance, contact=0.0), "gripper_close")
        open_near = _rew(grasp, self._state(grasp, closed=False, distance=0.0, contact=0.0), "gripper_close")
        assert closed_near > closed_far > 0.0
        assert closed_near > open_near
        assert open_near == pytest.approx(0.0, abs=1e-6)

    def test_grasp_is_rewarded_only_when_closed_on_the_object(self, grasp):
        closed_touching = _rew(grasp, self._state(grasp, closed=True, distance=0.0, contact=1.0), "gripper_grasp")
        closed_not_touching = _rew(grasp, self._state(grasp, closed=True, distance=0.0, contact=0.0), "gripper_grasp")
        open_touching = _rew(grasp, self._state(grasp, closed=False, distance=0.0, contact=1.0), "gripper_grasp")
        assert closed_touching > 0.0
        assert closed_not_touching == 0.0
        assert open_touching == pytest.approx(0.0, abs=1e-6)


class TestBodyPosture:

    def test_height_is_best_at_the_neutral_height_and_symmetric(self, grasp):
        env = grasp.env
        neutral = env._grasping_conf.grasping_init_args.neutral_body_height
        def height(h):
            state = grasp.fresh_state()
            _set_extrinsic(grasp, state, env.EXTRINSIC_FIELDS.BODY_HEIGHT_FROM_GROUND, h)
            return _rew(grasp, state, "height_position")
        assert height(neutral) == 0.0
        assert height(neutral+0.05) < 0.0
        assert height(neutral+0.05) == pytest.approx(height(neutral-0.05), rel=1e-4) # float32 heights
        assert height(neutral+0.1) < height(neutral+0.05)

    def test_pitchnroll_is_best_level(self, grasp):
        env = grasp.env
        def pitchnroll(gx, gy):
            state = grasp.fresh_state()
            _set_extrinsic(grasp, state, env.EXTRINSIC_FIELDS.BODY_REL_GRAVITY_X, gx)
            _set_extrinsic(grasp, state, env.EXTRINSIC_FIELDS.BODY_REL_GRAVITY_Y, gy)
            return _rew(grasp, state, "pitchnroll")
        assert pitchnroll(0.0, 0.0) == 0.0
        assert pitchnroll(0.2, 0.0) < 0.0
        assert pitchnroll(0.2, 0.0) == pytest.approx(pitchnroll(0.0, 0.2))

    def test_body_velocities_are_penalized(self, grasp):
        env = grasp.env
        E = env.EXTRINSIC_FIELDS
        def velocities(vx, vy, vz, yaw):
            state = grasp.fresh_state()
            for field, value in ((E.BODY_ABS_LINVEL_X, vx), (E.BODY_ABS_LINVEL_Y, vy), (E.BODY_ABS_LINVEL_Z, vz), (E.BODY_ABS_ANGVEL_Z, yaw)):
                _set_extrinsic(grasp, state, field, value)
            rews = sub_rewards(env, state)
            return rews["velocity_tracking"], rews["yaw_vel_track"]
        still_lin, still_yaw = velocities(0.0, 0.0, 0.0, 0.0)
        assert still_lin == 0.0 and still_yaw == 0.0
        for v in ((0.3, 0.0, 0.0), (0.0, 0.3, 0.0), (0.0, 0.0, 0.3)):
            assert velocities(*v, 0.0)[0] < 0.0
        assert velocities(0.0, 0.0, 0.0, 0.5)[1] < 0.0


class TestFeetSlip:
    """Penalizes the horizontal speed of the feet that are on the ground."""

    def _feet_slip(self, grasp, vel_x : float, vel_y : float, on_ground : float) -> float:
        env = grasp.env
        state = grasp.fresh_state()
        feet = state[env.STATE_FEET]
        nfeet = feet.shape[-1]
        feet[:, 0] = 0.0
        feet[:, 0, field_index(env, env.STATE_FEET, env.FEET.FEET_ON_GROUND), :] = 1.0
        feet[:, 0, field_index(env, env.STATE_FEET, env.FEET.FEET_ON_GROUND), 0] = on_ground
        feet[:, 0, field_index(env, env.STATE_FEET, env.FEET.FEET_VEL_X), 0] = vel_x
        feet[:, 0, field_index(env, env.STATE_FEET, env.FEET.FEET_VEL_Y), 0] = vel_y
        assert nfeet > 0
        return _rew(grasp, state, "feet_slip")

    def test_sliding_foot_on_the_ground_is_penalized_along_x_and_y(self, grasp):
        still = self._feet_slip(grasp, 0.0, 0.0, 1.0)
        assert self._feet_slip(grasp, 0.5, 0.0, 1.0) < still
        assert self._feet_slip(grasp, 0.0, 0.5, 1.0) < still

    def test_moving_foot_in_the_air_is_not_penalized(self, grasp):
        assert self._feet_slip(grasp, 0.5, 0.5, 0.0) == self._feet_slip(grasp, 0.0, 0.0, 1.0)

    def test_slow_creep_is_penalized_and_fast_slip_is_bounded(self, grasp):
        fastest = self._feet_slip(grasp, 10.0, 0.0, 1.0)
        assert self._feet_slip(grasp, 0.05, 0.0, 1.0) < 0.05*fastest
        assert self._feet_slip(grasp, 1.0, 0.0, 1.0) == pytest.approx(fastest, rel=1e-3)


class TestJointPenalties:

    def test_joint_position_is_best_at_homing(self, grasp):
        env = grasp.env
        homing = env._configuration.homing_ctrl_joints_position
        def position(offset):
            state = grasp.fresh_state()
            state[env.STATE_JOINT_LONGTERM_STATS][:, 0, 0, :] = homing + offset
            return _rew(grasp, state, "joint_position")
        assert position(0.0) > position(0.2) > position(0.4)

    def test_actdiff_penalizes_changing_actions(self, grasp):
        env = grasp.env
        def actdiff(change):
            state = grasp.fresh_state()
            actions = state[env.STATE_ACT_RAW_HIST]
            actions[:, 1:] = 0.0
            actions[:, 0] = change
            return _rew(grasp, state, "joint_actdiff")
        assert actdiff(0.0) > actdiff(0.1) > actdiff(0.5)


class TestSafetyTriggered:

    def _safety(self, grasp, posref : float, limits : float) -> float:
        env = grasp.env
        state = grasp.fresh_state()
        internal = state[env.STATE_INTERNAL]
        internal[:, 0, field_index(env, env.STATE_INTERNAL, env.INTERNAL_FIELDS.SAFETY_POSREF_TRIGGERED), 0] = posref
        internal[:, 0, field_index(env, env.STATE_INTERNAL, env.INTERNAL_FIELDS.SAFETY_LIMITS_TRIGGERED), 0] = limits
        return _rew(grasp, state, "safety_triggered")

    def test_zero_when_nothing_triggered_and_negative_when_triggered(self, grasp):
        assert self._safety(grasp, 0.0, 0.0) == 0.0
        assert self._safety(grasp, 1.0, 0.0) < 0.0
        assert self._safety(grasp, 0.0, 1.0) < 0.0

    @pytest.mark.xfail(strict=True, reason="GraspVecEnv binarizes the safety states (logical_or), so the "
                                           "penalty stays full for the whole safety cooldown decay, "
                                           "unlike LocomotionVecEnv where it follows the decaying state")
    def test_penalty_follows_the_decaying_safety_state(self, grasp):
        assert self._safety(grasp, 0.5, 0.0) == pytest.approx(0.5*self._safety(grasp, 1.0, 0.0))


class TestDrop:
    """The drop command (drop_command, on in solve_grasp_env): with the drop flag on, the object rewards are at their maximum and
    the drop rewards count; the flag switches on during the episodes, by the drop rates or by set_drop, and stays on."""

    def _state(self, grasp, drop : float, gripper_distance : float = 0.0, contact : float = 0.0,
               object_xy_shift : float = 0.0):
        env = grasp.env
        state = grasp.fresh_state()
        state[env.STATE_DROP][:, 0, field_index(env, env.STATE_DROP, env.DROP.DROP)] = drop
        poses = state[env.STATE_GRASPING]
        obj = field_index(env, env.STATE_GRASPING, env.GRASPING_POSES.OBJECT_POSE)
        # obj2hand is measured from the gripper points
        state[env.STATE_GRIPPER_POINTS][:, 0] = poses[:, 0, obj, :3].unsqueeze(1) + th.tensor([gripper_distance, 0.0, 0.0])
        state[env.STATE_GRIPPER][:, 0, field_index(env, env.STATE_GRIPPER, env.GRIPPER.OBJECT_CONTACT)] = contact
        # the object moved horizontally since the step before
        abs_obj = field_index(env, env.STATE_GRASPING, env.GRASPING_POSES.ABS_OBJECT_POSE)
        poses[:, 0, abs_obj, :2] = poses[:, 1, abs_obj, :2] + th.tensor([object_xy_shift, 0.0])
        return state

    def test_drop_rewards_are_zero_without_the_flag(self, grasp):
        rews = sub_rewards(grasp.env, self._state(grasp, drop=0.0, gripper_distance=0.5, contact=1.0, object_xy_shift=0.05))
        assert rews["drop_contact"] == 0.0 and rews["drop_release"] == 0.0 and rews["drop_object_xyvel"] == 0.0

    def test_object_rewards_are_at_their_maximum_with_the_flag(self, grasp):
        far = sub_rewards(grasp.env, self._state(grasp, drop=0.0, gripper_distance=0.5))
        dropping_near = sub_rewards(grasp.env, self._state(grasp, drop=1.0, gripper_distance=0.0))
        dropping_far = sub_rewards(grasp.env, self._state(grasp, drop=1.0, gripper_distance=0.5))
        assert dropping_far["gripper_pose"] > far["gripper_pose"]
        for name in ("object_pose", "gripper_pose", "gripper_close", "gripper_grasp", "object_lift"):
            if name in dropping_far:
                args = grasp.env._grasping_conf.grasping_init_args
                weight = getattr(args, f"reward_{name}_weight")*args.reward_scale
                assert dropping_far[name] == pytest.approx(dropping_near[name]), name
                assert dropping_far[name] == pytest.approx(weight), name

    def test_contact_is_penalized(self, grasp):
        assert _rew(grasp, self._state(grasp, drop=1.0, contact=1.0), "drop_contact") < 0.0
        assert _rew(grasp, self._state(grasp, drop=1.0, contact=0.0), "drop_contact") == 0.0

    def test_release_grows_with_the_distance_and_saturates(self, grasp):
        release_distance = grasp.env._grasping_conf.grasping_init_args.drop_release_distance
        rew = lambda d: _rew(grasp, self._state(grasp, drop=1.0, gripper_distance=d), "drop_release")
        assert rew(0.0) == 0.0
        assert 0.0 < rew(0.5*release_distance) < rew(release_distance)
        assert rew(release_distance) == pytest.approx(rew(3*release_distance))

    def test_object_horizontal_speed_is_penalized(self, grasp):
        rew = lambda shift: _rew(grasp, self._state(grasp, drop=1.0, object_xy_shift=shift), "drop_object_xyvel")
        assert rew(0.0) == 0.0
        assert rew(0.05) < rew(0.005) < 0.0

    def test_flag_switches_on_by_the_rates_and_stays_on(self, grasp):
        env = grasp.env
        args = env._grasping_conf.grasping_init_args
        try:
            env.set_drop(False)
            env._grasping_conf.grasping_init_args = dataclasses.replace(args, drop_rate_per_sec=0.0, drop_rate_at_goal_per_sec=0.0)
            env.pre_step()
            assert env.get_drop()[0] == 0.0, "the flag switched on with zero rates"
            env._grasping_conf.grasping_init_args = dataclasses.replace(args, drop_rate_per_sec=1e6, drop_rate_at_goal_per_sec=1e6)
            env.pre_step()
            assert env.get_drop()[0] == 1.0, "the flag did not switch on with a huge rate"
            env._grasping_conf.grasping_init_args = dataclasses.replace(args, drop_rate_per_sec=0.0, drop_rate_at_goal_per_sec=0.0)
            env.pre_step()
            assert env.get_drop()[0] == 1.0, "the flag switched back off"
        finally:
            env._grasping_conf.grasping_init_args = args
            env.set_drop(False)

    def test_reset_draws_the_flag_from_the_start_probability(self, grasp):
        env = grasp.env
        args = env._grasping_conf.grasping_init_args
        try:
            for probability, expected in ((1.0, 1.0), (0.0, 0.0)):
                env._grasping_conf.grasping_init_args = dataclasses.replace(args, drop_start_probability=probability)
                grasp.runner.reset()
                assert env.get_drop()[0] == expected
                assert env.get_states()[env.STATE_DROP][0, 0, field_index(env, env.STATE_DROP, env.DROP.DROP)].item() == expected, \
                    "the state does not show the flag"
        finally:
            env._grasping_conf.grasping_init_args = args
            env.set_drop(False)


class TestGoalReached:
    """ep_min_obj2goal_dist is the smallest object-goal distance of the episode so far, ep_goal_reached is 1 once it
    gets below success_goal_distance, and both restart with each episode."""

    def _stats_after(self, grasp, step_count : int, obj2goal : float):
        env = grasp.env
        state = grasp.fresh_state()
        poses = state[env.STATE_GRASPING]
        obj = field_index(env, env.STATE_GRASPING, env.GRASPING_POSES.OBJECT_POSE)
        goal = field_index(env, env.STATE_GRASPING, env.GRASPING_POSES.GOAL_POSE)
        poses[:, 0, obj, :3] = poses[:, 0, goal, :3] + th.tensor([obj2goal, 0.0, 0.0])
        state[env.STATE_INTERNAL][:, 0, field_index(env, env.STATE_INTERNAL, env.INTERNAL_FIELDS.STEP_COUNT)] = step_count
        env._update_stats(state)
        infos = env.get_infos(state)
        return float(infos["ep_min_obj2goal_dist"][0]), float(infos["ep_goal_reached"][0])

    def test_min_distance_and_goal_reached_over_an_episode(self, grasp):
        env = grasp.env
        success_distance = env._grasping_conf.grasping_init_args.success_goal_distance
        saved = {k: v.clone() for k, v in env._stats.items()}
        try:
            assert self._stats_after(grasp, 0, 0.3) == (pytest.approx(0.3), 0.0)
            assert self._stats_after(grasp, 1, 0.5*success_distance) == (pytest.approx(0.5*success_distance), 1.0)
            # leaving the goal keeps both
            assert self._stats_after(grasp, 2, 0.3) == (pytest.approx(0.5*success_distance), 1.0)
            # a new episode restarts them
            assert self._stats_after(grasp, 0, 0.3) == (pytest.approx(0.3), 0.0)
        finally:
            env._stats = saved


class TestSuccess:
    """The success info is 1 with the object at its goal while the drop flag is off, and on the ground while it is on."""

    def _success(self, grasp, at_goal : bool, on_ground : bool, drop : float) -> float:
        env = grasp.env
        args = env._grasping_conf.grasping_init_args
        state = grasp.fresh_state()
        poses = state[env.STATE_GRASPING]
        obj = field_index(env, env.STATE_GRASPING, env.GRASPING_POSES.OBJECT_POSE)
        goal = field_index(env, env.STATE_GRASPING, env.GRASPING_POSES.GOAL_POSE)
        obj2goal = (0.5 if at_goal else 2.0)*args.success_goal_distance
        poses[:, 0, obj, :3] = poses[:, 0, goal, :3] + th.tensor([obj2goal, 0.0, 0.0])
        lift = 0.0 if on_ground else 2*args.on_ground_max_lift
        state[env.STATE_OBJECT_LIFT][:, 0, field_index(env, env.STATE_OBJECT_LIFT, env.OBJECT_LIFT.LIFT)] = lift
        state[env.STATE_DROP][:, 0, field_index(env, env.STATE_DROP, env.DROP.DROP)] = drop
        infos = env.get_infos(state)
        assert infos["success"].shape == (env.num_envs,)
        return float(infos["success"][0])

    @pytest.mark.parametrize("at_goal", [False, True])
    @pytest.mark.parametrize("on_ground", [False, True])
    def test_goal_with_the_flag_off_and_ground_with_it_on(self, grasp, at_goal, on_ground):
        assert self._success(grasp, at_goal, on_ground, drop=0.0) == float(at_goal)
        assert self._success(grasp, at_goal, on_ground, drop=1.0) == float(on_ground)

    def test_without_the_drop_command_only_the_goal_counts(self, grasp):
        env = grasp.env
        args = env._grasping_conf.grasping_init_args
        try:
            env._grasping_conf.grasping_init_args = dataclasses.replace(args, drop_command=False)
            assert self._success(grasp, at_goal=True, on_ground=False, drop=1.0) == 1.0
            assert self._success(grasp, at_goal=False, on_ground=True, drop=1.0) == 0.0
        finally:
            env._grasping_conf.grasping_init_args = args


class TestDropCorrect:
    """The drop_correct info is 1 with the object on the ground while the drop flag is on, and off it while it is off."""

    def _drop_correct(self, grasp, lift : float, drop : float) -> float:
        env = grasp.env
        state = grasp.fresh_state()
        state[env.STATE_OBJECT_LIFT][:, 0, field_index(env, env.STATE_OBJECT_LIFT, env.OBJECT_LIFT.LIFT)] = lift
        state[env.STATE_DROP][:, 0, field_index(env, env.STATE_DROP, env.DROP.DROP)] = drop
        infos = env.get_infos(state)
        assert infos["drop_correct"].shape == (env.num_envs,)
        return float(infos["drop_correct"][0])

    @pytest.mark.parametrize("lifted, drop, expected", [(False, 1.0, 1.0), (True, 1.0, 0.0), (False, 0.0, 0.0), (True, 0.0, 1.0)])
    def test_follows_the_flag_and_the_height(self, grasp, lifted, drop, expected):
        max_lift = grasp.env._grasping_conf.grasping_init_args.on_ground_max_lift
        assert self._drop_correct(grasp, 2*max_lift if lifted else 0.0, drop) == expected

    def test_without_the_drop_command_the_flag_counts_as_off(self, grasp):
        env = grasp.env
        args = env._grasping_conf.grasping_init_args
        try:
            env._grasping_conf.grasping_init_args = dataclasses.replace(args, drop_command=False)
            assert self._drop_correct(grasp, 2*args.on_ground_max_lift, 1.0) == 1.0
            assert self._drop_correct(grasp, 0.0, 1.0) == 0.0
        finally:
            env._grasping_conf.grasping_init_args = args


class TestObjectPositionHistory:
    """The base group observes object_position_history_length steps of the object position, the current one first."""

    def _observed(self, env, state):
        """The object position steps in the base observation, in meters."""
        columns = observation_columns(env.single_observation_space, env.STATE_VIEWED_OBJECT, env.VIEWED_OBJECT.POS)
        assert list(columns) == ["base.vec"], "only the base group observes it"
        obs = env._state_helper.observe(state)["base.vec"]
        return obs[0, columns["base.vec"]].view(-1, 3)*10 # normalized from [-10, 10] to [-1, 1]

    def test_past_positions_shift_back_and_keep_their_noise(self, grasp):
        env = grasp.env
        history = env._grasping_conf.grasping_init_args.object_position_history_length
        assert history > 1
        state = grasp.fresh_state()
        noise_name = env.STATE_VIEWED_OBJECT+"_noise_base"
        substate_names = (env.STATE_VIEWED_OBJECT, noise_name)
        before = self._observed(env, state)
        assert before.shape == (history, 3)
        new_pos = th.tensor([[0.5, -0.2, 0.1]], dtype=state[env.STATE_VIEWED_OBJECT].dtype)
        helper = env._state_helper.sub_helpers[env.STATE_VIEWED_OBJECT]
        state[env.STATE_VIEWED_OBJECT] = helper.update({env.VIEWED_OBJECT.POS : new_pos}, state[env.STATE_VIEWED_OBJECT])
        state[noise_name] = env._state_helper._all_noise_generators[noise_name].update(state[noise_name])
        after = self._observed(env, state)
        assert all(state[n].shape[1] == history for n in substate_names)
        assert th.allclose(after[1:], before[:-1], atol=1e-5)
        assert th.allclose(after[0], new_pos[0], atol=0.05) # the noise is of a few mm

    def test_history_of_one_keeps_the_labels_of_the_older_policies(self, tmp_path):
        """SAC refuses to load a model whose observation labels differ from the environment's."""
        env = build_grasp_env(str(tmp_path), {**REWARD_WEIGHTS, "object_position_history_length" : 1}).env
        assert observation_columns(env.single_observation_space, env.STATE_VIEWED_OBJECT) == {}
        columns = observation_columns(env.single_observation_space, env.STATE_GRASPING_OBS, env.GRASPING_OBS.VIEWED_OBJECT_POS)
        assert list(columns) == ["base.vec"]
        labels = [str(env.single_observation_space.spaces["base.vec"].labels[c]) for c in columns["base.vec"]]
        assert labels == [f"grasp_obs.[0,VIEWED_OBJECT_POS,{i}]" for i in range(3)]


class TestEpisodeWithoutReinit:
    """An episode that starts without reinitializing the robot leaves a held object in the gripper and only changes the
    goal. An object that is not held is placed on the ground, as in the other episodes."""

    @pytest.fixture()
    def built(self, tmp_path):
        # every episode after the first starts without reinitializing the robot
        return build_grasp_env(str(tmp_path), {**REWARD_WEIGHTS, "init_on_reset_ratio" : 0.0, "blind_episodes_ratio" : 0.0})

    def _object_pose(self, env) -> th.Tensor:
        return env._adapter.getLinksPose(env._object_link_id, use_com_pose=False)[0, 0].clone()

    def _start_episode(self, built, lift : float, hand_distance : float) -> tuple[th.Tensor, th.Tensor]:
        """Raises the object by lift, starts an episode with the gripper at hand_distance from the object, and gives the
        object's pose before and after."""
        env = built.env
        pose = self._object_pose(env)
        pose[2] += lift
        env._adapter.setLinksStateDirect(link_names=[env._grasping_conf.grasping_init_args.target_object_link],
                                         link_states_pose_vel=th.cat([pose, th.zeros(6)]).view(1, 1, 13),
                                         vec_mask=th.ones(1, dtype=th.bool))
        env._reinit_state(vec_mask=th.ones(1, dtype=th.bool), adapter_data=env._get_adapter_data())
        state = env._current_state
        obj = field_index(env, env.STATE_GRASPING, env.GRASPING_POSES.OBJECT_POSE)
        state[env.STATE_GRIPPER_POINTS][:, 0] = (state[env.STATE_GRASPING][:, 0, obj, :3].unsqueeze(1)
                                                 + th.tensor([hand_distance, 0.0, 0.0]))
        before = self._object_pose(env)
        env.initialize_episodes(vec_mask=th.ones(1, dtype=th.bool))
        assert not env._current_episode_config.vec_init_on_reset[0]
        return before, self._object_pose(env)

    def test_held_object_stays_and_the_goal_changes(self, built):
        env = built.env
        config = env._grasping_episode_config
        goal, rest = env.get_goals().clone(), config.object_rest_half_height.clone()
        initial = config.initial_object_pose.clone()
        before, after = self._start_episode(built, lift=0.3, hand_distance=0.02)
        assert th.allclose(before, after, atol=1e-4), "the object was moved"
        assert not th.allclose(goal[:, :3], env.get_goals()[:, :3], atol=1e-3), "the goal did not change"
        assert th.equal(rest, config.object_rest_half_height) and th.equal(initial, config.initial_object_pose)
        lift = env.get_states()[env.STATE_OBJECT_LIFT][0, 0, 0, 0].item()
        assert lift == pytest.approx(0.3, abs=0.02)

    @pytest.mark.parametrize("lift, hand_distance", [(0.3, 0.3), (0.0, 0.02)])
    def test_object_not_held_is_placed_on_the_ground(self, built, lift, hand_distance):
        env = built.env
        before, after = self._start_episode(built, lift=lift, hand_distance=hand_distance)
        assert not th.allclose(before[:2], after[:2], atol=1e-3), "the object was not placed again"
        assert after[2].item() == pytest.approx(env._grasping_episode_config.initial_object_pose[0, 2].item(), abs=1e-3)

    def test_model_values_stay_those_being_simulated(self, built):
        env = built.env
        config = env._current_episode_config
        names = ("link_masses_ratios", "link_frictions_ratios", "joint_armatures_ratios", "joint_dampings_ratios",
                 "joint_frictionlosses_ratios", "link_coms_diffs", "link_scales")
        for name in names:
            getattr(config, name).fill_(1.23)
        self._start_episode(built, lift=0.3, hand_distance=0.02)
        for name in names:
            assert (getattr(config, name) == 1.23).all(), f"{name} changed without altering the model"


class TestObjectPosInGoalFrame:
    """privileged_object_pos_in_goal_frame gives the critic the object position in the goal's frame: levelled, turned
    with the body's yaw, at the body's horizontal position, and with z as the absolute height."""

    def test_only_the_privileged_group_observes_it(self, grasp):
        env = grasp.env
        columns = observation_columns(env.single_observation_space, env.STATE_GRASPING_OBS, env.GRASPING_OBS.OBJECT_POS_IN_GOAL_FRAME)
        assert list(columns) == ["privileged.vec"] and len(columns["privileged.vec"]) == 3

    def test_without_it_the_labels_are_those_of_the_older_policies(self, tmp_path):
        env = build_grasp_env(str(tmp_path), {**REWARD_WEIGHTS, "privileged_object_pos_in_goal_frame" : False}).env
        assert observation_columns(env.single_observation_space, env.STATE_GRASPING_OBS, env.GRASPING_OBS.OBJECT_POS_IN_GOAL_FRAME) == {}

    def test_matches_the_goal_when_the_object_is_there_with_the_body_tilted(self, grasp):
        """With the body moved, turned and tilted, an object placed at the goal has the goal's coordinates."""
        env = grasp.env
        all_vecs = th.ones(1, dtype=th.bool)
        roll, pitch, yaw = 0.2, -0.3, 0.8
        cr, sr, cp, sp, cy, sy = (f(a/2) for a in (roll, pitch, yaw) for f in (math.cos, math.sin))
        body_pose = th.tensor([[0.3, -0.4, 0.6, sr*cp*cy-cr*sp*sy, cr*sp*cy+sr*cp*sy, cr*cp*sy-sr*sp*cy, cr*cp*cy+sr*sp*sy]])
        try:
            env._adapter.setLinksStateDirect(link_names=[env._configuration.main_body_link],
                                             link_states_pose_vel=th.cat([body_pose, th.zeros(1, 6)], dim=1).view(1, 1, 13),
                                             vec_mask=all_vecs)
            goal = env.get_goals()[0, :3]
            # from the frame's definition: turned by the yaw only, z kept
            object_pos = th.stack([body_pose[0, 0] + math.cos(yaw)*goal[0] - math.sin(yaw)*goal[1],
                                   body_pose[0, 1] + math.sin(yaw)*goal[0] + math.cos(yaw)*goal[1],
                                   goal[2]])
            env._adapter.setLinksStateDirect(link_names=[env._grasping_conf.grasping_init_args.target_object_link],
                                             link_states_pose_vel=th.cat([object_pos, th.tensor([0., 0., 0., 1.]), th.zeros(6)]).view(1, 1, 13),
                                             vec_mask=all_vecs)
            env._reinit_state(vec_mask=all_vecs, adapter_data=env._get_adapter_data())
            obs = env.get_states()[env.STATE_GRASPING_OBS][0, 0]
            in_goal_frame = obs[field_index(env, env.STATE_GRASPING_OBS, env.GRASPING_OBS.OBJECT_POS_IN_GOAL_FRAME)]
            in_body_frame = obs[field_index(env, env.STATE_GRASPING_OBS, env.GRASPING_OBS.OBJECT_POS)]
            assert th.allclose(in_goal_frame, goal.to(in_goal_frame.dtype), atol=1e-4)
            assert not th.allclose(in_body_frame, goal.to(in_body_frame.dtype), atol=0.05), "the body was not tilted"
        finally:
            grasp.runner.reset()


class TestPrivilegedFeetState:
    """privileged_feet_state gives the critic each foot's horizontal velocity, in the body's heading frame, and contact."""

    def test_only_the_privileged_group_observes_it(self, grasp):
        env = grasp.env
        for field in env.FEET:
            columns = observation_columns(env.single_observation_space, env.STATE_FEET, field)
            assert list(columns) == ["privileged.vec"] and len(columns["privileged.vec"]) == 4

    def test_without_it_the_labels_are_those_of_the_older_policies(self, tmp_path):
        env = build_grasp_env(str(tmp_path), {**REWARD_WEIGHTS, "privileged_feet_state" : False}).env
        for field in env.FEET:
            assert observation_columns(env.single_observation_space, env.STATE_FEET, field) == {}

    def test_velocity_is_along_the_heading_axes(self, grasp):
        """The robot turned by yaw and moving forward along its heading: every foot moves along x only."""
        env = grasp.env
        all_vecs = th.ones(1, dtype=th.bool)
        yaw, speed = 0.8, 0.3
        body_state = th.tensor([[0.3, -0.4, 0.6, 0.0, 0.0, math.sin(yaw/2), math.cos(yaw/2),
                                 speed*math.cos(yaw), speed*math.sin(yaw), 0.0, 0.0, 0.0, 0.0]])
        try:
            env._adapter.setLinksStateDirect(link_names=[env._configuration.main_body_link],
                                             link_states_pose_vel=body_state.view(1, 1, 13),
                                             vec_mask=all_vecs)
            joints = env._configuration.joints_agent_controlled
            joint_states = env._adapter.getJointsState(joints).clone()
            joint_states[:, :, 1:] = 0.0
            env._adapter.setJointsStateDirect(joint_names=joints, joint_states_pve=joint_states[:, :, :3], vec_mask=all_vecs)
            env._reinit_state(vec_mask=all_vecs, adapter_data=env._get_adapter_data())
            feet = env.get_states()[env.STATE_FEET][0, 0]
            vel_x = feet[field_index(env, env.STATE_FEET, env.FEET.FEET_VEL_X)]
            vel_y = feet[field_index(env, env.STATE_FEET, env.FEET.FEET_VEL_Y)]
            assert th.allclose(vel_x, th.full_like(vel_x, speed), atol=1e-3)
            assert th.allclose(vel_y, th.zeros_like(vel_y), atol=1e-3)
        finally:
            grasp.runner.reset()
