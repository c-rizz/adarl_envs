"""GraspVecEnv's object_pose_from_adapter and link_velocities_from_adapter, on the kyon env of solve_grasp_env.

With both off, as on a real robot, the velocities are zero and the rewards computed from placeholder values are
zeroed. Observing the object (which includes its velocity) without link velocities must be allowed explicitly.
"""
import importlib.util

import pytest

# checked without importing it: adarl picks the MuJoCo GL backend before mujoco's first import
if importlib.util.find_spec("mujoco") is None:
    pytest.skip("mujoco is not installed", allow_module_level=True)
from _env_builders import build_grasp_env, field_index, sub_rewards

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]


def test_observing_the_object_without_link_velocities_needs_the_placeholder(tmp_path):
    with pytest.raises(ValueError, match="allow_link_velocity_placeholder"):
        # the object pose observation includes the object velocity, the position-only one does not
        build_grasp_env(str(tmp_path), {"link_velocities_from_adapter" : False,
                                        "observe_object_pose" : True,
                                        "observe_object_position" : False})


def test_without_link_poses_and_velocities_from_the_adapter(tmp_path):
    grasp = build_grasp_env(str(tmp_path), {"object_pose_from_adapter" : False,
                                            "link_velocities_from_adapter" : False,
                                            "allow_object_pose_placeholder" : True,
                                            "allow_link_velocity_placeholder" : True,
                                            "reward_feet_linvel_weight" : 1.0})
    env = grasp.env
    state = grasp.fresh_state()
    assert (state[env.STATE_GRASPING_VELOCITIES] == 0).all()
    for field in (env.FEET.FEET_VEL_X, env.FEET.FEET_VEL_Y):
        assert (state[env.STATE_FEET][:, 0, field_index(env, env.STATE_FEET, field)] == 0).all()
    rews = sub_rewards(env, state)
    assert rews["feet_linvel"] == 0.0
    assert rews["object_pose"] == 0.0 and rews["gripper_pose"] == 0.0
