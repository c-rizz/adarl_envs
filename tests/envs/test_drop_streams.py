"""The drop command trained as separate reward streams: GraspVecEnv's split and ungated rewards, DropStreamsAugmentor."""
import importlib.util

import pytest
import torch as th

if importlib.util.find_spec("mujoco") is None:
    pytest.skip("mujoco is not installed", allow_module_level=True)
from _env_builders import build_grasp_env, field_index, sub_rewards
from adarl_envs.env.grasp.drop_streams_augmentor import DropStreamsAugmentor

pytestmark = [pytest.mark.mujoco, pytest.mark.slow]


@pytest.fixture(scope="module")
def grasp(tmp_path_factory):
    return build_grasp_env(str(tmp_path_factory.mktemp("grasp")), {
        "drop_command" : True, "drop_gates_rewards" : False, "split_rewards" : True,
        "reward_drop_contact_weight" : 1.0, "reward_drop_release_weight" : 1.0, "reward_drop_object_xyvel_weight" : 1.0,
        "drop_rate_per_sec" : 0.0, "drop_rate_at_goal_per_sec" : 0.0})


def _state(grasp, drop : float):
    env = grasp.env
    state = grasp.fresh_state()
    state[env.STATE_DROP][:, 0, field_index(env, env.STATE_DROP, env.DROP.DROP)] = drop
    return state


def test_rewards_are_split_and_labelled(grasp):
    env = grasp.env
    sub = {}
    rewards = env.compute_rewards(_state(grasp, 0.0), sub_rewards_return=sub)
    assert list(env.single_reward_space.labels) == list(sub)
    assert rewards.shape == (1, len(sub))
    th.testing.assert_close(rewards[0], th.stack([v[0] for v in sub.values()]))


def test_the_flag_does_not_change_the_rewards(grasp):
    off, on = (sub_rewards(grasp.env, _state(grasp, d)) for d in (0.0, 1.0))
    assert off == on
    assert off["drop_release"] > 0, "the gripper is away from the object at the reset"


# drop flag before and after: no drop, switch, drop
FLAGS = [(0.0, 0.0), (0.0, 1.0), (1.0, 1.0)]


def _transitions(grasp):
    env = grasp.env
    obs, next_obs = ({k: th.cat([env.get_observations(_state(grasp, f[i]))[k] for f in FLAGS]) for k in
                      env.get_observations(_state(grasp, 0.0))} for i in (0, 1))
    n = env.single_reward_space.shape[0]
    return obs, th.zeros(3, 2), next_obs, th.zeros(3, n), th.zeros(3, 1)


@pytest.mark.parametrize("mode", ["exclude_switch", "edit_next_obs"])
def test_augmentor(grasp, mode):
    env = grasp.env
    augmentor = DropStreamsAugmentor(env.single_observation_space, env.single_reward_space, mode)
    obs, actions, next_obs, rewards, terminated = _transitions(grasp)
    before = {k: v.clone() for k, v in next_obs.items()}
    out = augmentor(obs, actions, next_obs, rewards, terminated)
    names = list(env.single_reward_space.labels)
    for i, name in enumerate(names):
        if name in augmentor.GRASP_REWARDS:
            critic, actor = [1, 0 if mode == "exclude_switch" else 1, 0], [1, 1, 0]
        elif name in augmentor.DROP_REWARDS:
            critic, actor = [0, 0, 1], [0, 0, 1]
        else:
            critic, actor = [1, 1, 1], [1, 1, 1]
        assert out.critic_mask[:, i].tolist() == critic, name
        assert out.actor_mask[:, i].tolist() == actor, name
    assert out.next_observations is next_obs
    assert all(th.equal(next_obs[k], before[k]) for k in next_obs), "the original next observations were modified"
    if mode == "exclude_switch":
        assert out.next_observations_by_reward is None
    else:
        assert set(out.next_observations_by_reward) == set(names)
        assert out.next_observations_by_reward["joint_position"] is next_obs
        edited = out.next_observations_by_reward["object_pose"]
        assert out.next_observations_by_reward["drop_release"] is edited
        # The observations differ by the flag only, so with that of obs the next ones become the same, for the actor and the critic
        assert not all(th.equal(next_obs[k], obs[k]) for k in obs)
        for k in ("base.vec", "privileged.vec"):
            assert not th.equal(next_obs[k], obs[k]), f"{k} does not have the flag"
            changed = (edited[k] != next_obs[k]).sum(dim=1).tolist()
            assert changed == [0, 1, 0], k
