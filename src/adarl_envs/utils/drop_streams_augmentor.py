from __future__ import annotations

from typing import Literal, Mapping

import torch as th

from rreal.algorithms.sac import AugmentedTransitions, DictObs


class DropStreamsAugmentor:
    """SAC transition augmentor for GraspVecEnv's drop command: treats grasping and dropping as two tasks, each with its
    own rewards. The grasp rewards only count with the drop flag off, the drop rewards only with it on, and the others
    always. The rewards that do not count are left out of the critic and actor losses, instead of being trained toward
    some fixed value.

    The critics of the grasp and drop rewards never see the flag switch, so they learn the value of going on with the
    task at hand. The two modes differ in what they do with the transitions in which it switches:
     - "exclude_switch" leaves them out of the critic loss of those rewards. This is unbiased only as long as the switch
       does not depend on the outcome of the action, as in GraspVecEnv, which draws it from the state the step starts
       from.
     - "edit_next_obs" keeps them, computing the target of those rewards with the flag of the observation copied in the
       next one.

    Needs the rewards split and not gated by the flag (GrapVecEnvInitArgs.split_rewards and drop_gates_rewards)."""

    GRASP_REWARDS = ("object_pose", "gripper_pose", "gripper_close", "gripper_grasp", "object_lift")
    DROP_REWARDS = ("drop_contact", "drop_release", "drop_object_xyvel")
    DROP_LABEL_PREFIX = "drop." # GraspVecEnv.STATE_DROP, as the state helper names it in the concatenated observations

    def __init__(self, observation_space, reward_space, mode : Literal["exclude_switch", "edit_next_obs"]):
        if mode not in ("exclude_switch", "edit_next_obs"):
            raise ValueError(f"Unknown mode '{mode}'")
        self._mode = mode
        self._reward_names = [str(n) for n in reward_space.labels.reshape(-1)]
        for group in (self.GRASP_REWARDS, self.DROP_REWARDS):
            if not any(n in group for n in self._reward_names):
                raise ValueError(f"None of {group} is in the reward space, which has {self._reward_names}: are the rewards split?")
        self._flag_columns : dict[str, int] = {}
        for key, space in observation_space.spaces.items():
            labels = getattr(space, "labels", None)
            if labels is None or len(space.shape) != 1:
                continue # e.g. the images
            columns = [i for i, l in enumerate(labels) if str(l).startswith(self.DROP_LABEL_PREFIX)]
            if len(columns) > 1:
                raise ValueError(f"Expected one drop flag in observation '{key}', got {[labels[c] for c in columns]}")
            if len(columns) == 1:
                self._flag_columns[key] = columns[0]
        if len(self._flag_columns) == 0:
            raise ValueError(f"No drop flag in the observations {list(observation_space.spaces)}")
        self._is_grasp = th.as_tensor([n in self.GRASP_REWARDS for n in self._reward_names])
        self._is_drop = th.as_tensor([n in self.DROP_REWARDS for n in self._reward_names])

    def _flag(self, observations : DictObs) -> th.Tensor:
        """Whether the drop flag is on, shape (batch, 1). Works with it observed both in [0,1] and in [-1,1]."""
        key, column = next(iter(self._flag_columns.items()))
        return observations[key][:, column:column+1] > 0.5

    def _with_flag_of(self, next_observations : DictObs, observations : DictObs) -> DictObs:
        """The next observations with the drop flag of the observations."""
        edited = dict(next_observations)
        for key, column in self._flag_columns.items():
            edited[key] = next_observations[key].clone()
            edited[key][:, column] = observations[key][:, column]
        return edited

    def __call__(self, observations : DictObs, actions : th.Tensor, next_observations : DictObs,
                       rewards : th.Tensor, terminateds : th.Tensor) -> AugmentedTransitions:
        drop = self._flag(observations)
        if self._is_grasp.device != drop.device:
            self._is_grasp, self._is_drop = self._is_grasp.to(drop.device), self._is_drop.to(drop.device)
        task_specific = self._is_grasp | self._is_drop
        counts = ~task_specific | (self._is_grasp & ~drop) | (self._is_drop & drop) # (batch, rewards)
        next_observations_by_reward : Mapping[str, DictObs] | None = None
        if self._mode == "exclude_switch":
            switched = drop != self._flag(next_observations)
            critic_mask = counts & ~(task_specific & switched)
        else:
            critic_mask = counts
            edited = self._with_flag_of(next_observations, observations)
            next_observations_by_reward = {n: edited if n in self.GRASP_REWARDS+self.DROP_REWARDS else next_observations
                                           for n in self._reward_names}
        return AugmentedTransitions(observations=observations,
                                    actions=actions,
                                    next_observations=next_observations,
                                    rewards=rewards,
                                    terminated=terminateds,
                                    critic_mask=critic_mask.to(rewards.dtype),
                                    actor_mask=counts.to(rewards.dtype),
                                    next_observations_by_reward=next_observations_by_reward)
