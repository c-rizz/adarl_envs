#!/usr/bin/env python3
"""Evaluates a trained grasp policy over many episodes, stepping parallelized envs.

Like grasp_play.py, but the envs are built with the vecenv builder (as in training) and
the episodes are collected in parallel by adarl.utils.utils.evaluatePolicyVec.
"""
from __future__ import annotations
import inspect
import os
import pickle
import time
from typing import Any

import numpy as np
import torch as th
import yaml

import adarl.utils.dbg.ggLog as ggLog
import adarl.utils.session
import adarl.utils.sigint_handler
import adarl.utils.utils
from adarl.utils.utils import evaluatePolicyVec
from adarl_envs.experiments.grasp_builder import grasp_vecenv_builder
from adarl_envs.experiments.grasp_play import grasp_builder_and_args
from rreal.algorithms.rl_agent import load_agent
from rreal.algorithms.sac import SAC, compare_dicts


def runFunction(seed, folderName, resumeModelFile, run_id, args):
    _, env_builder_args, _ = grasp_builder_and_args(args)
    evaluate(seed, folderName, run_id, args,
             env_builder_args = env_builder_args,
             num_envs = args["num_envs"],
             episodes = args["episodes"],
             deterministic = not args["stochastic"])
    return 0 # launchRun treats any non-zero return as a failed run


def evaluate(seed, folderName, run_id, args,
             env_builder_args : dict[str,Any],
             num_envs : int,
             episodes : int,
             deterministic : bool):
    ggLog.info("Starting run")
    log_folder, session = adarl.utils.session.adarl_startup(__file__,
                                                            inspect.currentframe(),
                                                            seed=seed,
                                                            folderName=folderName,
                                                            experiment_name=os.path.basename(__file__),
                                                            run_id=run_id,
                                                            run_comment=args["comment"],
                                                            use_wandb=False)

    if args["agent_device"].lower() == "cuda":
        device = adarl.utils.utils.torch_selectBestGpu()
    else:
        device = th.device(args["agent_device"])

    ggLog.info(f"Building {num_envs} envs...")
    env = grasp_vecenv_builder( seed=seed+100000000,
                                run_folder=log_folder+"/eval",
                                num_envs=num_envs,
                                env_builder_args=env_builder_args,
                                env_name="eval")
    ggLog.info("Built")
    try:
        # Registers the ASAC feature extractors (e.g. DecoupledExtractor): the camera-based grasp
        # policies are ASAC, and their checkpoints cannot be rebuilt without them.
        import lateral_rl.ASAC3 # noqa: F401
        model = load_agent(args["model"], device)
        if isinstance(model, SAC):
            # Only the actor runs here, so only its observations must match: the critic's (the
            # privileged group) legitimately differ.
            model.check_env_space(env.single_observation_space, env.single_action_space, check_critic_observations=False)
        try:
            trained_env_builder_args = model.get_reference_init_args()["env_builder_args"]
            equal, diffs = compare_dicts(env_builder_args, trained_env_builder_args)
            if not equal:
                ggLog.warn(f"Loaded model was trained with different env args: \n{diffs}")
        except Exception as e:
            ggLog.warn(f"Could not compare env args with trained model: {type(e)}: {e}")

        t0 = time.monotonic()
        results = evaluatePolicyVec(vec_env=env,
                                    model=model,
                                    episodes=episodes,
                                    deterministic=deterministic,
                                    progress_bar=args["progress_bar"])
        tf = time.monotonic()
    finally:
        env.close()

    ggLog.info(f"Evaluated {results['collected_episodes']} episodes in {tf-t0:.2f}s:\n"
               f"    episode reward: {results['reward_mean']:.3f} +/- {results['reward_std']:.3f} std,"
               f" ci = {1.96*results['reward_std']/np.sqrt(episodes):.3f}\n"
               f"    episode length: {results['steps_mean']:.2f} +/- {results['steps_std']:.2f} std\n"
               f"    terminated: {results['terminal_count']}, truncated: {results['truncation_count']}\n"
               f"    fps: {results['fps']:.2f}\n"
               f"    avg pred time: {results['avg_pred_time']:.5f}s, avg step time: {results['avg_step_time']:.5f}s\n"
               f"    deterministic: {deterministic}")

    output_path = os.path.join(log_folder, "eval_results")
    results_readable = {k: v.tolist() if isinstance(v, (np.ndarray, np.generic)) else v for k,v in results.items()}
    with open(output_path+".yaml", "w") as f:
        yaml.dump(results_readable, f, default_style=None)
    with open(output_path+".pkl", "wb") as f:
        pickle.dump(results, f)
    ggLog.info(f"Results saved to {output_path}.[yaml|pkl]")
    return results


if __name__ == "__main__":
    import argparse
    from adarl.utils.session import launchRun

    ap = argparse.ArgumentParser()
    ap.add_argument("--seedsOffset", default=0, type=int, help="Offset the used seeds by this amount")
    ap.add_argument("--comment", required=True, type=str, help="Comment explaining what this run is about")
    ap.add_argument("--model", required=True, type=str, help="Model to load")
    ap.add_argument("--mode", default="mjx", type=str, help="Adapter to use ('mjx'/'mujoco'/'pybullet')")
    ap.add_argument("--robot", default="kyon", type=str, help="Robot to be used ('kyon'/'centauro'/'franka')")
    ap.add_argument("--num-envs", default=64, type=int, help="Number of parallel envs")
    ap.add_argument("--episodes", default=256, type=int, help="Number of episodes to evaluate over")
    ap.add_argument("--stochastic", default=False, action='store_true', help="Force the policy to be stochastic")
    ap.add_argument("--resolution", default=240, type=int, help="Vertical resolution of the observation camera's rendering")
    ap.add_argument("--no-obs-cam", default=False, action='store_true', help="Do not use observation camera")
    ap.add_argument("--agent-device", default="cuda", type=str, help="Device to load the model on (cpu or cuda)")
    ap.add_argument("--progress-bar", default=False, action='store_true', help="Show a progress bar")
    args = vars(ap.parse_args())
    # Options read by grasp_builder_and_args that make no sense for a headless parallel evaluation
    args.update({"record" : False, "verbose_recording" : False, "gui" : False, "rt_factor" : 1.0})

    launchRun(  seedsNum=1,
                seedsOffset=args["seedsOffset"],
                runFunction=runFunction,
                maxProcs=1,
                launchFilePath=__file__,
                resumeFolder=None,
                args=args,
                debug_level=-10,
                start_adarl=False,
                pkgs_to_save=["adarl","adarl_envs"])
