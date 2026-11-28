#!/usr/bin/env python3
"""Evaluates a trained locomotion policy and relates its bad episodes to their goals, terrain and randomizations.

The env is rebuilt from the env builder args stored in the checkpoint, so it matches the one the policy was
trained in. The rollout records, at every step, the goal, the velocity and yaw rate tracking errors and the
body position, and, at the start of every episode, the randomizations it was sampled with. The analysis then
writes to the run folder:
  - episodes.csv and steps.npz: the raw data, which --analyze can reload without a new rollout
  - report.pdf: all the results, the text report followed by the plots
  - report.txt: the text report alone
The text report has the Spearman correlation of each episode parameter with the episode tracking error and
with falling, a linear model of the error on the ranks of all the parameters together (to separate parameters
that move together, as the goal ones do), if scikit-learn is installed boosted trees predicting the error,
with the permutation importance of each parameter and how much of the error comes from interactions, and the
error by goal speed and yaw rate and by body position. The plots show the error and the fall rate in quantile
bins of each parameter, the per-step error over goal speed and goal yaw rate, the per-step error and the falls
over the body xy position, and the boosted trees' partial dependence on the most important parameters.
The randomizations are sampled independently of each other and of the goals, so a parameter whose bins show
a different error is a cause of it, not only correlated with it. Per-step errors only count steps at least
--settle-sec after a goal change, so that the transients after a new goal do not dominate.
"""
from __future__ import annotations
import copy
import inspect
import os
from typing import Any

import numpy as np
import torch as th

import adarl.utils.dbg.ggLog as ggLog
import adarl.utils.session
import adarl.utils.sigint_handler
import adarl.utils.utils


def runFunction(seed, folderName, resumeModelFile, run_id, args):
    log_folder, session = adarl.utils.session.adarl_startup(__file__,
                                                            inspect.currentframe(),
                                                            seed=seed,
                                                            folderName=folderName,
                                                            experiment_name=os.path.basename(__file__),
                                                            run_id=run_id,
                                                            run_comment=args["comment"],
                                                            use_wandb=False)
    if args["analyze"] is not None:
        data_folder = args["analyze"]
    else:
        rollout(seed, log_folder, args)
        data_folder = log_folder
    analyze(data_folder, log_folder, settle_sec=args["settle_sec"])
    return 0 # launchRun treats any non-zero return as a failed run


# ------------------------------------------------------------------ rollout

def _episode_params(env) -> dict[str, th.Tensor]:
    """The randomizations and goal-independent settings of the current episode of each env, as (num_envs,) tensors."""
    n = env.num_envs
    cfg = env._current_episode_config
    lcfg = env._locomotion_episode_config
    params : dict[str, th.Tensor] = {}
    def add(name : str, t : th.Tensor | None, reductions : tuple[str,...] = ("mean",)):
        if t is None or t.numel() == 0:
            return
        t = t.reshape(n, -1).float()
        for r in reductions:
            params[f"{name}_{r}"] = getattr(t, r)(dim=1) if r == "mean" else (t.amin(dim=1) if r == "min" else t.amax(dim=1))
    add("gains_stiffness_factor",   cfg.randomized_stiffness_factor, ("mean","min"))
    add("gains_damping_factor",     cfg.randomized_damping_factor,   ("mean","min"))
    add("action_delay",             cfg.action_delay_mu)
    add("link_mass_ratio",          cfg.link_masses_ratios,          ("mean","min","max"))
    if cfg.link_frictions_ratios is not None and cfg.link_frictions_ratios.numel() > 0:
        add("link_slide_friction_ratio", cfg.link_frictions_ratios[...,0], ("mean","min"))
    if cfg.link_coms_diffs is not None and cfg.link_coms_diffs.numel() > 0:
        coms = cfg.link_coms_diffs.reshape(n, -1, 3).float()
        for i, axis in enumerate("xyz"):
            params[f"link_com_diff_{axis}_mean"] = coms[...,i].mean(dim=1)
        params["link_com_diff_norm_max"] = th.linalg.norm(coms, dim=2).amax(dim=1)
    add("joint_armature_ratio",     cfg.joint_armatures_ratios)
    add("joint_damping_ratio",      cfg.joint_dampings_ratios)
    add("joint_frictionloss_ratio", cfg.joint_frictionlosses_ratios)
    add("reference_filter_freq",    cfg.joint_reference_filter_freqs)
    add("link_scale",               cfg.link_scales)
    params["spawn_x"] = cfg.vec_body_pose_xyzxyzw[:,0].float()
    params["spawn_y"] = cfg.vec_body_pose_xyzxyzw[:,1].float()
    for f in dataclass_fields(lcfg):
        if f.startswith("reward_weight_"):
            add(f, getattr(lcfg, f))
    return params # the constant ones are left out by the analysis


def dataclass_fields(obj) -> list[str]:
    import dataclasses
    return [f.name for f in dataclasses.fields(obj)]


def rollout(seed : int, log_folder : str, args : dict[str,Any]):
    import pandas as pd
    from adarl.utils.tensor_trees import map_tensor_tree
    from adarl_envs.env.LocomotionVecEnv import LocomotionVecEnv
    from adarl_envs.env.env_utils import planar_tracking_error_vec
    from adarl_envs.experiments.loco_builder import named_loco_venv_builder
    from rreal.algorithms.rl_agent import load_agent

    if args["agent_device"].lower() == "cuda":
        device = adarl.utils.utils.torch_selectBestGpu()
    else:
        device = th.device(args["agent_device"])
    model = load_agent(args["model"], device)
    env_builder_args = copy.deepcopy(model.get_reference_init_args()["env_builder_args"])
    env_builder_args["video_save_freq"] = 0 # no recorder wrapper: the base env is read directly
    step_length_sec = env_builder_args["stepLength_sec"]
    ggLog.info(f"Building {args['num_envs']} envs with the env args stored in the model...")
    vec_env = named_loco_venv_builder(seed=seed+100000000,
                                      run_folder=log_folder+"/eval",
                                      num_envs=args["num_envs"],
                                      env_builder_args=env_builder_args,
                                      env_name="eval")
    runner = vec_env.vec_runner
    env = runner.get_base_env()
    if not isinstance(env, LocomotionVecEnv):
        raise RuntimeError(f"Expected a LocomotionVecEnv, got {type(env)}")
    n = env.num_envs
    settle_steps = int(round(args["settle_sec"]/step_length_sec))

    def idx(substate : str, field) -> int:
        return int(env._state_helper.sub_helpers[substate].field_idx(field)[0])
    lf, ef = env.LOCOMOTION_FIELDS, env.EXTRINSIC_FIELDS
    i_goal_dir = [idx(env.STATE_LOCOMOTION, f) for f in (lf.GOAL_LINVEL_REL_DIRECTION_X, lf.GOAL_LINVEL_REL_DIRECTION_Y, lf.GOAL_LINVEL_REL_DIRECTION_Z)]
    i_goal_speed, i_goal_yaw = idx(env.STATE_LOCOMOTION, lf.GOAL_LINVEL_SPEED), idx(env.STATE_LOCOMOTION, lf.GOAL_YAW_VEL)
    i_env_track_err = idx(env.STATE_LOCOMOTION, lf.SMOOTHED_TRACKING_ERROR)
    i_linvel = [idx(env.STATE_EXTRINSIC, f) for f in (ef.BODY_REL_LINVEL_X, ef.BODY_REL_LINVEL_Y, ef.BODY_REL_LINVEL_Z)]
    i_angvel = [idx(env.STATE_EXTRINSIC, f) for f in (ef.BODY_REL_ANGVEL_X, ef.BODY_REL_ANGVEL_Y, ef.BODY_REL_ANGVEL_Z)]
    i_gravity = [idx(env.STATE_EXTRINSIC, f) for f in (ef.BODY_REL_GRAVITY_X, ef.BODY_REL_GRAVITY_Y, ef.BODY_REL_GRAVITY_Z)]
    i_x, i_y = idx(env.STATE_EXTRINSIC, ef.BODY_ABS_POS_X), idx(env.STATE_EXTRINSIC, ef.BODY_ABS_POS_Y)

    def episode_goals() -> th.Tensor:
        """The goals as sampled, which change only when they are resampled (the state ones move with the body)."""
        lcfg = env._locomotion_episode_config
        vel_goal = lcfg.goal_rel_vel_vec_xys if lcfg.goal_rel_vel_vec_xys is not None else lcfg.goal_abs_vel_vec_xys
        return th.cat([vel_goal.reshape(n,-1), lcfg.goal_yaw_vel_vec.reshape(n,-1),
                       lcfg.goal_heading_rel_vec_yaw.reshape(n,-1), lcfg.goal_abs_height_vec_z.reshape(n,-1)], dim=1).clone()

    steps_cols = {k : [] for k in ["env", "episode", "ep_step", "since_goal_change", "goal_speed", "goal_yaw_vel",
                                   "vel_err", "yaw_vel_err", "body_speed", "env_smoothed_vel_err", "x", "y", "terminated"]}
    episodes : list[dict[str, Any]] = []
    model.eval()
    try:
        with th.no_grad():
            obs, _ = vec_env.reset(seed=seed)
            params = _episode_params(env)
            episode_ids = th.arange(n, device=env._th_device)
            next_episode_id = n
            ep_steps = th.zeros(n, dtype=th.long, device=env._th_device)
            since_goal_change = th.zeros(n, dtype=th.long, device=env._th_device)
            prev_goal = None
            acc = {k : th.zeros(n, device=env._th_device) for k in ["vel_err", "yaw_vel_err", "settled_steps",
                                                                  "goal_speed", "goal_speed_max", "goal_yaw_vel_abs",
                                                                  "goal_changes"]}
            for t in range(args["steps"]):
                state = env.get_states()
                locom = state[env.STATE_LOCOMOTION][:,0,:,0]
                extr = state[env.STATE_EXTRINSIC][:,0,:,0]
                goals = episode_goals()
                goal_changed = ep_steps == 0
                if prev_goal is not None:
                    goal_changed |= (goals - prev_goal).abs().amax(dim=1) > 1e-6
                prev_goal = goals
                since_goal_change = th.where(goal_changed, 0, since_goal_change + 1)
                # as the env computes them: in the body frame, on the plane orthogonal to gravity
                body_linvel, gravity = extr[:,i_linvel], extr[:,i_gravity]
                goal_rel_linvel = locom[:,i_goal_dir]*locom[:,i_goal_speed].unsqueeze(1)
                vel_err = planar_tracking_error_vec(body_linvel, gravity, goal_rel_linvel).view(n)
                g_normalized = gravity/th.linalg.norm(gravity, dim=1, keepdim=True)
                planar_linvel = body_linvel - (body_linvel*g_normalized).sum(dim=1, keepdim=True)*g_normalized
                yaw_vel = -(extr[:,i_angvel]*g_normalized).sum(dim=1) # gravity points down
                goal_yaw = locom[:,i_goal_yaw]
                yaw_vel_err = (goal_yaw - yaw_vel).abs()
                settled = (since_goal_change >= settle_steps).float()
                acc["vel_err"]          += vel_err*settled
                acc["yaw_vel_err"]      += yaw_vel_err*settled
                acc["settled_steps"]    += settled
                acc["goal_speed"]       += locom[:,i_goal_speed]
                acc["goal_speed_max"]    = th.maximum(acc["goal_speed_max"], locom[:,i_goal_speed])
                acc["goal_yaw_vel_abs"] += goal_yaw.abs()
                acc["goal_changes"]     += goal_changed.float()

                obs = map_tensor_tree(obs, lambda leaf: th.as_tensor(leaf, device=model.input_device()))
                actions, _ = model.predict(obs, deterministic=not args["stochastic"])
                (_, obs, _, terminated, truncated, _, _, reinit_done) = runner.step(th.as_tensor(actions, device=env._th_device))
                ep_steps += 1

                for k, v in [("env", th.arange(n, device=env._th_device)), ("episode", episode_ids), ("ep_step", ep_steps-1),
                             ("since_goal_change", since_goal_change), ("goal_speed", locom[:,i_goal_speed]),
                             ("goal_yaw_vel", goal_yaw), ("vel_err", vel_err), ("yaw_vel_err", yaw_vel_err),
                             ("body_speed", th.linalg.norm(planar_linvel, dim=1)), ("env_smoothed_vel_err", locom[:,i_env_track_err]),
                             ("x", extr[:,i_x]), ("y", extr[:,i_y]), ("terminated", terminated)]:
                    steps_cols[k].append(v.detach().clone())

                ended = (terminated | truncated).view(n)
                if th.any(ended):
                    ended_ids = th.nonzero(ended).view(-1).tolist()
                    p_cpu = {k : v[ended].cpu().numpy() for k, v in params.items()}
                    a_cpu = {k : v[ended].cpu().numpy() for k, v in acc.items()}
                    term_cpu = terminated.view(n)[ended].cpu().numpy()
                    steps_cpu = ep_steps[ended].cpu().numpy()
                    ids_cpu = episode_ids[ended].cpu().numpy()
                    for j, e in enumerate(ended_ids):
                        settled_steps = a_cpu["settled_steps"][j]
                        row = {"episode" : int(ids_cpu[j]), "env" : e, "steps" : int(steps_cpu[j]),
                               "fell" : bool(term_cpu[j]),
                               "vel_err" : a_cpu["vel_err"][j]/settled_steps if settled_steps > 0 else np.nan,
                               "yaw_vel_err" : a_cpu["yaw_vel_err"][j]/settled_steps if settled_steps > 0 else np.nan,
                               "goal_speed_mean" : a_cpu["goal_speed"][j]/steps_cpu[j],
                               "goal_speed_max" : a_cpu["goal_speed_max"][j],
                               "goal_yaw_vel_abs_mean" : a_cpu["goal_yaw_vel_abs"][j]/steps_cpu[j],
                               "goal_changes" : a_cpu["goal_changes"][j]}
                        row.update({k : float(v[j]) for k, v in p_cpu.items()})
                        episodes.append(row)
                    for v in acc.values():
                        v[ended] = 0.0
                    ep_steps[ended] = 0
                    episode_ids[ended] = th.arange(next_episode_id, next_episode_id+len(ended_ids), device=env._th_device)
                    next_episode_id += len(ended_ids)
                if th.any(reinit_done):
                    new_params = _episode_params(env)
                    for k in params:
                        params[k] = th.where(reinit_done.view(n), new_params[k], params[k])
                if (t+1) % 100 == 0:
                    ggLog.info(f"Step {t+1}/{args['steps']}: {len(episodes)} episodes completed")
    finally:
        vec_env.close()

    pd.DataFrame(episodes).to_csv(os.path.join(log_folder, "episodes.csv"), index=False)
    np.savez_compressed(os.path.join(log_folder, "steps.npz"),
                        step_length_sec=step_length_sec,
                        **{k : th.stack(v).cpu().numpy().reshape(-1) for k, v in steps_cols.items()})
    ggLog.info(f"Saved {len(episodes)} completed episodes and {args['steps']*n} steps to {log_folder}")


# ------------------------------------------------------------------ analysis

OUTCOMES = ["vel_err", "yaw_vel_err", "fell"]
NOT_PARAMS = {"episode", "env", "steps", *OUTCOMES}


def analyze(data_folder : str, out_folder : str, settle_sec : float):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from scipy import stats

    eps = pd.read_csv(os.path.join(data_folder, "episodes.csv"))
    steps = dict(np.load(os.path.join(data_folder, "steps.npz")))
    step_length_sec = float(steps.pop("step_length_sec"))
    steps = pd.DataFrame(steps)
    settled = steps[steps["since_goal_change"] >= int(round(settle_sec/step_length_sec))]
    eps = eps[eps["vel_err"].notna()]
    params = [c for c in eps.columns if c not in NOT_PARAMS and eps[c].nunique() > 1]
    lines : list[str] = []
    def out(s : str = ""):
        lines.append(s)

    out(f"{len(eps)} completed episodes, {eps['fell'].mean()*100:.1f}% fell, "
        f"{len(settled)} settled steps (>= {settle_sec}s after a goal change)")
    out(f"episode vel_err: mean {eps['vel_err'].mean():.3f} m/s, median {eps['vel_err'].median():.3f}, "
        f"p90 {eps['vel_err'].quantile(0.9):.3f}")
    out(f"episode yaw_vel_err: mean {eps['yaw_vel_err'].mean():.3f} rad/s, median {eps['yaw_vel_err'].median():.3f}, "
        f"p90 {eps['yaw_vel_err'].quantile(0.9):.3f}")
    out(f"settled steps: mean goal speed {settled['goal_speed'].mean():.3f} m/s, mean body speed {settled['body_speed'].mean():.3f} m/s, "
        f"mean vel_err {settled['vel_err'].mean():.3f} m/s (the env's smoothed one: {settled['env_smoothed_vel_err'].mean():.3f})")
    out()

    # ---- marginal correlations
    out("Spearman correlation of each episode parameter with the outcomes, by |rho| with vel_err")
    out("(* p < 0.01; the goal parameters are per episode averages, see also the per-step tables below)")
    rows = []
    for p in params:
        r = {"param" : p}
        for o in OUTCOMES:
            rho, pval = stats.spearmanr(eps[p], eps[o].astype(float))
            r[o], r[o+"_p"] = rho, pval
        rows.append(r)
    corr = pd.DataFrame(rows).sort_values("vel_err", key=lambda s: -s.abs())
    out(f"{'param':<40}" + "".join(f"{o:>16}" for o in OUTCOMES))
    for _, r in corr.iterrows():
        out(f"{r['param']:<40}" + "".join(f"{r[o]:>15.3f}{'*' if r[o+'_p'] < 0.01 else ' '}" for o in OUTCOMES))
    out()

    # ---- joint linear model on the ranks
    out("Linear model of episode vel_err on the ranks of all the parameters together (standardized coefficients:")
    out("the change in vel_err, in standard deviations, for one standard deviation of the parameter's rank)")
    X = np.stack([stats.rankdata(eps[p]) for p in params], axis=1)
    X = (X - X.mean(axis=0))/X.std(axis=0)
    y = eps["vel_err"].to_numpy()
    y = (y - y.mean())/y.std()
    X1 = np.concatenate([X, np.ones((len(X),1))], axis=1)
    coefs, *_ = np.linalg.lstsq(X1, y, rcond=None)
    r2 = 1 - np.sum((X1 @ coefs - y)**2)/np.sum(y**2)
    out(f"R^2 = {r2:.3f}: the share of the episode-to-episode variation that the parameters explain linearly")
    for p, c in sorted(zip(params, coefs[:-1]), key=lambda pc: -abs(pc[1])):
        out(f"  {p:<40}{c:>8.3f}")
    out()

    # ---- boosted trees
    boosted_dependence = None
    try:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.inspection import permutation_importance
        from sklearn.linear_model import LinearRegression
        from sklearn.model_selection import train_test_split
    except ImportError:
        out("scikit-learn is not installed: no boosted-tree analysis")
        out()
    else:
        Xp = eps[params].to_numpy()
        yv = eps["vel_err"].to_numpy()
        X_tr, X_te, y_tr, y_te = train_test_split(Xp, yv, test_size=0.3, random_state=0)
        def boosted(**kwargs):
            return HistGradientBoostingRegressor(max_iter=500, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                                 l2_regularization=1.0, early_stopping=True, random_state=0, **kwargs)
        gbm = boosted().fit(X_tr, y_tr)
        additive = boosted(interaction_cst="no_interactions").fit(X_tr, y_tr)
        linear = LinearRegression().fit(X_tr, y_tr)
        out("Boosted trees predicting episode vel_err from all the parameters, scored on held-out episodes (R^2):")
        out(f"  boosted trees {gbm.score(X_te, y_te):.3f}, boosted trees without interactions {additive.score(X_te, y_te):.3f}, "
            f"linear {linear.score(X_te, y_te):.3f}")
        out("  (boosted above linear: nonlinear effects, as thresholds; boosted above the one without interactions:")
        out("   parameters whose effect depends on others)")
        imp = permutation_importance(gbm, X_te, y_te, n_repeats=20, random_state=0)
        order = np.argsort(-imp.importances_mean)
        out("Permutation importance: the held-out R^2 lost when the parameter is shuffled, mean +- std over 20 shuffles")
        for i in order:
            out(f"  {params[i]:<40}{imp.importances_mean[i]:>8.3f} +- {imp.importances_std[i]:.3f}")
        out()
        boosted_dependence = (boosted().fit(Xp, yv), Xp, [params[i] for i in order[:6]])

    # ---- per-step goal tables
    speed_bins = np.unique(np.quantile(settled["goal_speed"], np.linspace(0, 1, 7)))
    yaw_edges = np.quantile(settled["goal_yaw_vel"].abs(), np.linspace(0, 1, 5))
    yaw_bins = np.unique(yaw_edges)
    settled = settled.assign(speed_bin=pd.cut(settled["goal_speed"], speed_bins, include_lowest=True),
                             yaw_bin=pd.cut(settled["goal_yaw_vel"].abs(), yaw_bins, include_lowest=True))
    for err, unit in [("vel_err", "m/s"), ("yaw_vel_err", "rad/s")]:
        table = settled.pivot_table(index="speed_bin", columns="yaw_bin", values=err, aggfunc="mean", observed=False)
        out(f"Per-step mean {err} ({unit}) by goal speed (rows, m/s) and |goal yaw rate| (columns, rad/s)")
        out(table.to_string(float_format=lambda v: f"{v:.3f}"))
        out()

    # ---- terrain
    x_bins = np.linspace(settled["x"].min(), settled["x"].max(), 11)
    by_x = settled.groupby(pd.cut(settled["x"], x_bins, include_lowest=True), observed=False)["vel_err"].agg(["mean","count"])
    falls = steps[steps["terminated"] > 0]
    out("Per-step mean vel_err (m/s) and number of falls by body x position (m)")
    fall_counts = pd.cut(falls["x"], x_bins, include_lowest=True).value_counts().reindex(by_x.index, fill_value=0)
    out(by_x.assign(falls=fall_counts).to_string(float_format=lambda v: f"{v:.3f}"))

    report = "\n".join(lines)
    with open(os.path.join(out_folder, "report.txt"), "w") as f:
        f.write(report+"\n")
    ggLog.info("Loco evaluation report:\n"+report)
    figures = []

    # ---- plots: outcomes in quantile bins of each parameter
    ncols = 4
    nrows = int(np.ceil(len(params)/ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 3*nrows), squeeze=False)
    for ax, p in zip(axes.flat, params):
        edges = np.unique(np.quantile(eps[p], np.linspace(0, 1, 9)))
        groups = eps.groupby(pd.cut(eps[p], edges, include_lowest=True), observed=True)
        centers = groups[p].mean()
        means = groups["vel_err"].mean()
        sems = groups["vel_err"].sem()
        ax.errorbar(centers, means, yerr=sems, marker="o", color="tab:blue")
        ax.set_xlabel(p, fontsize=8)
        ax.set_ylabel("vel_err (m/s)", color="tab:blue", fontsize=8)
        ax2 = ax.twinx()
        ax2.plot(centers, groups["fell"].mean()*100, marker="x", linestyle="--", color="tab:red")
        ax2.set_ylabel("fell %", color="tab:red", fontsize=8)
    for ax in list(axes.flat)[len(params):]:
        ax.axis("off")
    fig.suptitle("Episode vel_err (blue, mean +- sem) and fall rate (red) in quantile bins of each episode parameter")
    fig.tight_layout()
    figures.append(fig)

    def binned_mean_map(ax, x, y, c, bins : int, min_count : int):
        """Mean of c in a grid of bins over x and y, leaving out the bins with fewer than min_count samples
        (binned here rather than with hexbin, which drew only part of the data with matplotlib 3.11)."""
        x, y, c = np.asarray(x), np.asarray(y), np.asarray(c)
        counts, xedges, yedges = np.histogram2d(x, y, bins=bins)
        sums, _, _ = np.histogram2d(x, y, bins=[xedges, yedges], weights=c)
        means = np.where(counts >= min_count, sums/np.maximum(counts, 1), np.nan)
        return ax.pcolormesh(xedges, yedges, means.T, cmap="viridis")

    # ---- plots: per-step error over the goals
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, err in zip(axes, ["vel_err", "yaw_vel_err"]):
        h = binned_mean_map(ax, settled["goal_speed"], settled["goal_yaw_vel"], settled[err], bins=20, min_count=20)
        fig.colorbar(h, ax=ax, label=f"mean {err}")
        ax.set_xlabel("goal speed (m/s)")
        ax.set_ylabel("goal yaw rate (rad/s)")
    fig.suptitle(f"Per-step tracking errors over the goals (steps >= {settle_sec}s after a goal change)")
    fig.tight_layout()
    figures.append(fig)

    # ---- plots: terrain
    fig, ax = plt.subplots(figsize=(12, 5))
    h = binned_mean_map(ax, settled["x"], settled["y"], settled["vel_err"], bins=60, min_count=10)
    fig.colorbar(h, ax=ax, label="mean vel_err (m/s)")
    ax.scatter(falls["x"], falls["y"], s=6, c="red", marker="x", label="falls")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.legend()
    ax.set_title("Per-step vel_err and falls over the body position")
    fig.tight_layout()
    figures.append(fig)

    # ---- plots: boosted trees partial dependence of the most important parameters, and of the top two together
    if boosted_dependence is not None:
        from sklearn.inspection import PartialDependenceDisplay
        model, Xp, top = boosted_dependence
        features = [params.index(p) for p in top] + [(params.index(top[0]), params.index(top[1]))]
        fig, ax = plt.subplots(figsize=(16, 8))
        PartialDependenceDisplay.from_estimator(model, Xp, features, feature_names=params, n_cols=4, ax=ax)
        fig.suptitle("Boosted trees: predicted episode vel_err (m/s) as each parameter varies, the others averaged out")
        fig.tight_layout()
        figures.append(fig)

    # ---- the pdf: the text report on A4 pages, then the plots
    from matplotlib.backends.backend_pdf import PdfPages
    lines_per_page = 80
    pdf_path = os.path.join(out_folder, "report.pdf")
    with PdfPages(pdf_path) as pdf:
        header = [f"Loco evaluation of {data_folder}", ""]
        for start in range(0, len(lines), lines_per_page):
            fig = plt.figure(figsize=(8.27, 11.69))
            page = (header if start == 0 else []) + lines[start:start+lines_per_page]
            fig.text(0.04, 0.97, "\n".join(page), family="monospace", fontsize=6.5, va="top", ha="left")
            pdf.savefig(fig)
            plt.close(fig)
        for fig in figures:
            pdf.savefig(fig)
            plt.close(fig)
    ggLog.info(f"Analysis written to {out_folder}, all in {pdf_path}")


if __name__ == "__main__":
    import argparse
    from adarl.utils.session import launchRun

    ap = argparse.ArgumentParser()
    ap.add_argument("--seedsOffset", default=0, type=int, help="Offset the used seeds by this amount")
    ap.add_argument("--comment", required=True, type=str, help="Comment explaining what this run is about")
    ap.add_argument("--model", default=None, type=str, help="Model to evaluate (needed unless --analyze is given)")
    ap.add_argument("--analyze", default=None, type=str, help="Only analyze the data saved in this evaluation run folder")
    ap.add_argument("--num-envs", default=256, type=int, help="Number of parallel envs")
    ap.add_argument("--steps", default=2000, type=int, help="Number of vec steps to run")
    ap.add_argument("--settle-sec", default=1.0, type=float, help="Steps closer than this to a goal change are left out of the errors")
    ap.add_argument("--stochastic", default=False, action='store_true', help="Use the stochastic policy")
    ap.add_argument("--agent-device", default="cuda", type=str, help="Device to load the model on (cpu or cuda)")
    args = vars(ap.parse_args())
    if args["model"] is None and args["analyze"] is None:
        ap.error("one of --model or --analyze is needed")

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
