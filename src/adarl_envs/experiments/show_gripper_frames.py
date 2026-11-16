#!/usr/bin/env python3
"""Show a grasping robot's model with the frames the grasp env uses for its gripper.

The robot is the one the grasp env builds (same xacro arguments, same homing pose), drawn in a
meshcat browser tab. For each of its gripper_links it shows the link's own frame as a large triad,
and each of the link's gripper_link_transforms as a small triad with a red sphere. The green spheres
are the gripper's points, each the average over the links of their k-th transform, and the green
line through them is what the env measures the object's distance from.

Usage:
    python3 show_gripper_frames.py                           # kyon, revolute gripper
    python3 show_gripper_frames.py --gripper-type parallel
    python3 show_gripper_frames.py --collision               # the collision geometry instead of the visual one
Then type a gripper joint position in the terminal to move the gripper, or an empty line to quit.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pinocchio as pin
import meshcat.geometry as mg
from pinocchio.visualize import MeshcatVisualizer
from adarl_envs.experiments.grasp_builder import robot_args_registry
from adarl_envs.experiments.loco_builder import get_robot_string_and_format

LINK_TRIAD_SIZE = 0.06
POINT_TRIAD_SIZE = 0.025
POINT_SPHERE_RADIUS = 0.003
GRIPPER_POINT_SPHERE_RADIUS = 0.005


def transform_to_se3(xyz_xyzw) -> pin.SE3:
    x, y, z, qx, qy, qz, qw = (float(v) for v in xyz_xyzw)
    return pin.SE3(pin.Quaternion(qw, qx, qy, qz).normalized().matrix(), np.array([x, y, z]))

def show_gripper_frames(robot : str, robot_options : dict, show_collision : bool, open_browser : bool):
    robot_args = robot_args_registry[robot](robot_options=robot_options)
    urdf, description_format = get_robot_string_and_format(model_file_path=robot_args.get("model_file"),
                                                           robot_description_format=robot_args["robot_description_format"],
                                                           robot_description_string=robot_args.get("robot_description_string"),
                                                           model_kwargs=robot_args.get("model_kwargs", {}),
                                                           xacro_extra_pkg_paths=robot_args.get("xacro_extra_pkg_paths", {}))
    if description_format != "urdf":
        raise RuntimeError(f"Robot '{robot}' is described as {description_format}, only urdf/xacro robots can be shown")
    # package://<name>/... is looked up as <package dir>/<name>/...
    package_dirs = sorted({str(Path(p).parent) for p in robot_args.get("xacro_extra_pkg_paths", {}).values()})
    model = pin.buildModelFromXML(urdf)
    visual_model = pin.buildGeomFromUrdfString(model, urdf, pin.GeometryType.VISUAL, package_dirs=package_dirs)
    collision_model = pin.buildGeomFromUrdfString(model, urdf, pin.GeometryType.COLLISION, package_dirs=package_dirs)
    data = model.createData()

    gripper_links = [link for _, link in robot_args["gripper_links"]]
    transforms = np.array(robot_args.get("gripper_link_transforms") or [(0, 0, 0, 0, 0, 0, 1)]*len(gripper_links), dtype=float)
    if transforms.ndim == 2:
        transforms = transforms[:, None] # one point per link
    if transforms.ndim != 3 or transforms.shape[0] != len(gripper_links) or transforms.shape[2] != 7:
        raise RuntimeError(f"gripper_link_transforms has shape {transforms.shape}, expected ({len(gripper_links)}, 7) "
                           f"or ({len(gripper_links)}, K, 7)")
    num_points = transforms.shape[1]
    point_transforms = [[transform_to_se3(t) for t in link_transforms] for link_transforms in transforms]
    for link in gripper_links:
        if not model.existFrame(link):
            raise RuntimeError(f"The model has no link '{link}'")
    link_frame_ids = [model.getFrameId(link) for link in gripper_links]
    gripper_joints = [joint for _, joint in robot_args.get("gripper_joints", [])]

    q = pin.neutral(model)
    for (_, joint), position in robot_args["homing_joint_position"].items():
        if model.existJointName(joint):
            q[model.joints[model.getJointId(joint)].idx_q] = position

    viz = MeshcatVisualizer(model, collision_model, visual_model)
    viz.initViewer(open=open_browser)
    viz.loadViewerModel()
    viz.displayCollisions(show_collision)
    viz.displayVisuals(not show_collision)
    for link in gripper_links:
        viz.viewer[f"gripper_frames/{link}/link"].set_object(mg.triad(LINK_TRIAD_SIZE))
        for k in range(num_points):
            viz.viewer[f"gripper_frames/{link}/point_{k}"].set_object(mg.triad(POINT_TRIAD_SIZE))
            viz.viewer[f"gripper_frames/{link}/point_{k}/sphere"].set_object(mg.Sphere(POINT_SPHERE_RADIUS),
                                                                            mg.MeshLambertMaterial(color=0xff0000))
    for k in range(num_points):
        viz.viewer[f"gripper_frames/gripper_point_{k}"].set_object(mg.Sphere(GRIPPER_POINT_SPHERE_RADIUS),
                                                                   mg.MeshLambertMaterial(color=0x00cc00))

    def redraw():
        viz.display(q)
        pin.framesForwardKinematics(model, data, q)
        link_points = np.zeros((len(gripper_links), num_points, 3))
        for i, (link, frame_id) in enumerate(zip(gripper_links, link_frame_ids)):
            link_pose = data.oMf[frame_id]
            viz.viewer[f"gripper_frames/{link}/link"].set_transform(link_pose.homogeneous)
            print(f"  {link}: link at {np.round(link_pose.translation, 4)}")
            for k in range(num_points):
                point_pose = link_pose*point_transforms[i][k]
                viz.viewer[f"gripper_frames/{link}/point_{k}"].set_transform(point_pose.homogeneous)
                link_points[i, k] = point_pose.translation
                print(f"    point {k} at {np.round(point_pose.translation, 4)}")
        gripper_points = link_points.mean(axis=0)
        for k in range(num_points):
            viz.viewer[f"gripper_frames/gripper_point_{k}"].set_transform(pin.SE3(np.eye(3), gripper_points[k]).homogeneous)
            print(f"  gripper point {k} at {np.round(gripper_points[k], 4)}")
        if num_points > 1:
            viz.viewer["gripper_frames/gripper_line"].set_object(mg.Line(mg.PointsGeometry(gripper_points.T.astype(np.float32)),
                                                                         mg.LineBasicMaterial(color=0x00cc00)))
            print(f"  length of the line through the gripper points: "
                  f"{np.linalg.norm(np.diff(gripper_points, axis=0), axis=1).sum()*1000:.1f} mm")
        if len(gripper_links) == 2:
            print(f"  distance between the two links' points: "
                  + ", ".join(f"{d*1000:.1f} mm" for d in np.linalg.norm(link_points[0] - link_points[1], axis=1)))

    print(f"Showing '{robot}' at {viz.viewer.url()}")
    print(f"Large triads: the frames of {gripper_links}. Small triads with a red sphere: their gripper_link_transforms. "
          "Green spheres and line: the gripper's points. Axes are x red, y green, z blue.")
    redraw()
    while len(gripper_joints) > 0:
        try:
            text = input(f"Position of {gripper_joints} (empty to quit)> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "":
            break
        try:
            position = float(text)
        except ValueError:
            print(f"'{text}' is not a number")
            continue
        for joint in gripper_joints:
            q[model.joints[model.getJointId(joint)].idx_q] = position
        redraw()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="kyon", type=str, choices=sorted(robot_args_registry.keys()), help="Robot to show")
    ap.add_argument("--gripper-type", default="revolute", type=str, help="gripper_type robot option ('revolute'/'parallel')")
    ap.add_argument("--collision", default=False, action="store_true", help="Show the collision geometry instead of the visual one")
    ap.add_argument("--no-browser", default=False, action="store_true", help="Do not open the browser tab, only print its address")
    args = vars(ap.parse_args())
    show_gripper_frames(robot=args["robot"], robot_options={"gripper_type" : args["gripper_type"]},
                        show_collision=args["collision"], open_browser=not args["no_browser"])
