#!/usr/bin/env python3
"""Show a grasping robot's model with the frames the grasp env uses for its gripper.

The robot is the one the grasp env builds (same xacro arguments, same homing pose), drawn with viser
in a browser tab. For each of its gripper_links it shows the link's own frame as a large triad, and
each of the link's gripper_link_transforms as a small triad with a red sphere. The green spheres are
the gripper's points, each the average over the links of their k-th transform, and the green line
through them is what the env measures the object's distance from. The yellow sphere is the camera's
orbit centre, and its position is shown in the side panel.

The side panel has a slider for every joint (the gripper's first), checkboxes to show the visual
and the collision geometry, and the positions of the gripper's frames and points.

Usage:
    python3 show_gripper_frames.py                           # kyon, revolute gripper
    python3 show_gripper_frames.py --gripper-type parallel
    python3 show_gripper_frames.py --dagana-model boxy_slim  # kyon's gripper geometry ('default'/'boxy'/'boxy_slim')
    python3 show_gripper_frames.py --collision               # start showing the collision geometry instead of the visual one
    python3 show_gripper_frames.py --highres-meshes          # kyon's full resolution meshes instead of the low resolution ones
    python3 show_gripper_frames.py --simplified-collision    # kyon's simplified collision meshes
Ctrl-C quits.
"""
from __future__ import annotations
import argparse
import threading
import time
import webbrowser
from pathlib import Path
import numpy as np
import pinocchio as pin
import coal
import trimesh
import viser
from adarl_envs.experiments.grasp_builder import robot_args_registry
from adarl_envs.experiments.loco_builder import get_robot_string_and_format

LINK_TRIAD_SIZE = 0.06
POINT_TRIAD_SIZE = 0.025
POINT_SPHERE_RADIUS = 0.003
GRIPPER_POINT_SPHERE_RADIUS = 0.005
ORBIT_CENTRE_RADIUS = 0.004
COLLISION_COLOR = (255, 140, 0)
COLLISION_OPACITY = 0.7


def transform_to_se3(xyz_xyzw) -> pin.SE3:
    x, y, z, qx, qy, qz, qw = (float(v) for v in xyz_xyzw)
    return pin.SE3(pin.Quaternion(qw, qx, qy, qz).normalized().matrix(), np.array([x, y, z]))

def se3_to_wxyz_position(pose : pin.SE3) -> tuple[np.ndarray, np.ndarray]:
    quat = pin.Quaternion(pose.rotation)
    return np.array([quat.w, quat.x, quat.y, quat.z]), pose.translation.copy()

def geometry_mesh(geometry_object : pin.GeometryObject, mesh_cache : dict) -> trimesh.Trimesh | None:
    """The geometry object's shape as a mesh in its own frame, None if the shape is not supported."""
    geometry = geometry_object.geometry
    if isinstance(geometry, coal.Box):
        return trimesh.creation.box(extents=2*np.asarray(geometry.halfSide))
    if isinstance(geometry, coal.Cylinder):
        return trimesh.creation.cylinder(radius=geometry.radius, height=2*geometry.halfLength)
    if isinstance(geometry, coal.Sphere):
        return trimesh.creation.icosphere(subdivisions=3, radius=geometry.radius)
    if isinstance(geometry, coal.Capsule):
        return trimesh.creation.capsule(height=2*geometry.halfLength, radius=geometry.radius)
    if geometry_object.meshPath != "" and Path(geometry_object.meshPath).is_file():
        if geometry_object.meshPath not in mesh_cache:
            mesh_cache[geometry_object.meshPath] = trimesh.load(geometry_object.meshPath, force="mesh")
        mesh = mesh_cache[geometry_object.meshPath].copy()
        mesh.vertices = mesh.vertices*np.asarray(geometry_object.meshScale)
        return mesh
    return None

def add_geometry(server : viser.ViserServer, geometry_model : pin.GeometryModel, root : str,
                 color : tuple[int, int, int] | None, opacity : float | None, visible : bool) -> list:
    """Adds every object of the geometry model under root, the returned handles are in the model's order (None
    for the objects that could not be drawn)."""
    handles = []
    mesh_cache = {}
    for i, geometry_object in enumerate(geometry_model.geometryObjects):
        mesh = geometry_mesh(geometry_object, mesh_cache)
        if mesh is None:
            print(f"Cannot draw '{geometry_object.name}' ({type(geometry_object.geometry).__name__}), skipping it")
            handles.append(None)
            continue
        object_color = color if color is not None else tuple(int(c*255) for c in np.asarray(geometry_object.meshColor)[:3])
        handles.append(server.scene.add_mesh_simple(f"{root}/{i}_{geometry_object.name}",
                                                    vertices=np.asarray(mesh.vertices, dtype=np.float32),
                                                    faces=np.asarray(mesh.faces, dtype=np.uint32),
                                                    color=object_color, opacity=opacity, visible=visible))
    return handles

def joint_controls(model : pin.Model) -> list[tuple[str, int, str, float, float]]:
    """(name, idx_q, kind, lower, upper) for each joint that can be set by a single slider: 'scalar' joints
    (revolute, prismatic) use one q entry, 'circle' joints (continuous) use cos and sin of the angle."""
    controls = []
    for joint_id in range(1, model.njoints):
        joint = model.joints[joint_id]
        name = model.names[joint_id]
        if joint.nq == 1:
            lower, upper = float(model.lowerPositionLimit[joint.idx_q]), float(model.upperPositionLimit[joint.idx_q])
            if not (np.isfinite(lower) and np.isfinite(upper) and lower < upper):
                lower, upper = -np.pi, np.pi
            controls.append((name, joint.idx_q, "scalar", lower, upper))
        elif joint.nq == 2 and joint.nv == 1: # continuous joint, q is (cos, sin)
            controls.append((name, joint.idx_q, "circle", -np.pi, np.pi))
    return controls

def get_joint_position(q : np.ndarray, idx_q : int, kind : str) -> float:
    return float(q[idx_q]) if kind == "scalar" else float(np.arctan2(q[idx_q+1], q[idx_q]))

def set_joint_position(q : np.ndarray, idx_q : int, kind : str, position : float):
    if kind == "scalar":
        q[idx_q] = position
    else:
        q[idx_q], q[idx_q+1] = np.cos(position), np.sin(position)

def show_gripper_frames(robot : str, robot_options : dict, show_collision : bool, open_browser : bool, port : int,
                        model_kwargs_overrides : dict = {}):
    robot_args = robot_args_registry[robot](robot_options=robot_options)
    urdf, description_format = get_robot_string_and_format(model_file_path=robot_args.get("model_file"),
                                                           robot_description_format=robot_args["robot_description_format"],
                                                           robot_description_string=robot_args.get("robot_description_string"),
                                                           model_kwargs={**robot_args.get("model_kwargs", {}), **model_kwargs_overrides},
                                                           xacro_extra_pkg_paths=robot_args.get("xacro_extra_pkg_paths", {}))
    if description_format != "urdf":
        raise RuntimeError(f"Robot '{robot}' is described as {description_format}, only urdf/xacro robots can be shown")
    # package://<name>/... is looked up as <package dir>/<name>/...
    package_dirs = sorted({str(Path(p).parent) for p in robot_args.get("xacro_extra_pkg_paths", {}).values()})
    # mimic joints follow the joint they mimic, and have no position of their own (so no slider)
    model = pin.buildModelFromXML(urdf, mimic=True)
    visual_model = pin.buildGeomFromUrdfString(model, urdf, pin.GeometryType.VISUAL, package_dirs=package_dirs)
    collision_model = pin.buildGeomFromUrdfString(model, urdf, pin.GeometryType.COLLISION, package_dirs=package_dirs)
    data = model.createData()
    visual_data = pin.GeometryData(visual_model)
    collision_data = pin.GeometryData(collision_model)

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

    q_home = pin.neutral(model)
    for (_, joint), position in robot_args["homing_joint_position"].items():
        if model.existJointName(joint):
            q_home[model.joints[model.getJointId(joint)].idx_q] = position
    q = q_home.copy()
    lock = threading.Lock()

    server = viser.ViserServer(port=port, verbose=False)
    server.scene.set_up_direction("+z")
    visual_handles = add_geometry(server, visual_model, "/robot/visual", color=None, opacity=None, visible=not show_collision)
    collision_handles = add_geometry(server, collision_model, "/robot/collision", color=COLLISION_COLOR,
                                     opacity=COLLISION_OPACITY, visible=show_collision)
    link_triads = [server.scene.add_frame(f"/gripper_frames/{link}", axes_length=LINK_TRIAD_SIZE, axes_radius=LINK_TRIAD_SIZE/40)
                   for link in gripper_links]
    point_triads = [[server.scene.add_frame(f"/gripper_frames/{link}_point_{k}", axes_length=POINT_TRIAD_SIZE,
                                            axes_radius=POINT_TRIAD_SIZE/40, origin_radius=POINT_SPHERE_RADIUS,
                                            origin_color=(255, 0, 0))
                     for k in range(num_points)] for link in gripper_links]
    gripper_point_spheres = [server.scene.add_icosphere(f"/gripper_frames/gripper_point_{k}", radius=GRIPPER_POINT_SPHERE_RADIUS,
                                                        color=(0, 204, 0)) for k in range(num_points)]

    show_visual = server.gui.add_checkbox("Visual geometry", initial_value=not show_collision)
    show_collision_box = server.gui.add_checkbox("Collision geometry", initial_value=show_collision)
    show_orbit_centre = server.gui.add_checkbox("Orbit centre", initial_value=True)
    home_button = server.gui.add_button("Home")
    with server.gui.add_folder("Gripper frames"):
        readout = server.gui.add_markdown("")
    controls = joint_controls(model)
    sliders = {}
    with server.gui.add_folder("Gripper joints"):
        for name, idx_q, kind, lower, upper in controls:
            if name in gripper_joints:
                sliders[name] = server.gui.add_slider(name, min=lower, max=upper, step=(upper-lower)/1000,
                                                      initial_value=get_joint_position(q, idx_q, kind))
    with server.gui.add_folder("Other joints", expand_by_default=False):
        for name, idx_q, kind, lower, upper in controls:
            if name not in gripper_joints:
                sliders[name] = server.gui.add_slider(name, min=lower, max=upper, step=(upper-lower)/1000,
                                                      initial_value=get_joint_position(q, idx_q, kind))
    updating_sliders = False

    def redraw():
        pin.framesForwardKinematics(model, data, q)
        pin.updateGeometryPlacements(model, data, visual_model, visual_data)
        pin.updateGeometryPlacements(model, data, collision_model, collision_data)
        lines = []
        with server.atomic():
            for handles, geometry_data in ((visual_handles, visual_data), (collision_handles, collision_data)):
                for handle, pose in zip(handles, geometry_data.oMg):
                    if handle is not None:
                        handle.wxyz, handle.position = se3_to_wxyz_position(pose)
            link_points = np.zeros((len(gripper_links), num_points, 3))
            for i, (link, frame_id) in enumerate(zip(gripper_links, link_frame_ids)):
                link_pose = data.oMf[frame_id]
                link_triads[i].wxyz, link_triads[i].position = se3_to_wxyz_position(link_pose)
                lines.append(f"**{link}** at `{np.round(link_pose.translation, 4)}`")
                for k in range(num_points):
                    point_pose = link_pose*point_transforms[i][k]
                    point_triads[i][k].wxyz, point_triads[i][k].position = se3_to_wxyz_position(point_pose)
                    link_points[i, k] = point_pose.translation
                    lines.append(f"- point {k} at `{np.round(point_pose.translation, 4)}`")
            gripper_points = link_points.mean(axis=0)
            lines.append("**Gripper points**")
            for k in range(num_points):
                gripper_point_spheres[k].position = gripper_points[k]
                lines.append(f"- point {k} at `{np.round(gripper_points[k], 4)}`")
            if num_points > 1:
                segments = np.stack([gripper_points[:-1], gripper_points[1:]], axis=1)
                server.scene.add_line_segments("/gripper_frames/gripper_line", points=segments, colors=(0, 204, 0),
                                               thickness=2.0, thickness_units="screen")
                lines.append(f"Line through the gripper points: "
                             f"{np.linalg.norm(np.diff(gripper_points, axis=0), axis=1).sum()*1000:.1f} mm")
            if len(gripper_links) == 2:
                lines.append("Distance between the two links' points: "
                             + ", ".join(f"{d*1000:.1f} mm" for d in np.linalg.norm(link_points[0] - link_points[1], axis=1)))
            readout.content = "\n\n".join(lines)

    def on_slider(name, idx_q, kind):
        def callback(_):
            if updating_sliders:
                return
            with lock:
                set_joint_position(q, idx_q, kind, float(sliders[name].value))
                redraw()
        return callback
    for name, idx_q, kind, _, _ in controls:
        sliders[name].on_update(on_slider(name, idx_q, kind))

    @home_button.on_click
    def _(_):
        nonlocal updating_sliders
        with lock:
            q[:] = q_home
            updating_sliders = True
            try:
                for name, idx_q, kind, _, _ in controls:
                    sliders[name].value = get_joint_position(q, idx_q, kind)
            finally:
                updating_sliders = False
            redraw()

    @show_visual.on_update
    def _(_):
        for handle in visual_handles:
            if handle is not None:
                handle.visible = show_visual.value

    @show_collision_box.on_update
    def _(_):
        for handle in collision_handles:
            if handle is not None:
                handle.visible = show_collision_box.value

    # The orbit centre is the camera's look_at, which each browser tab reports on its own.
    orbit_markers = {}
    @server.on_client_connect
    def _(client : viser.ClientHandle):
        marker = client.scene.add_icosphere("/orbit_centre", radius=ORBIT_CENTRE_RADIUS, color=(255, 210, 0),
                                            visible=show_orbit_centre.value)
        orbit_text = client.gui.add_markdown("")
        orbit_markers[client.client_id] = marker
        @client.camera.on_update
        def _(camera : viser.CameraHandle):
            marker.position = camera.look_at
            orbit_text.content = f"**Orbit centre** at `{np.round(camera.look_at, 4)}`"
        with lock:
            target = np.mean([data.oMf[frame_id].translation for frame_id in link_frame_ids], axis=0)
        client.camera.position = target + np.array([0.4, -0.4, 0.3])
        client.camera.look_at = target

    @server.on_client_disconnect
    def _(client : viser.ClientHandle):
        orbit_markers.pop(client.client_id, None)

    @show_orbit_centre.on_update
    def _(_):
        for marker in list(orbit_markers.values()):
            marker.visible = show_orbit_centre.value

    with lock:
        redraw()
    url = f"http://localhost:{port}"
    print(f"Showing '{robot}' at {url}")
    print(f"Large triads: the frames of {gripper_links}. Small triads with a red sphere: their gripper_link_transforms. "
          "Green spheres and line: the gripper's points. Yellow sphere: the orbit centre. Axes are x red, y green, z blue.")
    if open_browser:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="kyon", type=str, choices=sorted(robot_args_registry.keys()), help="Robot to show")
    ap.add_argument("--gripper-type", default="revolute", type=str, help="gripper_type robot option ('revolute'/'parallel'/'parallelogram')")
    ap.add_argument("--dagana-model", default=None, type=str,
                    help="dagana_model robot option for kyon ('default'/'boxy'/'boxy_slim'), the env's default if not given")
    ap.add_argument("--no-teeth", default=False, action="store_true",
                    help="dagana_teeth robot option for kyon: remove the cylinders across the tips of the boxy/boxy_slim revolute jaws")
    ap.add_argument("--highres-meshes", default=False, action="store_true",
                    help="Use kyon's full resolution meshes instead of the low resolution ones (sets its visual_mesh_subfolder xacro arg to '')")
    ap.add_argument("--simplified-collision", default=False, action="store_true",
                    help="Use kyon's simplified collision meshes (sets its collision_mesh_subfolder xacro arg to 'collision_simplified')")
    ap.add_argument("--collision", default=False, action="store_true", help="Start showing the collision geometry instead of the visual one")
    ap.add_argument("--port", default=8080, type=int, help="Port of the viser server")
    ap.add_argument("--no-browser", default=False, action="store_true", help="Do not open the browser tab, only print its address")
    args = vars(ap.parse_args())
    robot_options = {"gripper_type" : args["gripper_type"]}
    if args["dagana_model"] is not None:
        robot_options["dagana_model"] = args["dagana_model"]
    if args["no_teeth"]:
        robot_options["dagana_teeth"] = False
    model_kwargs_overrides = {}
    if args["highres_meshes"]:
        model_kwargs_overrides["visual_mesh_subfolder"] = ""
    if args["simplified_collision"]:
        model_kwargs_overrides["collision_mesh_subfolder"] = "collision_simplified"
    show_gripper_frames(robot=args["robot"], robot_options=robot_options, show_collision=args["collision"],
                        open_browser=not args["no_browser"], port=args["port"],
                        model_kwargs_overrides=model_kwargs_overrides)
