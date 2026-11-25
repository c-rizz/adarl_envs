"""Locate a red cube in an RGB-D frame, assuming it is the reddest object in view.

A simple fallback for when the object pose is not otherwise available: it finds the largest connected
region of strongly red pixels, back-projects it with the depth, and gives the cube's centre. Only the
position is estimated, not the orientation.

Images are single frames as numpy arrays: rgb (H, W, 3 or 4) uint8 in [0,255] or float in [0,1], depth (H, W)
in meters, with 0, NaN and +-inf as invalid. Intrinsics are pinhole, in pixels, in the OpenCV convention
(pixel centers at integer coordinates), as camzmq's Intrinsics.
"""
from __future__ import annotations

import math

import numpy as np
import scipy.ndimage
from scipy.spatial.transform import Rotation

# The optical frame's axes (x right, y down, z forward) expressed in a camera frame in the ROS body convention
# (x forward, y left, z up), as zed_front_down_left_camera_frame is: one column per optical axis.
_BODY_FROM_OPTICAL = np.array([[ 0.0,  0.0, 1.0],
                               [-1.0,  0.0, 0.0],
                               [ 0.0, -1.0, 0.0]])


def pinhole_intrinsics_from_hfov(hfov_deg : float, height : int, width : int) -> tuple[float, float, float, float]:
    """(fx, fy, cx, cy) of an ideal camera with square pixels and the given horizontal field of view, as the
    simulated cameras are."""
    fx = (width/2)/math.tan(math.radians(hfov_deg)/2)
    return fx, fx, (width-1)/2, (height-1)/2


def locate_red_cube(rgb : np.ndarray,
                    depth_m : np.ndarray,
                    fx : float, fy : float, cx : float, cy : float,
                    cam_pose_xyzxyzw : np.ndarray | None = None,
                    cube_size : float = 0.04,
                    rel_threshold : float = 0.5,
                    min_chroma : float = 0.5,
                    min_value : float = 0.1,
                    min_pixels : int = 20) -> tuple[np.ndarray, int] | None:
    """Position of the centre of the reddest object in view, taken to be a cube of side cube_size.

    Parameters
    ----------
    rgb : np.ndarray
        (H, W, 3) or (H, W, 4) image, uint8 in [0,255] or float in [0,1]. A fourth channel is ignored.
    depth_m : np.ndarray
        (H, W) depth along the optical axis, in meters, aligned with rgb. 0, NaN and +-inf are invalid.
    fx, fy, cx, cy : float
        Pinhole intrinsics of the images, in pixels.
    cam_pose_xyzxyzw : np.ndarray | None
        Pose of the camera frame, in the ROS body convention (x forward, y left, z up), as position and
        xyzw quaternion in some reference frame. The result is then in that frame; None gives it in the
        optical frame (x right, y down, z forward).
    cube_size : float
        Side of the cube, in meters: the centre lies half of it behind the visible faces.
    rel_threshold : float
        Red pixels belong to the object when their redness (r - max(g,b)) is at least this fraction of the
        highest redness among the red pixels.
    min_chroma : float
        A pixel is red when its redness is at least this fraction of its red channel: 0.5 means r >= 2*max(g,b),
        which excludes orange and pink at any brightness.
    min_value : float
        A pixel is red only if its red channel is at least this, in [0,1], so dark noise does not count.
    min_pixels : int
        Minimum number of object pixels with a valid depth.

    Returns
    -------
    tuple[np.ndarray, int] | None
        The (3,) position and the number of pixels it was estimated from, or None if no red object is found.
    """
    if rgb.ndim != 3 or rgb.shape[2] not in (3, 4):
        raise ValueError(f"rgb must be (H, W, 3) or (H, W, 4), got shape {rgb.shape}")
    if depth_m.shape != rgb.shape[:2]:
        raise ValueError(f"depth_m must be (H, W) as rgb, got {depth_m.shape} and {rgb.shape}")
    rgbf = rgb[..., :3].astype(np.float32)
    if np.issubdtype(rgb.dtype, np.integer):
        rgbf /= 255.0
    red = rgbf[..., 0]
    redness = red - np.maximum(rgbf[..., 1], rgbf[..., 2])
    candidate = (redness >= min_chroma*red) & (red >= min_value)
    if not candidate.any():
        return None
    peak = float(redness[candidate].max())

    # The blob is taken on the colour alone, so that holes in the depth do not split it
    labels, num_labels = scipy.ndimage.label(candidate & (redness >= rel_threshold*peak))
    if num_labels == 0:
        return None
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0 # background
    blob = labels == int(np.argmax(sizes))

    depth = depth_m.astype(np.float64)
    v, u = np.nonzero(blob & np.isfinite(depth) & (depth > 0))
    z = depth[v, u]
    # Pixels on the blob's border can carry the depth of what is behind the cube
    keep = np.abs(z - np.median(z)) <= cube_size if len(z) > 0 else np.zeros(0, dtype=bool)
    if int(keep.sum()) < min_pixels:
        return None
    u, v, z = u[keep], v[keep], z[keep]
    points = np.stack([(u - cx)*z/fx, (v - cy)*z/fy, z], axis=1)

    # The centre is half a side behind the visible faces. The direction is the visible points' axis of least
    # spread, pointing away from the camera: the normal of the face when one face dominates the view, between
    # the faces' normals when more show. The viewing ray would be off by the angle the faces are seen at.
    surface = np.median(points, axis=0)
    _, _, vt = np.linalg.svd(points - points.mean(axis=0), full_matrices=False)
    inward = vt[2] if np.dot(vt[2], surface) > 0 else -vt[2]
    centre = surface + inward*cube_size/2

    if cam_pose_xyzxyzw is not None:
        cam_pose_xyzxyzw = np.asarray(cam_pose_xyzxyzw, dtype=np.float64)
        rot = Rotation.from_quat(cam_pose_xyzxyzw[3:7]).as_matrix() @ _BODY_FROM_OPTICAL
        centre = rot @ centre + cam_pose_xyzxyzw[:3]
    return centre, len(z)


if __name__ == "__main__":
    import argparse
    from PIL import Image

    ap = argparse.ArgumentParser(description="Locate the red cube in a saved RGB-D frame, e.g. one from ros/record_zed_depth.py")
    ap.add_argument("rgb", type=str, help="Color image (png, jpg...)")
    ap.add_argument("depth", type=str, help="Depth in meters as a (H, W) .npy, aligned with the color image")
    intr = ap.add_mutually_exclusive_group(required=True)
    intr.add_argument("--intrinsics", type=float, nargs=4, metavar=("FX", "FY", "CX", "CY"), help="Pinhole intrinsics in pixels")
    intr.add_argument("--hfov", type=float, help="Horizontal field of view in degrees, for an ideal camera")
    ap.add_argument("--cube-size", type=float, default=0.04, help="Side of the cube in meters")
    ap.add_argument("--cam-pose", type=float, nargs=7, default=None, metavar=("X", "Y", "Z", "QX", "QY", "QZ", "QW"),
                    help="Pose of the camera frame (ROS body convention) to express the result in its reference frame")
    args = ap.parse_args()

    rgb_img = np.asarray(Image.open(args.rgb))
    if rgb_img.ndim == 2:
        raise SystemExit(f"{args.rgb} is a grayscale image, a color one is needed")
    depth_img = np.load(args.depth)
    if args.intrinsics is not None:
        intrinsics = tuple(args.intrinsics)
    else:
        intrinsics = pinhole_intrinsics_from_hfov(args.hfov, depth_img.shape[0], depth_img.shape[1])
    found = locate_red_cube(rgb_img, depth_img, *intrinsics, cam_pose_xyzxyzw=args.cam_pose, cube_size=args.cube_size)
    if found is None:
        print("no red object found")
    else:
        position, num_pixels = found
        print(f"cube centre {np.array2string(position, precision=4)} m, from {num_pixels} pixels")
