#!/bin/bash
# The simulated ZED, rendered at 384x240 (16:10 like the real one).
# TEMPORARY: published at the policy's render resolution, 102x64, instead of the full 384x240. A policy that
# observes the camera takes it as it is; the red cube locator (grasp_play.py --object-position-from-red-cube)
# gets far fewer pixels on the cube at this size. Restore --size 384x240 for the locator.
exec camzmq-ros2 --name zed --port 5700 --size 102x64  --info-topic /zed_front_down/color/camera_info --rgb-topic /zed_front_down/color/image_raw --depth-topic /zed_front_down/depth/image_raw --use-sim-time
