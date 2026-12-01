#!/bin/bash
# The simulated ZED at its rendered resolution, 16:10 like the real one: the red cube locator
# (grasp_play.py --object-position-from-red-cube) needs the detail, and a policy that observes the camera
# downscales it to its own render resolution, which has the same aspect ratio.
exec camzmq-ros2 --name zed --port 5700 --size 384x240  --info-topic /zed_front_down/color/camera_info --rgb-topic /zed_front_down/color/image_raw --depth-topic /zed_front_down/depth/image_raw --use-sim-time
