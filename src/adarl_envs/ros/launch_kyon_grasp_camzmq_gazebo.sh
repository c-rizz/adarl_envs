#!/bin/bash
# The simulated ZED at its rendered resolution, 16:10 like the real one: a policy that observes the camera downscales
# it to its own render resolution, which has the same aspect ratio.
camzmq-ros2 --name zed --port 5700 --size 384x240  --info-topic /zed_front_down/camera_info --rgb-topic /zed_front_down/image --depth-topic /zed_front_down/depth_image --use-sim-time
