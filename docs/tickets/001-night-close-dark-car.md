# YOLOv8n partly misses a close car in a night scene

## Title

YOLOv8n produces a very poor box for a close car in scene-1100

## Severity (S1-S4)

S3 — investigate. The object is close and the class-labeled IoU is poor, but the CAM_FRONT in-frame ratio is only 0.009322, so this may be a projection/framing artifact rather than a valid detector failure.

## Scene and timestamp

Scene `scene-1100`, timestamp `2018-11-21 19:38:26+0800` (`1542800989912460`).

## Sensor

`CAM_FRONT`.

## Expected

YOLOv8n should produce a tight 2D car box that overlaps the nuScenes ground-truth box at IoU >= 0.5.

## Actual

The best same-class YOLO car prediction overlaps the ground-truth box at only IoU `0.063`, so it is counted as a miss at the 0.5 threshold.

## Evidence (image + IoU + confidence)

[Evidence image](001-night-close-dark-car.jpg) — ground truth is red and YOLO predictions are green. Best car prediction: IoU `0.063014`, confidence `0.265424`.

## Conditions (night/rain/distance/visibility)

Night, dry, distance `3.728 m`, nuScenes visibility `v80-100`; the projected box has `in_frame_ratio=0.009322`.

## Suspected root cause

The all-camera nuScenes visibility label says the object is fully visible somewhere in the sensor suite, but almost none of its projected CAM_FRONT box lies inside this image. The very low in-frame ratio strongly suggests a camera-framing or projection mismatch, so the current evidence should not be treated as a confirmed close-range safety miss.

## Suggested next step

Inspect the source frame and camera calibration, then keep the new `in_frame_ratio >= 0.7` filter for safety-failure triage. If the box is genuinely visible in CAM_FRONT after that check, rerun the detector with a closer crop and compare against a larger model before escalating severity.

