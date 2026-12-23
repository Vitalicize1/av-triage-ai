# Evaluation results

```text
Overall recall: 0.326 (1328/4073)
Overall precision: 0.571 (1328/2325)

Recall by class:
  bicycle: 0.037 (3/82)
  bus: 0.233 (42/180)
  car: 0.433 (1018/2349)
  motorcycle: 0.020 (3/147)
  person: 0.189 (216/1141)
  truck: 0.264 (46/174)

Recall by distance bucket:
  0-20m: 0.509 (439/862)
  20-40m: 0.347 (533/1534)
  40m+: 0.212 (356/1677)

Recall by night/day:
  day: 0.349 (1095/3136)
  night: 0.249 (233/937)

Recall by rain/dry:
  dry: 0.339 (1236/3651)
  rain: 0.218 (92/422)

Recall by visibility:
  v0-40: 0.082 (89/1089)
  v40-60: 0.215 (100/465)
  v60-80: 0.267 (129/483)
  v80-100: 0.496 (1010/2036)

Vehicle recall (class-labeled, car/truck/bus): 0.409 (1106/2703)
Vehicle recall (class-agnostic): 0.469 (1267/2703)
GT boxes seen with a wrong class at IoU >= 0.5: 99
GT boxes dropped by depth check: 0
GT boxes dropped by min_box_area: 0
```

## Five closest fully visible misses

- `worst_miss_01.jpg`: image `samples/CAM_FRONT/n015-2018-11-21-19-38-26+0800__CAM_FRONT__1542800989912460.jpg`, scene `scene-1100`, class `car`, distance `3.728 m`, visibility `v80-100`, best IoU `0.063`.
- `worst_miss_02.jpg`: image `samples/CAM_FRONT/n015-2018-07-24-11-22-45+0800__CAM_FRONT__1532402929162460.jpg`, scene `scene-0061`, class `person`, distance `3.769 m`, visibility `v80-100`, best IoU `0.000`.
- `worst_miss_03.jpg`: image `samples/CAM_FRONT/n015-2018-11-21-19-38-26+0800__CAM_FRONT__1542800987912460.jpg`, scene `scene-1100`, class `car`, distance `4.392 m`, visibility `v80-100`, best IoU `0.000`.
- `worst_miss_04.jpg`: image `samples/CAM_FRONT/n015-2018-10-02-10-50-40+0800__CAM_FRONT__1538448762512460.jpg`, scene `scene-0796`, class `car`, distance `4.561 m`, visibility `v80-100`, best IoU `0.345`.
- `worst_miss_05.jpg`: image `samples/CAM_FRONT/n008-2018-08-01-15-16-36-0400__CAM_FRONT__1533151607512404.jpg`, scene `scene-0103`, class `car`, distance `4.950 m`, visibility `v80-100`, best IoU `0.450`.
