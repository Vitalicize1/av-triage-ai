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
  20-40m: 0.346 (531/1534)
  40m+: 0.213 (358/1677)

Recall by night/day:
  day: 0.349 (1095/3136)
  night: 0.249 (233/937)

Recall by rain/dry:
  dry: 0.339 (1236/3651)
  rain: 0.218 (92/422)

Recall by visibility:
  v0-40: 0.082 (89/1089)
  v40-60: 0.213 (99/465)
  v60-80: 0.267 (129/483)
  v80-100: 0.497 (1011/2036)

Recall by in-frame ratio:
  <0.5: 0.271 (93/343)
  >=0.5: 0.331 (1235/3730)

Vehicle recall (class-labeled, car/truck/bus): 0.409 (1106/2703)
Vehicle recall (class-agnostic): 0.469 (1267/2703)
GT boxes seen with a wrong class at IoU >= 0.5: 99
GT boxes dropped by depth check: 0
GT boxes with any corner behind z <= 0.1 before depth check: 0
GT boxes dropped by min_box_area: 0
```

## Matching change

Optimal per-class IoU matching changed overall recall from 0.326 under the previous greedy matcher to 0.326 (+0.000).

## Five closest fully visible, in-frame misses

- `worst_miss_01.jpg`: image `samples/CAM_FRONT/n008-2018-08-28-16-43-51-0400__CAM_FRONT__1535489309862404.jpg`, scene `scene-0553`, class `person`, distance `6.543 m`, visibility `v80-100`, best IoU `0.448`.
- `worst_miss_02.jpg`: image `samples/CAM_FRONT/n008-2018-08-28-16-43-51-0400__CAM_FRONT__1535489312362404.jpg`, scene `scene-0553`, class `person`, distance `6.601 m`, visibility `v80-100`, best IoU `0.718`.
- `worst_miss_03.jpg`: image `samples/CAM_FRONT/n008-2018-08-28-16-43-51-0400__CAM_FRONT__1535489312862404.jpg`, scene `scene-0553`, class `person`, distance `6.624 m`, visibility `v80-100`, best IoU `0.619`.
- `worst_miss_04.jpg`: image `samples/CAM_FRONT/n008-2018-08-28-16-43-51-0400__CAM_FRONT__1535489304912404.jpg`, scene `scene-0553`, class `person`, distance `6.663 m`, visibility `v80-100`, best IoU `0.446`.
- `worst_miss_05.jpg`: image `samples/CAM_FRONT/n008-2018-08-28-16-43-51-0400__CAM_FRONT__1535489309362404.jpg`, scene `scene-0553`, class `person`, distance `6.724 m`, visibility `v80-100`, best IoU `0.395`.
