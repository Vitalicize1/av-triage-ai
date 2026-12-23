# Evaluation results

```text
Overall recall: 0.327 (1331/4073)
Overall precision: 0.572 (1331/2325)

Recall by class:
  bicycle: 0.037 (3/82)
  bus: 0.233 (42/180)
  car: 0.434 (1020/2349)
  motorcycle: 0.020 (3/147)
  person: 0.190 (217/1141)
  truck: 0.264 (46/174)

Recall by distance bucket:
  0-20m: 0.510 (440/862)
  20-40m: 0.347 (533/1534)
  40m+: 0.213 (358/1677)

Recall by night/day:
  day: 0.350 (1098/3136)
  night: 0.249 (233/937)

Recall by rain/dry:
  dry: 0.339 (1239/3651)
  rain: 0.218 (92/422)

Recall by visibility:
  v0-40: 0.083 (90/1089)
  v40-60: 0.217 (101/465)
  v60-80: 0.267 (129/483)
  v80-100: 0.497 (1011/2036)

Recall by in-frame ratio:
  <0.5: 0.271 (93/343)
  >=0.5: 0.332 (1238/3730)

Vehicle recall (class-labeled, car/truck/bus): 0.410 (1108/2703)
Vehicle recall (class-agnostic): 0.469 (1267/2703)
GT boxes seen with a wrong class at IoU >= 0.5: 99
GT boxes dropped by depth check: 0
GT boxes with any corner behind z <= 0.1 before depth check: 0
GT boxes dropped by min_box_area: 0
```

## Matching change

Optimal per-class IoU matching changed overall recall from 0.326 under the previous greedy matcher to 0.327 (+0.001).

## LLM ticket drafting

Twenty varied miss cases and editable rule-based seed labels are in `docs/llm_cases.json` and `docs/llm_labels.json`. The v1/v2 comparison, including the current unavailable-Ollama run, is in [docs/llm_eval.md](llm_eval.md); install Ollama and run `python src/eval_llm.py` to replace the failed-call cache with model results.

## Five closest fully visible, in-frame misses

- `worst_miss_01.jpg`: image `samples/CAM_FRONT/n015-2018-11-21-19-38-26+0800__CAM_FRONT__1542800989912460.jpg`, scene `scene-1100`, class `car`, distance `26.594 m`, visibility `v80-100`, best IoU `0.000`.
- `worst_miss_02.jpg`: image `samples/CAM_FRONT/n015-2018-11-21-19-38-26+0800__CAM_FRONT__1542800853912460.jpg`, scene `scene-1094`, class `person`, distance `8.707 m`, visibility `v80-100`, best IoU `0.338`.
- `worst_miss_03.jpg`: image `samples/CAM_FRONT/n008-2018-08-28-16-43-51-0400__CAM_FRONT__1535489309862404.jpg`, scene `scene-0553`, class `person`, distance `6.543 m`, visibility `v80-100`, best IoU `0.448`.
- `worst_miss_04.jpg`: image `samples/CAM_FRONT/n015-2018-07-24-11-22-45+0800__CAM_FRONT__1532402941262460.jpg`, scene `scene-0061`, class `car`, distance `8.414 m`, visibility `v80-100`, best IoU `0.000`.
- `worst_miss_05.jpg`: image `samples/CAM_FRONT/n015-2018-10-08-15-36-50+0800__CAM_FRONT__1538984238412460.jpg`, scene `scene-0916`, class `motorcycle`, distance `11.533 m`, visibility `v80-100`, best IoU `0.185`.
