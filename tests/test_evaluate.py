from src.evaluate import iou, match_predictions


def test_optimal_iou_matching_recovers_overlapping_ground_truth_boxes():
    ground_truth = [
        {"class_name": "car", "box": (0, 0, 100, 100)},
        {"class_name": "car", "box": (20, 0, 120, 100)},
    ]
    predictions = [
        {"class_name": "car", "confidence": 0.95, "box": (10, 0, 110, 100)},
        {"class_name": "car", "confidence": 0.80, "box": (0, 0, 70, 100)},
    ]
    matches, false_positives = match_predictions(ground_truth, predictions)
    assert round(iou(ground_truth[0]["box"], predictions[0]["box"]), 2) == 0.82
    assert [match["matched"] for match in matches] == [True, True]
    assert [round(match["best_iou"], 2) for match in matches] == [0.7, 0.82]
    assert false_positives == []
