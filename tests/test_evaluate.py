from src.evaluate import iou, match_predictions


def test_greedy_iou_matching_uses_each_ground_truth_once():
    ground_truth = [
        {"class_name": "car", "box": (0, 0, 100, 100)},
        {"class_name": "car", "box": (200, 200, 300, 300)},
    ]
    predictions = [
        {"class_name": "car", "confidence": 0.95, "box": (0, 0, 100, 100)},
        {"class_name": "car", "confidence": 0.80, "box": (190, 190, 290, 290)},
    ]
    matches, false_positives = match_predictions(ground_truth, predictions)
    assert iou(ground_truth[0]["box"], predictions[0]["box"]) == 1.0
    assert [match["matched"] for match in matches] == [True, True]
    assert [round(match["best_iou"], 2) for match in matches] == [1.0, 0.68]
    assert false_positives == []
