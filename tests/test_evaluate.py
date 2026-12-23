import numpy as np
from scipy.optimize import linear_sum_assignment

from src.evaluate import iou, match_predictions, optimal_iou_pairs


def test_threshold_first_matching_beats_raw_total_iou():
    matrix = np.array([[0.99, 0.51], [0.50, 0.49]])
    old_rows, old_cols = linear_sum_assignment(1.0 - matrix)
    old_valid = sum(matrix[row, col] >= 0.5 for row, col in zip(old_rows, old_cols))
    new_pairs = optimal_iou_pairs(matrix, threshold=0.5)
    assert old_valid == 1
    assert len(new_pairs) == 2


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
