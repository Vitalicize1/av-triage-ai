from app import app


def test_home_page_loads():
    app.config.update(TESTING=True)
    response = app.test_client().get("/")
    assert response.status_code == 200
    assert b"See what YOLO finds" in response.data


def test_results_page_loads():
    app.config.update(TESTING=True)
    response = app.test_client().get("/results")
    assert response.status_code == 200
    assert b"How the detector performs" in response.data


def test_api_detect_example_returns_detection():
    app.config.update(TESTING=True)
    response = app.test_client().get("/api/detect?example=worst_miss_01.jpg")
    assert response.status_code == 200
    payload = response.get_json()
    assert len(payload["detections"]) > 0

