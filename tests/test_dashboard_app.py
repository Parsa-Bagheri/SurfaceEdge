from __future__ import annotations

from volarb.dashboard.app import create_app


def test_api_scan_rejects_invalid_integer_override(monkeypatch):
    app = create_app()
    client = app.test_client()

    called = False

    def fail_if_called(*_args):
        nonlocal called
        called = True
        raise AssertionError("scanner should not run for invalid input")

    monkeypatch.setattr("volarb.dashboard.app.SurfaceRVScanner.scan", fail_if_called)

    response = client.get("/api/scan?dte_min=abc&ticker=AAPL")

    assert response.status_code == 400
    assert (
        response.get_json()["error"]
        == "Invalid value for dte_min: expected an integer."
    )
    assert response.get_json()["summary"]["median_spread"] is None
    assert response.get_json()["summary"]["median_iv"] is None
    assert "NaN" not in response.get_data(as_text=True)
    assert not called


def test_scan_renders_validation_error_for_invalid_float_override(monkeypatch):
    app = create_app()
    client = app.test_client()

    called = False

    def fail_if_called(*_args):
        nonlocal called
        called = True
        raise AssertionError("scanner should not run for invalid input")

    monkeypatch.setattr("volarb.dashboard.app.SurfaceRVScanner.scan", fail_if_called)

    response = client.post(
        "/scan",
        data={
            "ticker": "AAPL",
            "mode": "balanced",
            "max_proportional_spread": "bad",
        },
    )

    assert response.status_code == 200
    assert (
        "Invalid value for max_proportional_spread: expected a number."
        in response.get_data(as_text=True)
    )
    assert not called
