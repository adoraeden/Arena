import pytest

pytest.importorskip("pygame")

from arena.visualization.window import SimulationWindow


def test_window_rejects_zero_width():
    with pytest.raises(ValueError):
        SimulationWindow(width=0, height=700)


def test_window_rejects_negative_height():
    with pytest.raises(ValueError):
        SimulationWindow(width=1000, height=-100)
