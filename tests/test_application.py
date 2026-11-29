
import pytest

from arena.application import Application


class FakeClock:
    def __init__(self):
        self.fps_limits = []

    def tick(self, fps):
        self.fps_limits.append(fps)


class FakeWindow:
    def __init__(self, frames_to_run=2):
        self.running = True
        self.frames_to_run = frames_to_run
        self.event_calls = 0
        self.clear_calls = 0
        self.display_calls = 0
        self.close_calls = 0
        self.clock = FakeClock()

    def handle_events(self):
        self.event_calls += 1

        if self.event_calls > self.frames_to_run:
            self.running = False

    def clear(self):
        self.clear_calls += 1

    def display(self):
        self.display_calls += 1

    def close(self):
        self.close_calls += 1


class FakeRunner:
    def __init__(self):
        self.start_calls = 0
        self.tick_calls = 0

    def start(self):
        self.start_calls += 1

    def tick(self):
        self.tick_calls += 1
        return 1


def test_application_rejects_zero_fps():
    window = FakeWindow()
    runner = FakeRunner()

    with pytest.raises(ValueError):
        Application(window, runner, target_fps=0)


def test_application_rejects_negative_fps():
    window = FakeWindow()
    runner = FakeRunner()

    with pytest.raises(ValueError):
        Application(window, runner, target_fps=-60)


def test_application_starts_runner():
    window = FakeWindow()
    runner = FakeRunner()

    Application(window, runner).run()

    assert runner.start_calls == 1


def test_application_runs_until_window_closes():
    window = FakeWindow(frames_to_run=2)
    runner = FakeRunner()

    Application(window, runner).run()

    assert runner.tick_calls == 2
    assert window.clear_calls == 2
    assert window.display_calls == 2


def test_application_limits_frame_rate():
    window = FakeWindow(frames_to_run=2)
    runner = FakeRunner()

    Application(window, runner, target_fps=60).run()

    assert window.clock.fps_limits == [60, 60]


def test_application_closes_window_after_running():
    window = FakeWindow()
    runner = FakeRunner()

    Application(window, runner).run()

    assert window.close_calls == 1


def test_application_closes_window_if_runner_fails():
    window = FakeWindow()

    class FailingRunner:
        def start(self):
            pass

        def tick(self):
            raise RuntimeError("Simulation failed")

    application = Application(window, FailingRunner())

    with pytest.raises(RuntimeError):
        application.run()

    assert window.close_calls == 1
