import numpy as np

from nba_defense.possessions import ball_control, ball_handler, normalise


def test_handler_within_3ft_and_below_10ft():
    xy = np.zeros((3, 10, 2)); xy[:, :, 0] = np.arange(10) * 10.0
    ball = np.array([[1.0, 0, 4], [5.0, 0, 4], [1.0, 0, 12]])
    slot, d = ball_handler(xy, ball)
    assert list(slot) == [0, -1, -1]          # near player 0; too far; ball too high


def test_control_needs_sustained_opponent_touch():
    A, B = 1, 2
    h = np.array([A, A, 0, B, A, A, B, B, B, B, B])
    br = np.zeros(len(h), bool); br[0] = True
    ctrl = ball_control(h, br, switch_frames=3)
    assert list(ctrl[:6]) == [A] * 6                 # one-frame touch by B is ignored
    assert list(ctrl[6:]) == [B] * 5                 # switch back-dated to start of B's run


def test_control_resets_at_breaks():
    h = np.array([1, 1, 0, 0, 2]); br = np.array([True, False, True, False, False])
    assert list(ball_control(h, br, 3)) == [1, 1, 0, 0, 2]


def test_normalise_rotates_court():
    xy = np.array([[[10.0, 5.0]] * 10]); ball = np.array([[20.0, 30.0, 3.0]])
    xy2, b2 = normalise(xy, ball, np.array([True]))
    assert np.allclose(xy2[0, 0], [84.0, 45.0]) and np.allclose(b2[0], [74.0, 20.0, 3.0])
