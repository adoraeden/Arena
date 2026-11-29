
import pytest

from arena.core.vector import Vector2D


def test_vector_addition():
    a = Vector2D(10, 20)
    b = Vector2D(5, 3)

    result = a + b

    assert result == Vector2D(15, 23)


def test_vector_subtraction():
    a = Vector2D(10, 20)
    b = Vector2D(5, 3)

    result = a - b

    assert result == Vector2D(5, 17)


def test_vector_scalar_multiplication():
    vector = Vector2D(3, 4)

    result = vector * 2

    assert result == Vector2D(6, 8)


def test_reverse_scalar_multiplication():
    vector = Vector2D(3, 4)

    result = 2 * vector

    assert result == Vector2D(6, 8)


def test_vector_magnitude():
    vector = Vector2D(3, 4)

    assert vector.magnitude() == pytest.approx(5.0)


def test_distance_between_positions():
    a = Vector2D(10, 10)
    b = Vector2D(13, 14)

    assert a.distance_to(b) == pytest.approx(5.0)


def test_original_vectors_remain_unchanged():
    a = Vector2D(10, 20)
    b = Vector2D(5, 3)

    result = a + b

    assert a == Vector2D(10, 20)
    assert b == Vector2D(5, 3)
    assert result == Vector2D(15, 23)
