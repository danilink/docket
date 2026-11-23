from docket.throughput import Measurement, capacity


def test_a_server_that_takes_one_call_at_a_time_has_capacity_one() -> None:
    measured = [Measurement(1, 581, 2), Measurement(2, 580, 2), Measurement(4, 572, 2)]

    assert capacity(measured) == 1


def test_the_smallest_concurrency_close_to_the_best_is_enough() -> None:
    measured = [Measurement(1, 500, 0), Measurement(2, 950, 0), Measurement(4, 1000, 0)]

    assert capacity(measured) == 2


def test_a_concurrency_that_loses_notes_does_not_count_however_fast() -> None:
    measured = [Measurement(1, 590, 2), Measurement(20, 2168, 16)]

    assert capacity(measured) == 1


def test_with_nothing_measured_one_call_at_a_time() -> None:
    assert capacity([]) == 1
