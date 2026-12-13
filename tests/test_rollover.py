"""Hand-built cases for the midnight-rollover logic. Run directly or via run.py."""
import importlib
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
# The rule lives in src/03_clean.py. A module name that starts with a digit
# cannot be imported with a plain `import`, so it is loaded by name. Loading
# it runs nothing: the step itself only runs under `if __name__ == "__main__"`.
_clean = importlib.import_module("03_clean")
parse_time_of_day, rebuild_offsets = _clean.parse_time_of_day, _clean.rebuild_offsets

NAN = np.nan


def hms(s):
    """Convert one "HH:MM:SS" string to seconds after midnight.

    Args:
        s: time of day.

    Returns:
        Seconds after midnight (float).
    """
    return float(parse_time_of_day([s])[0])


def row(*stamps):
    """Build one incident from a list of stamps.

    Args:
        *stamps: times of day in stage order; an empty string means missing.

    Returns:
        List of seconds after midnight, NaN where missing.
    """
    return [hms(s) if s else NAN for s in stamps]


def test_parse():
    """Valid times convert; empty gives NaN; malformed times give -1."""
    assert hms("00:00:00") == 0 and hms("23:59:59") == 86399 and hms("01:02:03") == 3723
    assert np.isnan(parse_time_of_day([""])[0]) and np.isnan(parse_time_of_day([None])[0])
    assert parse_time_of_day(["25:00:00"])[0] == -1 and parse_time_of_day(["1:2:3"])[0] == -1


def test_no_rollover():
    """An incident inside one day crosses no midnight and flags nothing."""
    a, n, o = rebuild_offsets(np.array([row("10:00:00", "10:05:00", "10:06:00", "10:20:00")]))
    assert n[0] == 0 and not o.any()
    assert (a[0, 3] - a[0, 0]) / 60 == 20


def test_single_rollover():
    # call at 23:50, dispatched 00:10 next day, arrives 00:25
    """A call at 23:50 dispatched at 00:10 crosses one midnight (20 minutes)."""
    a, n, o = rebuild_offsets(np.array([row("23:50:00", "00:10:00", "00:11:00", "00:25:00")]))
    assert n[0] == 1 and not o.any()
    assert (a[0, 1] - a[0, 0]) / 60 == 20 and (a[0, 3] - a[0, 0]) / 60 == 35


def test_rollover_with_missing_stage():
    # arrival missing; the hospital stages are after midnight
    """A missing stage stays missing and later stages are still placed correctly."""
    a, n, o = rebuild_offsets(np.array([row("23:30:00", "23:40:00", "23:41:00", "", "",
                                             "00:15:00", "00:50:00", "00:55:00")]))
    assert n[0] == 1 and np.isnan(a[0, 3]) and not o.any()
    assert (a[0, 6] - a[0, 5]) / 60 == 35 and (a[0, 5] - a[0, 0]) / 60 == 45


def test_long_wait_across_midnight():
    # call 20:00, dispatched 03:00 next day: 7 hours, not minus 17 hours
    """20:00 to 03:00 is 7 hours, not minus 17."""
    a, n, o = rebuild_offsets(np.array([row("20:00:00", "03:00:00", "03:02:00", "03:20:00")]))
    assert n[0] == 1 and (a[0, 1] - a[0, 0]) / 3600 == 7


def test_two_rollovers():
    # 23:00, then 12:00 (next day), then 02:00 (the day after that)
    """An incident open for over a day crosses two midnights (27 hours)."""
    a, n, o = rebuild_offsets(np.array([row("23:00:00", "12:00:00", "", "", "", "", "",
                                             "02:00:00")]))
    assert n[0] == 2 and (a[0, 7] - a[0, 0]) / 3600 == 27 and not o.any()


def test_out_of_order_is_not_a_rollover():
    # arrival stamped two minutes before "mobile": recorded out of order
    """A stamp two minutes early is flagged, with no day added, and the next
    stage is compared with the latest time seen.
    """
    a, n, o = rebuild_offsets(np.array([row("10:00:00", "10:05:00", "10:10:00", "10:08:00",
                                             "10:30:00")]))
    assert n[0] == 0 and o[0, 3] and not o[0, 4]
    assert (a[0, 3] - a[0, 0]) / 60 == 8
    # the stage after an out-of-order one is compared with the latest time seen
    assert (a[0, 4] - a[0, 0]) / 60 == 30


def test_out_of_order_after_midnight_keeps_day():
    """An out-of-order stamp after midnight stays on the correct day."""
    a, n, o = rebuild_offsets(np.array([row("23:55:00", "00:05:00", "00:20:00", "00:18:00")]))
    assert n[0] == 1 and o[0, 3] and (a[0, 3] - a[0, 0]) / 60 == 23


def test_threshold_boundary():
    # exactly 6 hours back counts as a rollover; just under does not
    """Exactly 6 hours back is a rollover; one second less is out of order."""
    a, n, o = rebuild_offsets(np.array([row("12:00:00", "06:00:00"), row("12:00:00", "06:00:01")]))
    assert n.tolist() == [1, 0] and o[:, 1].tolist() == [False, True]


def test_never_negative_when_in_order():
    """5,000 random in-order incidents are recovered exactly, with no flags."""
    rng = np.random.default_rng(0)
    start = rng.integers(0, 86400, 5000).astype(float)
    gaps = rng.integers(0, 5 * 3600, (5000, 7)).astype(float)   # each stage up to 5 h later
    true_abs = np.column_stack([start, start[:, None] + np.cumsum(gaps, axis=1)])
    a, n, o = rebuild_offsets(true_abs % 86400)
    assert np.allclose(a, true_abs) and not o.any()
    assert (np.diff(a, axis=1) >= 0).all()


def run_all():
    """Run every function in this file whose name starts with test_.

    Args:
        None.

    Returns:
        None. Prints the number of tests passed; an AssertionError stops the run.
    """
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    print("=" * 65)
    print("STUDENT B - MIDNIGHT ROLLOVER TESTS")
    print("=" * 65)
    for t in tests:
        t()
        print(f"PASS | {t.__name__}")
    print("\n" + "=" * 65)
    print(f"ROLLOVER TESTS COMPLETED: {len(tests)} PASSED")
    print("=" * 65)


if __name__ == "__main__":
    run_all()
