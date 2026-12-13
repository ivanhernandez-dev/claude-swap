"""``cswap wrap``'s all-over-threshold hold, its own target choice among the
accounts under their switch lines, and the switch record it shares with
``cswap auto``'s cooldown."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from claude_swap import poll_policy, wrap
from claude_swap.autoswitch import NoSwitchEvent, TickOutcome
from tests.test_autoswitch import EngineHarness, _iso_at

NOW = 1_000_000.0


def _u(five: float, seven: float = 0.0, *, five_reset=None, seven_reset=None) -> dict:
    """Usage with both windows; resets are absolute epochs (or None)."""
    usage = {"five_hour": {"pct": five}, "seven_day": {"pct": seven}}
    if five_reset is not None:
        usage["five_hour"]["resets_at"] = _iso_at(five_reset)
    if seven_reset is not None:
        usage["seven_day"]["resets_at"] = _iso_at(seven_reset)
    return usage


def _harness(temp_home: Path, accounts: int = 3, **settings) -> EngineHarness:
    h = EngineHarness(temp_home, **settings)
    for n in range(1, accounts + 1):
        h.seed(n, f"{chr(96 + n)}@example.com")
    h.make_live("a@example.com", 1)
    return h


def _of(h: EngineHarness, cls) -> list:
    return [e for e in h.events if isinstance(e, cls)]


# cswap wrap
# ---------------------------------------------------------------------------


class _Entry:
    def __init__(self, value):
        self._value = value

    def decision_value(self):
        return self._value


class _WrapSwitcher:
    """Wrap's switcher surface. ``switch`` is the hold-off path
    (strategy="best"); ``switch_to`` is the hold-on path, which picks the
    target itself. ``backup_dir`` (optional) receives the state record."""

    def __init__(self, snapshots, switch_results, accounts=("1", "2"), backup_dir=None):
        self._snapshots = list(snapshots)
        self._results = list(switch_results)
        self._accounts = list(accounts)
        self.switch_calls = 0
        self.switch_to_calls: list[tuple[str, str]] = []
        self.fetches: list[set[str] | None] = []
        if backup_dir is not None:
            self.backup_dir = backup_dir

    def switch(self, strategy=None, json_output=False, models=()):
        self.switch_calls += 1
        return self._results.pop(0)

    def switch_to(self, identifier, json_output=False, force=False):
        self.switch_calls += 1
        self.switch_to_calls.append(str(identifier))
        return {
            "switched": True,
            "from": {"number": 1, "email": "a@example.com"},
            "to": {"number": int(identifier), "email": f"{identifier}@example.com"},
            "reason": "switched",
        }

    def _build_accounts_info(self):
        return [
            (int(n), f"{n}@example.com", "", "", n == "1", "", "")
            for n in self._accounts
        ]

    def _collect_usage_entries(self, accounts_info, fetch=None):
        self.fetches.append(fetch)
        snapshot = self._snapshots[0]
        if len(self._snapshots) > 1:
            self._snapshots.pop(0)
        return {num: _Entry(value) for num, value in snapshot.items()}

    def switchable_account_numbers(self):
        return list(self._accounts)


_SWITCHED = {
    "switched": True,
    "from": {"number": 1, "email": "a@example.com"},
    "to": {"number": 2, "email": "b@example.com"},
    "reason": "switched",
}


def _wrap_session(
    switcher,
    *,
    hold=True,
    clock=lambda: NOW,
    thresholds=(90.0, None),
    strategy="best",
):
    lines: list[str] = []
    notifications: list[str] = []
    session = wrap.WrapSession(
        switcher,
        [],
        strategy=strategy,
        out=lines.append,
        notify=notifications.append,
        clock=clock,
        thresholds_for=lambda num: thresholds,
        hold_when_all_over=hold,
    )
    session.injected = []
    session._inject = session.injected.append
    session.lines = lines
    session.notifications = notifications
    return session


class TestWrapHold:
    def test_does_not_rotate_onto_an_over_threshold_account(self, monkeypatch):
        monkeypatch.setattr(wrap, "CONTINUE_DELAY_S", 0.0)
        held = {
            "1": _u(100, 40, five_reset=NOW + 3600),
            "2": _u(95, 40, five_reset=NOW + 1800),
        }
        released = {
            "1": _u(100, 40, five_reset=NOW + 3600),
            "2": _u(0, 40),
        }
        switcher = _WrapSwitcher([held, released], [_SWITCHED])
        session = _wrap_session(switcher)
        sleeps: list[float] = []
        session._sleep = sleeps.append
        session._recover("You've hit your session limit")
        # One wait (toward #2's reset), then exactly one switch after it.
        assert sleeps == [pytest.approx(1800 + poll_policy.RESET_SLACK_S)]
        assert switcher.switch_calls == 1
        assert session.injected == [b"continue\r"]
        text = "\n".join(session.lines)
        assert "all accounts are over their threshold: holding on Account-1" in text
        assert text.count("holding on Account-1") == 1
        assert "hold over" in text

    def test_resumes_on_the_active_account_when_it_resets_first(self, monkeypatch):
        monkeypatch.setattr(wrap, "CONTINUE_DELAY_S", 0.0)
        held = {
            "1": _u(100, 40, five_reset=NOW + 600),
            "2": _u(95, 40, five_reset=NOW + 1800),
        }
        back = {"1": _u(0, 40), "2": _u(95, 40, five_reset=NOW + 1800)}
        switcher = _WrapSwitcher([held, back], [])
        session = _wrap_session(switcher)
        session._sleep = lambda s: None
        session._recover("You've hit your session limit")
        assert switcher.switch_calls == 0
        assert session.injected == [b"continue\r"]
        assert any("quota is back on Account-1" in ln for ln in session.lines)

    def test_active_with_quota_and_everyone_over_rechecks_then_gives_up(self):
        snap = {"1": _u(95, 40), "2": _u(93, 40)}
        switcher = _WrapSwitcher([snap], [])
        session = _wrap_session(switcher)
        sleeps = _bounded_sleeps(session, limit=1)
        session._recover("You've hit your Opus limit")
        assert sleeps == [wrap.RECHECK_DELAY_S]
        assert {"1"} in switcher.fetches
        assert switcher.switch_calls == 0
        assert session.injected == []
        assert any("not switching" in n for n in session.notifications)

    def test_a_stale_reading_on_the_active_account_does_not_end_the_recovery(
        self, monkeypatch
    ):
        monkeypatch.setattr(wrap, "CONTINUE_DELAY_S", 0.0)
        stale = {
            "1": _u(97, 40, five_reset=NOW + 3600),
            "2": _u(95, 40, five_reset=NOW + 1800),
        }
        refreshed = {
            "1": _u(100, 40, five_reset=NOW + 3600),
            "2": _u(95, 40, five_reset=NOW + 1800),
        }
        released = {
            "1": _u(100, 40, five_reset=NOW + 3600),
            "2": _u(0, 40),
        }
        switcher = _WrapSwitcher([stale, refreshed, refreshed, released], [])
        session = _wrap_session(switcher)
        sleeps = _bounded_sleeps(session)
        session._recover("You've hit your session limit")
        assert sleeps[0] == wrap.RECHECK_DELAY_S
        assert sleeps[1] == pytest.approx(1800 + poll_policy.RESET_SLACK_S)
        assert switcher.switch_to_calls == ["2"]
        assert session.injected == [b"continue\r"]
        assert any("holding on Account-1" in n for n in session.notifications)

    def test_a_candidate_under_threshold_switches_immediately(self, monkeypatch):
        monkeypatch.setattr(wrap, "CONTINUE_DELAY_S", 0.0)
        snap = {"1": _u(100, 40), "2": _u(50, 40)}
        switcher = _WrapSwitcher([snap], [_SWITCHED])
        session = _wrap_session(switcher)
        session._sleep = lambda s: pytest.fail("held with a healthy candidate")
        session._recover("You've hit your session limit")
        assert switcher.switch_calls == 1
        assert session.injected == [b"continue\r"]

    def test_hold_off_rotates_as_before(self, monkeypatch):
        monkeypatch.setattr(wrap, "CONTINUE_DELAY_S", 0.0)
        snap = {"1": _u(100, 40), "2": _u(95, 40)}
        switcher = _WrapSwitcher([snap], [_SWITCHED])
        session = _wrap_session(switcher, hold=False)
        session._sleep = lambda s: pytest.fail("hold is off")
        session._recover("You've hit your session limit")
        assert switcher.switch_calls == 1


def _bounded_sleeps(session, limit=5):
    """Record sleeps without waiting; fail (instead of hanging) past
    ``limit`` — a recovery loop that never ends is the bug class here."""
    sleeps: list[float] = []

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) > limit:
            pytest.fail(f"recovery kept waiting: {sleeps}")

    session._sleep = sleep
    return sleeps


class TestWrapTargetsUnderThreshold:
    """With the hold on, wrap chooses its target itself — only among
    accounts under their thresholds, by headroom — instead of
    ``switch(strategy="best")``, which ranks on headroom alone."""

    def test_picks_the_under_threshold_account_not_the_most_headroom(self, monkeypatch):
        # threshold 50 / weekly 95: #2 has more headroom (45) but its 5h (55)
        # is over the 5h line; #3 (30 headroom) is under both lines.
        monkeypatch.setattr(wrap, "CONTINUE_DELAY_S", 0.0)
        snap = {"1": _u(100, 0), "2": _u(55, 0), "3": _u(10, 70)}
        switcher = _WrapSwitcher([snap], [], accounts=("1", "2", "3"))
        session = _wrap_session(switcher, thresholds=(50.0, 95.0))
        _bounded_sleeps(session, limit=0)
        session._recover("You've hit your session limit")
        assert switcher.switch_to_calls == ["3"]
        assert session.injected == [b"continue\r"]

    def test_most_headroom_among_the_under_threshold_ones(self, monkeypatch):
        monkeypatch.setattr(wrap, "CONTINUE_DELAY_S", 0.0)
        snap = {"1": _u(100, 0), "2": _u(60, 10), "3": _u(20, 30)}
        switcher = _WrapSwitcher([snap], [], accounts=("1", "2", "3"))
        session = _wrap_session(switcher)
        _bounded_sleeps(session, limit=0)
        session._recover("You've hit your session limit")
        assert switcher.switch_to_calls == ["3"]
        assert "at-limit; from #1 5h 100% · 7d 0% -> to #3 5h 20% · 7d 30%" in session.lines

    def test_next_available_takes_rotation_order_among_the_under_threshold(
        self, monkeypatch
    ):
        monkeypatch.setattr(wrap, "CONTINUE_DELAY_S", 0.0)
        snap = {
            "1": _u(100, 0),
            "2": _u(95, 0),
            "3": _u(60, 10),
            "4": _u(5, 5),
        }
        switcher = _WrapSwitcher([snap], [], accounts=("1", "2", "3", "4"))
        session = _wrap_session(switcher, strategy="next-available")
        _bounded_sleeps(session, limit=0)
        session._recover("You've hit your session limit")
        assert switcher.switch_to_calls == ["3"]

    def test_next_available_wraps_around_the_rotation(self, monkeypatch):
        monkeypatch.setattr(wrap, "CONTINUE_DELAY_S", 0.0)
        snap = {"1": _u(40, 0), "2": _u(100, 0), "3": _u(95, 0)}
        switcher = _WrapSwitcher([snap], [], accounts=("1", "2", "3"))
        switcher._build_accounts_info = lambda: [
            (int(n), f"{n}@example.com", "", "", n == "2", "", "")
            for n in ("1", "2", "3")
        ]
        session = _wrap_session(switcher, strategy="next-available")
        _bounded_sleeps(session, limit=0)
        session._recover("You've hit your session limit")
        assert switcher.switch_to_calls == ["1"]

    def test_keeps_waiting_while_nothing_is_under(self, monkeypatch):
        # #2 is at its limit and #3 unreadable: not a hold (nothing movable
        # to hold back from), and nothing is under its threshold either —
        # wait for the first release (#2 at +900s) instead of rotating.
        monkeypatch.setattr(wrap, "CONTINUE_DELAY_S", 0.0)
        waiting = {
            "1": _u(100, 0, five_reset=NOW + 3600),
            "2": _u(100, 0, five_reset=NOW + 900),
            "3": None,
        }
        released = {"1": _u(100, 0, five_reset=NOW + 3600), "2": _u(5, 0), "3": None}
        switcher = _WrapSwitcher(
            [waiting, waiting, waiting, released], [], accounts=("1", "2", "3")
        )
        session = _wrap_session(switcher)
        sleeps = _bounded_sleeps(session)
        session._recover("You've hit your session limit")
        assert sleeps and sleeps[0] == pytest.approx(900 + poll_policy.RESET_SLACK_S)
        assert switcher.switch_to_calls == ["2"]
        assert any("no account under its threshold" in ln for ln in session.lines)

    def test_resumes_on_the_active_once_it_is_under_after_a_wait(self, monkeypatch):
        monkeypatch.setattr(wrap, "CONTINUE_DELAY_S", 0.0)
        waiting = {
            "1": _u(100, 0, five_reset=NOW + 600),
            "2": _u(95, 0, five_reset=NOW + 900),
            "3": None,
        }
        back = {"1": _u(3, 0), "2": _u(5, 0), "3": None}
        switcher = _WrapSwitcher(
            [waiting, waiting, waiting, back], [], accounts=("1", "2", "3")
        )
        session = _wrap_session(switcher)
        _bounded_sleeps(session)
        session._recover("You've hit your session limit")
        # #2 is under too, but the account in use is back: resume there.
        assert switcher.switch_to_calls == []
        assert session.injected == [b"continue\r"]
        assert any("quota is back on Account-1" in ln for ln in session.lines)


class TestWrapSharesTheCooldown:
    def test_a_wrap_switch_is_recorded_for_cswap_auto(self, tmp_path, monkeypatch):
        monkeypatch.setattr(wrap, "CONTINUE_DELAY_S", 0.0)
        snap = {"1": _u(100, 40, five_reset=NOW + 3600), "2": _u(10, 20)}
        switcher = _WrapSwitcher([snap], [], backup_dir=tmp_path)
        session = _wrap_session(switcher)
        _bounded_sleeps(session, limit=0)
        session._recover("You've hit your session limit")
        state = json.loads((tmp_path / "autoswitch_state.json").read_text())
        assert state["lastSwitchAt"] == NOW
        assert state["lastSwitchTo"] == "2"
        assert state["lastSwitchFrom"] == 1
        assert state["leftTrigger"] == "at-limit"
        assert state["leftHeadroom"] == 0.0
        assert state["leftRecoveryAt"] == pytest.approx(NOW + 3600)

    def test_hold_off_switches_are_recorded_too(self, tmp_path, monkeypatch):
        monkeypatch.setattr(wrap, "CONTINUE_DELAY_S", 0.0)
        snap = {"1": _u(100, 40), "2": _u(95, 40)}
        switcher = _WrapSwitcher([snap], [_SWITCHED], backup_dir=tmp_path)
        session = _wrap_session(switcher, hold=False)
        _bounded_sleeps(session, limit=0)
        session._recover("You've hit your session limit")
        state = json.loads((tmp_path / "autoswitch_state.json").read_text())
        assert state["lastSwitchTo"] == "2"

    def test_the_engine_honours_a_wrap_switch_cooldown(self, temp_home):
        # A wrap switch 1 -> 2 a minute ago: auto must not proactively move
        # again inside its cooldown.
        h = _harness(temp_home)
        h.switcher.switch_to("2", json_output=True)
        wrap._record_external_switch(
            h.switcher.backup_dir,
            now=h.clock.now - 60,
            to_number="2",
            from_number=1,
            from_usage=_u(100, 40),
        )
        outcome = h.tick_with_usage({
            "1": _u(100, 40), "2": _u(95, 40), "3": _u(10, 10),
        })
        assert outcome is TickOutcome.NO_ACTION
        assert [e.reason for e in _of(h, NoSwitchEvent)] == ["cooldown"]
        assert h.active_number() == 2
