"""PTY wrapper: run ``claude``, detect mid-turn rate limits, switch and resume.

``cswap auto`` switches *proactively* between turns by polling the usage API,
but a turn that starts under the threshold can still burn through the limit
mid-flight: Claude Code aborts the turn with "You've hit your session limit"
(or weekly / per-model / spend variant) and sits idle at the prompt — even if
another account has quota, and even if ``cswap auto`` swaps the credentials
underneath it, because nothing tells the session to retry.

This module is the reactive safety net. It runs ``claude`` under a PTY,
proxies I/O transparently, and scans the output stream for the limit
messages. On a hit it:

1. Switches to the best account with headroom (``ClaudeAccountSwitcher``
   ``strategy="best"`` — freshening, quarantine and locking included). Live
   claude processes hot-reload ``~/.claude/.credentials.json`` by mtime, so
   the next request uses the new account.
2. Types ``continue`` at the prompt so the aborted turn resumes.
3. When EVERY account is exhausted, computes the earliest recovery across
   accounts — per account the latest reset among its exhausted windows
   (5h, 7d, and configured per-model scoped windows), then the minimum
   across accounts, mirroring ``AutoSwitchEngine._earliest_recovery`` —
   sleeps, and switches + continues when quota returns.
4. With the hold on (the default; ``--no-hold-when-all-over-threshold``
   turns it off), when every OTHER account is over its switch line too
   (each window against ``lines.window_line``: the account's effective
   ``threshold`` for 5h, ``autoswitch.weeklyThreshold`` for the weekly
   windows once set), it does
   not rotate onto them — that only burns the next nearly-spent account.
   It waits instead until some account drops back under its thresholds
   (typically a 5h reset), then resumes there: the same rule ``cswap auto``
   follows.

The terminal belongs to claude's TUI, so the wrapper never writes to it:
status lines go to the claude-swap log, and the few events worth
interrupting for (a switch, the start of a wait, giving up) are posted as
desktop notifications.

The wrapper never parses or rewrites claude's arguments: everything after
``cswap wrap`` (optionally separated by ``--``) is passed through verbatim,
and claude's exit code becomes the wrapper's.
"""

from __future__ import annotations

import fcntl
import functools
import json
import logging
import os
import re
import select
import signal
import subprocess
import sys
import termios
import threading
import time
import tty
from collections.abc import Callable, Sequence
from pathlib import Path

from claude_swap import oauth, poll_policy
from claude_swap.autoswitch import (
    STATE_FILENAME,
    STATE_SCHEMA_VERSION,
    _binding_recovery_ts,
    _window_pcts,
)
from claude_swap.exceptions import ClaudeSwitchError
from claude_swap.lines import window_line
from claude_swap.locking import FileLock
from claude_swap.settings import atomic_write_json
from claude_swap.switcher import ClaudeAccountSwitcher

# ---------------------------------------------------------------------------
# Limit-message detection
# ---------------------------------------------------------------------------

# ANSI/VT escape sequences: CSI (...\x1b[...letter), OSC (\x1b]...BEL or ST),
# and two-byte escapes. Stripped before matching so color/cursor codes
# splitting the message across a redraw can't hide it.
_ANSI_RE = re.compile(
    r"\x1b\[[0-9;?]*[ -/]*[@-~]"  # CSI
    r"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"  # OSC
    r"|\x1b[@-Z\\-_]"  # 2-byte
)

# Claude Code renders rate-limit exhaustion as "You've hit your <kind>", with
# kind in session limit (5h), weekly limit (7d), Opus/Sonnet/<scoped> limit
# (per-model weekly), fast limit, monthly (spend) limit, channel's monthly
# spend limit, team's shared budget. Match the prefix plus any short
# "<words> limit|budget" tail so future kinds are caught too.
_LIMIT_RE = re.compile(
    r"You've hit your [\w'’\- ]{0,48}?(?:limit|budget)", re.IGNORECASE
)

# Rolling stripped-output window scanned for the message. The notification
# renders near the bottom of the screen; a few KB of scrollback is plenty.
_SCAN_WINDOW_BYTES = 16384

# Minimum seconds between two recovery runs. Claude can re-print the notice
# on redraw/resize, and a resumed turn can hit the NEXT account's limit —
# each trigger must be a deliberate, serialized decision.
TRIGGER_DEBOUNCE_S = 15.0

# Delay between the credential swap and typing "continue": the live session
# reloads credentials on mtime, and the switch's own post-write settles fast,
# but the resumed request must not race the reload.
CONTINUE_DELAY_S = 2.0

# When no account advertises a provable reset time, re-check on this cadence
# (mirrors autoswitch.NO_RESET_FALLBACK_S).
NO_RESET_FALLBACK_S = 300.0

# Never sleep past a known reset in one go (mirrors autoswitch.MAX_SLEEP_S):
# providers can grant quota early, and the user may have re-enabled or
# re-added an account while we waited.
MAX_SLEEP_S = poll_policy.EXHAUSTED_INTERVAL_S

# A reading younger than the serve TTL is served from the store without a
# fetch, so right after a real limit the active account can still show
# headroom. Before giving up on such an account, wait this long so the
# reading can be refetched.
RECHECK_DELAY_S = poll_policy.SERVE_TTL_S + 5.0

NOTIFY_TIMEOUT_S = 10.0


def strip_ansi(data: bytes) -> str:
    """Decode and de-escape a raw PTY output chunk for scanning."""
    text = data.decode("utf-8", errors="replace")
    return _ANSI_RE.sub("", text)


def find_limit_message(text: str) -> str | None:
    """The matched limit message in ``text``, or None."""
    match = _LIMIT_RE.search(text)
    return match.group(0) if match else None


def earliest_recovery_ts(
    usage_by_account: dict[str, dict | str | None],
    models: Sequence[str],
    now: float,
) -> float | None:
    """Epoch when the first exhausted account becomes usable again, or None.

    Per account, usability returns at the LATEST reset among its >=100%
    relevant windows (5h, 7d, configured scoped models) — an account blocked
    on both 5h and a scoped weekly limit isn't back when the 5h rolls over.
    The answer is the minimum across accounts. Returns None when no account
    is provably exhausted, or when some exhausted account carries no reset
    time (it could recover at any moment — don't oversleep on another
    account's later known reset). Same rule as the auto engine's blocked
    state.
    """
    earliest: float | None = None
    for usage in usage_by_account.values():
        if not isinstance(usage, dict):
            return None  # unknown usage -> recovery unprovable
        blocked = [
            True for _, pct, _ in oauth.relevant_windows(usage, models) if pct >= 100.0
        ]
        if not blocked:
            continue  # not exhausted — doesn't gate the wait
        usable_at = poll_policy.limiting_reset_ts(usage, tuple(models))
        if usable_at is None or usable_at <= now:
            return None
        if earliest is None or usable_at < earliest:
            earliest = usable_at
    return earliest


Thresholds = tuple[float, float | None]


def _window_figures(value: dict | str | None, models: Sequence[str] = ()) -> str:
    """``5h 97% · 7d 41%`` (plus configured per-model windows); ``?`` when
    unknown."""
    pcts = _window_pcts(value if isinstance(value, dict) else None, tuple(models))
    if not pcts:
        return "?"
    return " · ".join(f"{name} {pct:.0f}%" for name, pct in pcts.items())


def _threshold_gap(
    usage: dict | None,
    models: Sequence[str],
    threshold: float,
    weekly_threshold: float | None,
) -> float | None:
    """How far this account sits past its switch lines, in points: ``>= 0``
    means over (some window at or past its ``window_line``), ``-15`` means
    the closest window is 15 points short. None when usage is unknown."""
    windows = oauth.relevant_windows(usage, models)
    if not windows:
        return None
    return max(
        pct - window_line(label, threshold, weekly_threshold)
        for label, pct, _ in windows
    )


def _under_threshold_at(
    usage: dict | None,
    models: tuple[str, ...],
    threshold: float,
    weekly_threshold: float | None,
    now: float,
) -> float | None:
    """Epoch when this account is back under every switch line: ``now`` when
    it already is, else the LATEST reset among the windows at or over their
    line. None when that cannot be proven (usage unknown, or an
    over-the-line window with no future ``resets_at``)."""
    windows = oauth.relevant_windows(usage, models)
    if not windows:
        return None
    latest: float | None = None
    for label, pct, resets_at in windows:
        if pct < window_line(label, threshold, weekly_threshold):
            continue
        ts = poll_policy.parse_reset_ts(resets_at)
        if ts is None or ts <= now:
            return None
        if latest is None or ts > latest:
            latest = ts
    return now if latest is None else latest


def _record_external_switch(
    backup_dir: Path,
    *,
    now: float,
    to_number: str,
    from_number: int | str | None,
    from_usage: dict | str | None,
    models: Sequence[str] = (),
    thresholds: Thresholds | None = None,
    trigger: str = "at-limit",
) -> None:
    """Record a wrap switch in ``autoswitch_state.json`` under the engine's
    own state lock and in the engine's own shape, so a running ``cswap auto``
    counts it for its cooldown and its no-return bar like one of its own."""
    usage = from_usage if isinstance(from_usage, dict) else None
    threshold, weekly = thresholds if thresholds is not None else (None, None)
    recovery = _binding_recovery_ts(
        usage,
        tuple(models),
        now,
        threshold=threshold,
        weekly_threshold=weekly if threshold is not None else None,
        scale=threshold,
    )
    state_path = backup_dir / STATE_FILENAME
    with FileLock(backup_dir / ".autoswitch_state.lock"):
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            state = {}
        if not isinstance(state, dict):
            state = {}
        state["schemaVersion"] = STATE_SCHEMA_VERSION
        state["lastSwitchAt"] = now
        state["lastSwitchTo"] = str(to_number)
        state["lastSwitchFrom"] = from_number
        state["leftHeadroom"] = oauth.account_headroom(usage, tuple(models))
        state["leftRecoveryAt"] = None if recovery == float("inf") else recovery
        state["leftTrigger"] = trigger
        atomic_write_json(state_path, state)


def _fmt_countdown(seconds: float) -> str:
    seconds = max(0, int(seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes}m"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def _log_status(line: str) -> None:
    logging.getLogger("claude-swap").info("wrap: %s", line)


def notify_macos(message: str, *, subtitle: str) -> None:
    """Post a macOS notification.

    The text travels as script arguments, never as script source, so
    nothing in it — an account email, a line of terminal output — can run.
    """
    try:
        subprocess.run(
            [
                "osascript",
                "-e",
                "on run argv",
                "-e",
                (
                    "display notification (item 1 of argv) "
                    'with title "claude-swap" subtitle (item 2 of argv)'
                ),
                "-e",
                "end run",
                message,
                subtitle,
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=NOTIFY_TIMEOUT_S,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        pass


def _default_notifier() -> Callable[[str], None]:
    """macOS notifications, labelled with the working directory so several
    wrapped sessions can be told apart; a no-op elsewhere."""
    if sys.platform != "darwin":
        return lambda message: None
    return functools.partial(notify_macos, subtitle=os.path.basename(os.getcwd()))


class WrapSession:
    """Run claude under a PTY and recover from mid-turn rate limits.

    ``clock``/``out``/``notify`` are injectable for tests; in production they
    read wall time, append status lines to the claude-swap log, and post
    desktop notifications.
    """

    def __init__(
        self,
        switcher: ClaudeAccountSwitcher,
        claude_args: Sequence[str],
        *,
        strategy: str = "best",
        models: Sequence[str] = (),
        auto_continue: bool = True,
        claude_bin: str = "claude",
        clock: Callable[[], float] = time.time,
        out: Callable[[str], None] | None = None,
        notify: Callable[[str], None] | None = None,
        thresholds_for: Callable[[str], Thresholds] | None = None,
        hold_when_all_over: bool = False,
    ):
        self.switcher = switcher
        # ``thresholds_for(num) -> (threshold, weekly_threshold)``; the all-over-threshold
        # hold only applies when both are given (the CLI passes them from
        # settings + per-account overrides).
        self.thresholds_for = thresholds_for
        self.hold_when_all_over = hold_when_all_over and thresholds_for is not None
        self.claude_args = list(claude_args)
        self.strategy = strategy
        self.models = tuple(models)
        self.auto_continue = auto_continue
        self.claude_bin = claude_bin
        self.clock = clock
        self._out = out or _log_status
        self._notify = notify or _default_notifier()
        self._master_fd: int | None = None
        self._scan_tail = ""
        self._last_trigger = 0.0
        self._recovery_lock = threading.Lock()
        self._stop = threading.Event()

    # -- user-facing status -------------------------------------------------

    def _status(self, msg: str, *, notify: bool = False) -> None:
        """Record a status line; ``notify`` also surfaces it to the user.

        Nothing is ever written to the terminal: it belongs to claude's TUI,
        which redraws relative to the cursor and is left with ghost frames by
        any line it did not print itself.
        """
        self._out(msg)
        if notify:
            self._notify(msg)

    # -- detection ----------------------------------------------------------

    def feed_output(self, data: bytes) -> None:
        """Scan a raw output chunk; trigger recovery on a limit message."""
        text = strip_ansi(data)
        self._scan_tail = (self._scan_tail + text)[-_SCAN_WINDOW_BYTES:]
        message = find_limit_message(self._scan_tail)
        if message is None:
            return
        now = self.clock()
        if now - self._last_trigger < TRIGGER_DEBOUNCE_S:
            return
        if self._recovery_lock.locked():
            return  # a recovery is already switching/waiting
        self._last_trigger = now
        self._scan_tail = ""
        threading.Thread(target=self._recover, args=(message,), daemon=True).start()

    # -- recovery -----------------------------------------------------------

    def _recover(self, message: str) -> None:
        with self._recovery_lock:
            self._status(f'"{message}" — looking for an account with quota…')
            waited = False
            holding = False
            rechecked = False
            while not self._stop.is_set():
                snapshot = None
                if self.hold_when_all_over:
                    snapshot = self._usage_snapshot()
                    verdict = self._hold_verdict(snapshot)
                    if verdict is not None:
                        active, active_headroom, release_ts = verdict
                        if active_headroom > 0:
                            if self._settle_active_with_quota(
                                active, waited, rechecked
                            ):
                                return
                            rechecked = True
                            continue
                        if not holding:
                            when = (
                                time.strftime(
                                    "%H:%M", time.localtime(release_ts)
                                )
                                if release_ts is not None
                                else "a window resets (time unknown)"
                            )
                            self._status(
                                "all accounts are over their threshold: "
                                f"holding on Account-{active} until {when}",
                                notify=True,
                            )
                            holding = True
                        now = self.clock()
                        wait_s = (
                            release_ts - now + poll_policy.RESET_SLACK_S
                            if release_ts is not None
                            else NO_RESET_FALLBACK_S
                        )
                        self._sleep(max(wait_s, 1.0))
                        waited = True
                        continue
                    if holding and snapshot is None:
                        self._sleep(NO_RESET_FALLBACK_S)
                        continue
                    if holding:
                        holding = False
                        self._status(
                            "hold over: an account is back under its threshold"
                        )
                    if waited:
                        back = self._active_under_threshold(snapshot)
                        if back is not None:
                            self._resume(f"quota is back on Account-{back}")
                            return
                if self._try_switch_and_continue(snapshot):
                    return
                if snapshot is None:
                    snapshot = self._usage_snapshot()
                active = self._active_with_quota(snapshot)
                if active is not None:
                    if self._settle_active_with_quota(active, waited, rechecked):
                        return
                    rechecked = True
                    continue
                wait_s = self._compute_wait_s(snapshot)
                if wait_s is None:
                    wait_s = NO_RESET_FALLBACK_S
                    self._status(
                        "all accounts exhausted and no reset time is known; "
                        f"re-checking every {_fmt_countdown(wait_s)}",
                        notify=not waited,
                    )
                elif self.hold_when_all_over:
                    self._status(
                        "no account under its threshold; the first is back in "
                        f"{_fmt_countdown(wait_s)} — waiting",
                        notify=not waited,
                    )
                else:
                    self._status(
                        "all accounts exhausted; first quota returns in "
                        f"{_fmt_countdown(wait_s)} — waiting",
                        notify=not waited,
                    )
                self._sleep(wait_s)
                waited = True

    def _settle_active_with_quota(
        self, active: str, waited: bool, rechecked: bool
    ) -> bool:
        """Handle a limit hit while usage still shows quota on the active
        account; True when the recovery is over.

        After a wait that quota is the recovery: resume. Otherwise the
        reading may predate the limit (it is served from the store for up to
        the serve TTL), so refetch it once before giving up — a limit that
        still shows quota after that is one the usage data does not carry,
        or limit text quoted in the conversation.
        """
        if waited:
            self._resume(f"quota is back on Account-{active}")
            return True
        if rechecked:
            self._status(
                f"Account-{active} has quota — not switching; "
                "type 'continue' if the turn stopped",
                notify=True,
            )
            return True
        self._status(
            f"Account-{active} shows quota; re-checking in "
            f"{_fmt_countdown(RECHECK_DELAY_S)} in case that reading is stale"
        )
        self._sleep(RECHECK_DELAY_S)
        self._refresh_usage(active)
        return False

    def _sleep(self, seconds: float) -> None:
        """Sleep up to ``seconds``, capped so quota granted early (or a
        re-enabled account) is picked up on the recheck cadence."""
        self._stop.wait(min(seconds, MAX_SLEEP_S))

    def _usage_snapshot(
        self,
    ) -> tuple[dict[str, dict | str | None], str | None] | None:
        """Usage per account and the active account's number, or None when
        usage can't be read."""
        try:
            accounts_info = self.switcher._build_accounts_info()
            entries = self.switcher._collect_usage_entries(accounts_info)
        except Exception as e:  # never die waiting
            self._status(f"couldn't read usage data ({e!r}); will retry")
            return None
        active = next((str(info[0]) for info in accounts_info if info[4]), None)
        usage = {num: entry.decision_value() for num, entry in entries.items()}
        return usage, active

    def _active_with_quota(
        self, snapshot: tuple[dict[str, dict | str | None], str | None] | None
    ) -> str | None:
        """The active account's number when it provably has headroom.

        A failed switch then leaves nothing to wait for: the limit already
        rolled over, something else swapped the credentials underneath, or
        the match was limit text quoted in the conversation.
        """
        if snapshot is None:
            return None
        usage, active = snapshot
        if active is None:
            return None
        headroom = oauth.account_headroom(usage.get(active), self.models)
        if headroom is None or headroom <= 0:
            return None
        return active

    def _hold_verdict(
        self, snapshot: tuple[dict[str, dict | str | None], str | None] | None
    ) -> tuple[str, float, float | None] | None:
        """``(active, active_headroom, release_ts)`` when the all-over-
        threshold hold applies, else None.

        Applies when the active account is measured and over its thresholds,
        every measured switchable candidate is over its own, at least one was
        measured, and at least one still has headroom — with all of them at
        their hard limit there is nothing to hold back from and the
        all-exhausted wait below handles it. ``release_ts`` is the earliest
        moment any of these accounts drops back under its thresholds.
        """
        if snapshot is None or self.thresholds_for is None:
            return None
        usage, active = snapshot
        if active is None:
            return None
        active_value = usage.get(active)
        if not isinstance(active_value, dict):
            return None
        active_headroom = oauth.account_headroom(active_value, self.models)
        if active_headroom is None or not self._over(active, active_value):
            return None
        switchable = [
            n for n in self.switcher.switchable_account_numbers() if n != active
        ]
        measured = [n for n in switchable if isinstance(usage.get(n), dict)]
        verdicts = [self._over(n, usage[n]) for n in measured]
        if not verdicts or not all(v is True for v in verdicts):
            return None
        if not any(
            (oauth.account_headroom(usage[n], self.models) or 0.0) > 0
            for n in measured
        ):
            return None
        release = self._threshold_release_ts(
            {n: usage[n] for n in [active, *measured]}, self.clock()
        )
        return active, active_headroom, release

    def _over(self, num: str, value: dict | str | None) -> bool | None:
        """Some window at or over its switch line (None = unknown)."""
        if self.thresholds_for is None:
            return None
        threshold, weekly = self.thresholds_for(num)
        gap = _threshold_gap(
            value if isinstance(value, dict) else None, self.models, threshold, weekly
        )
        return None if gap is None else gap >= 0

    def _active_under_threshold(
        self, snapshot: tuple[dict[str, dict | str | None], str | None] | None
    ) -> str | None:
        """The active account's number when it is back under its thresholds."""
        if snapshot is None:
            return None
        usage, active = snapshot
        if active is None:
            return None
        return active if self._over(active, usage.get(active)) is False else None

    def _refresh_usage(self, account: str) -> None:
        """Refetch one account's usage ahead of its poll plan, so the next
        switch attempt decides on a current reading."""
        try:
            accounts_info = self.switcher._build_accounts_info()
            self.switcher._collect_usage_entries(accounts_info, fetch={account})
        except Exception as e:
            self._status(f"couldn't refresh usage data ({e!r})")

    def _compute_wait_s(
        self, snapshot: tuple[dict[str, dict | str | None], str | None] | None
    ) -> float | None:
        """Seconds until the first account's quota returns, or None."""
        if snapshot is None:
            return None
        switchable = set(self.switcher.switchable_account_numbers())
        usage = {
            num: value for num, value in snapshot[0].items() if num in switchable
        }
        if not usage:
            return None
        now = self.clock()
        ts = earliest_recovery_ts(usage, self.models, now)
        if self.hold_when_all_over:
            # With the hold on, waiting ends when some account is back under
            # its thresholds (its quota returning is a special case of that).
            release = self._threshold_release_ts(usage, now)
            if release is not None and release > now:
                ts = release if ts is None else min(ts, release)
        if ts is None:
            return None
        return ts - now + poll_policy.RESET_SLACK_S

    def _threshold_release_ts(
        self, usage: dict[str, dict | str | None], now: float
    ) -> float | None:
        """Earliest moment any of these accounts drops back under its
        thresholds (None when none can prove it)."""
        if self.thresholds_for is None:
            return None
        release: float | None = None
        for num, value in usage.items():
            if not isinstance(value, dict):
                continue
            threshold, weekly = self.thresholds_for(num)
            ts = _under_threshold_at(value, self.models, threshold, weekly, now)
            if ts is not None and (release is None or ts < release):
                release = ts
        return release

    def _under_threshold_target(
        self, snapshot: tuple[dict[str, dict | str | None], str | None] | None
    ) -> str | None:
        """With the hold on: a switchable account (not the active one) that
        is UNDER its thresholds and has headroom, or None.

        ``switch(strategy=...)`` ranks on headroom alone, which with
        different 5h/weekly lines can pick an account still over
        one of them — the move the hold exists to prevent. Among the
        eligible accounts the strategy still decides: ``next-available``
        takes the first one after the active account in rotation order,
        ``best`` the one with the most headroom (ties to rotation order).
        """
        if snapshot is None:
            return None
        usage, active = snapshot
        order = list(self.switcher.switchable_account_numbers())
        if active in order:
            at = order.index(active)
            order = order[at + 1 :] + order[:at]
        best: tuple[float, str] | None = None
        for num in order:
            if num == active or self._over(num, usage.get(num)) is not False:
                continue
            headroom = oauth.account_headroom(usage.get(num), self.models)
            if headroom is None or headroom <= 0:
                continue
            if self.strategy == "next-available":
                return num
            if best is None or headroom > best[0]:
                best = (headroom, num)
        return best[1] if best else None

    def _try_switch_and_continue(
        self,
        snapshot: tuple[dict[str, dict | str | None], str | None] | None = None,
    ) -> bool:
        """Switch to the best account with headroom; resume the turn.

        Returns True when the active account changed and ``continue`` was
        (or, with --no-auto-continue, was not) queued at the prompt. With the
        hold on, only an account under its thresholds qualifies (see
        ``_under_threshold_target``), chosen from ``snapshot``; the switch is
        recorded in ``autoswitch_state.json`` so ``cswap auto`` shares its
        cooldown.
        """
        try:
            if self.hold_when_all_over:
                target = self._under_threshold_target(snapshot)
                if target is None:
                    self._status("no switch: no account is under its threshold")
                    return False
                usage, active = snapshot
                self._status(
                    f"at-limit; from #{active} "
                    f"{_window_figures(usage.get(active), self.models)} -> "
                    f"to #{target} "
                    f"{_window_figures(usage.get(target), self.models)}"
                )
                result = self.switcher.switch_to(target, json_output=True)
            else:
                result = self.switcher.switch(
                    strategy=self.strategy, json_output=True, models=self.models
                )
        except ClaudeSwitchError as e:
            self._status(f"switch failed: {e}")
            return False
        except Exception as e:  # the wrapper must outlive errors
            self._status(f"switch error ({e!r}); will retry")
            return False
        if not result or not result.get("switched"):
            reason = (result or {}).get("reason", "no viable account")
            self._status(f"no switch: {reason}")
            return False
        to = result.get("to") or {}
        self._record_switch(result, snapshot)
        self._resume(f"switched to Account-{to.get('number')} ({to.get('email')})")
        return True

    def _record_switch(
        self,
        result: dict,
        snapshot: tuple[dict[str, dict | str | None], str | None] | None,
    ) -> None:
        """Write the switch into ``autoswitch_state.json`` (lastSwitchAt /
        lastSwitchTo / departure snapshot) so a ``cswap auto`` running
        alongside counts it for its cooldown. Best-effort: bookkeeping must
        never break the recovery."""
        backup_dir = getattr(self.switcher, "backup_dir", None)
        to_number = (result.get("to") or {}).get("number")
        if backup_dir is None or to_number is None:
            return
        from_number = (result.get("from") or {}).get("number")
        try:
            if snapshot is None:
                snapshot = self._usage_snapshot()
            usage = snapshot[0] if snapshot else {}
            _record_external_switch(
                backup_dir,
                now=self.clock(),
                to_number=str(to_number),
                from_number=from_number,
                from_usage=usage.get(str(from_number)) if from_number else None,
                models=self.models,
                thresholds=(
                    self.thresholds_for(str(from_number))
                    if self.thresholds_for is not None and from_number
                    else None
                ),
            )
        except Exception as e:
            self._status(f"couldn't record the switch for cswap auto ({e!r})")

    def _resume(self, event: str) -> None:
        """Report ``event`` and type ``continue`` at the prompt, unless
        auto-continue is off."""
        if not self.auto_continue:
            self._status(
                f"{event}; auto-continue is off — type 'continue' to resume",
                notify=True,
            )
            return
        if self._stop.wait(CONTINUE_DELAY_S):
            self._status(f"{event}; claude exited before the turn was resumed")
            return
        self._inject(b"continue\r")
        self._status(f"{event}; resumed (typed 'continue')", notify=True)

    def _inject(self, data: bytes) -> None:
        """Type into claude as if the user pressed the keys."""
        if self._master_fd is None:
            return
        try:
            os.write(self._master_fd, data)
        except OSError:
            pass  # claude exited between the switch and the injection

    # -- PTY proxy ----------------------------------------------------------

    def run(self) -> int:
        """Run claude under a PTY; return its exit code."""
        import pty

        argv = [self.claude_bin, *self.claude_args]
        pid, master = pty.fork()
        if pid == 0:
            # Child: the PTY slave is now stdin/stdout/stderr and controlling
            # terminal. Replace the process image with claude.
            try:
                os.execvpe(argv[0], argv, os.environ)
            except OSError as e:
                os.write(2, f"cswap wrap: cannot exec {argv[0]}: {e}\n".encode())
                os._exit(127)

        self._master_fd = master
        self._sync_winsize(master)
        prev_handler = signal.signal(
            signal.SIGWINCH, lambda *_: self._sync_winsize(master)
        )

        try:
            stdin_fd: int | None = sys.stdin.fileno()
        except (OSError, ValueError):
            stdin_fd = None  # redirected/pseudofile stdin (e.g. test harness)
        saved_attrs = None
        if stdin_fd is not None and os.isatty(stdin_fd):
            saved_attrs = termios.tcgetattr(stdin_fd)
            tty.setraw(stdin_fd)

        try:
            return self._proxy_loop(master, stdin_fd, pid)
        finally:
            self._stop.set()
            if saved_attrs is not None:
                termios.tcsetattr(stdin_fd, termios.TCSADRAIN, saved_attrs)
            signal.signal(signal.SIGWINCH, prev_handler)
            try:
                os.close(master)
            except OSError:
                pass
            self._master_fd = None

    def _proxy_loop(self, master: int, stdin_fd: int | None, pid: int) -> int:
        """Shuttle bytes user<->claude until claude exits; scan output."""
        while True:
            readable = [master]
            if stdin_fd is not None:
                readable.append(stdin_fd)
            try:
                ready, _, _ = select.select(readable, [], [], 1.0)
            except InterruptedError:
                ready = []
            for fd in ready:
                if fd == master:
                    try:
                        chunk = os.read(master, 65536)
                    except OSError:
                        chunk = b""  # EIO: child closed the PTY
                    if not chunk:
                        _, status = os.waitpid(pid, 0)
                        return os.waitstatus_to_exitcode(status)
                    self.feed_output(chunk)
                    self._write_stdout(chunk)
                else:
                    try:
                        chunk = os.read(stdin_fd, 65536)
                    except OSError:
                        chunk = b""
                    if not chunk:
                        stdin_fd = None  # user side closed (EOF)
                    else:
                        os.write(master, chunk)
            # Reap on timeout too, in case the PTY hung up without EIO.
            done, status = os.waitpid(pid, os.WNOHANG)
            if done == pid:
                # Drain whatever is still buffered in the PTY.
                try:
                    while True:
                        chunk = os.read(master, 65536)
                        if not chunk:
                            break
                        self.feed_output(chunk)
                        self._write_stdout(chunk)
                except OSError:
                    pass
                return os.waitstatus_to_exitcode(status)

    @staticmethod
    def _write_stdout(chunk: bytes) -> None:
        try:
            os.write(sys.stdout.fileno(), chunk)
        except (OSError, ValueError):
            sys.stdout.write(chunk.decode("utf-8", errors="replace"))
            sys.stdout.flush()

    def _sync_winsize(self, master: int) -> None:
        """Propagate the outer terminal's size into the PTY."""
        try:
            size = fcntl.ioctl(sys.stdout.fileno(), termios.TIOCGWINSZ, b"\0" * 8)
            fcntl.ioctl(master, termios.TIOCSWINSZ, size)
        except OSError:
            pass
