"""GRBL 1.1 streaming sender (character-counting protocol).

Single-threaded stream loop: ``stream()`` writes lines while the number of bytes GRBL has not yet
acknowledged stays below the RX buffer (128 bytes; we keep one byte spare -> 127, as GRBL itself
does), polls ``?`` periodically and pops the oldest in-flight line on every ``ok``/``error:n``.
``pause()/resume()/abort()`` write realtime bytes and may be called from other threads or from the
progress callback.
"""

from __future__ import annotations

import contextlib
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

from .machine import MachineConfig, default_machine
from .sim import simulate, strip_comments

ERROR_CODES: dict[int, str] = {
    1: "Expected command letter",
    2: "Bad number format",
    3: "Invalid $ system command",
    4: "Negative value for an expected positive value",
    5: "Homing cycle not enabled via settings",
    6: "Minimum step pulse time must be greater than 3 usec",
    7: "EEPROM read failed; defaults restored",
    8: "$ command cannot be used unless Grbl is idle",
    9: "G-code locked out during alarm or jog state",
    10: "Soft limits cannot be enabled without homing also enabled",
    11: "Max characters per line exceeded",
    12: "$ setting value exceeds the maximum step rate supported",
    13: "Safety door detected as opened",
    14: "Build info or startup line exceeded EEPROM line length limit",
    15: "Jog target exceeds machine travel",
    16: "Jog command with no '=' or containing prohibited g-code",
    17: "Laser mode requires PWM output",
    20: "Unsupported or invalid g-code command found in block",
    21: "More than one g-code command from same modal group in block",
    22: "Feed rate has not yet been set or is undefined",
    23: "G-code command in block requires an integer value",
    24: "Two g-code commands that both require XYZ axis words in block",
    25: "A g-code word was repeated in the block",
    26: "Command requires XYZ axis words but none were detected",
    27: "N line number value not within valid range",
    28: "Command is missing required P or L value words",
    29: "Only work coordinate systems G54-G59 are supported",
    30: "G53 requires an active G0 or G1 motion mode",
    31: "Unused axis words in block while G80 is active",
    32: "Arc commanded but no axis words in the selected plane",
    33: "Motion command has an invalid target",
    34: "Arc radius definition had a mathematical error",
    35: "Arc offset definition is missing the IJK offset word",
    36: "Unused, leftover g-code words in block",
    37: "G43.1 offset applied to an axis other than the configured one",
    38: "Tool number greater than max supported value",
}

ALARM_CODES: dict[int, str] = {
    1: "Hard limit triggered; position likely lost, re-home recommended",
    2: "G-code motion target exceeds machine travel (soft limit); position retained",
    3: "Reset while in motion; position cannot be guaranteed, re-home recommended",
    4: "Probe fail: probe not in expected initial state",
    5: "Probe fail: probe did not contact the workpiece",
    6: "Homing fail: reset during active homing cycle",
    7: "Homing fail: safety door opened during homing",
    8: "Homing fail: cycle failed to clear limit switch when pulling off",
    9: "Homing fail: could not find limit switch within search distance",
}


class GrblError(RuntimeError):
    def __init__(self, code: int, line: str | None = None):
        self.code = code
        self.line = line
        self.meaning = ERROR_CODES.get(code, "unknown error")
        super().__init__(f"error:{code} ({self.meaning})" + (f" on line {line!r}" if line else ""))


class GrblAlarm(RuntimeError):
    def __init__(self, code: int):
        self.code = code
        self.meaning = ALARM_CODES.get(code, "unknown alarm")
        super().__init__(f"ALARM:{code} ({self.meaning})")


class GrblTimeout(TimeoutError):
    pass


class GrblAborted(RuntimeError):
    pass


@dataclass
class GrblStatus:
    state: str
    mpos: tuple[float, float, float] | None = None
    wpos: tuple[float, float, float] | None = None
    feed: float | None = None
    spindle: float | None = None
    buffer: tuple[int, int] | None = None  # (planner blocks free, rx bytes free)
    raw: str = ""

    @classmethod
    def parse(cls, line: str) -> GrblStatus:
        m = re.match(r"^<([^|>]+)(?:\|([^>]*))?>", line.strip())
        if not m:
            raise ValueError(f"not a status report: {line!r}")
        st = cls(state=m.group(1), raw=line.strip())
        for field_ in (m.group(2) or "").split("|"):
            if ":" not in field_:
                continue
            k, v = field_.split(":", 1)
            nums = [float(x) for x in v.split(",") if x.strip()]
            if k == "MPos" and len(nums) >= 3:
                st.mpos = (nums[0], nums[1], nums[2])
            elif k == "WPos" and len(nums) >= 3:
                st.wpos = (nums[0], nums[1], nums[2])
            elif k == "FS" and len(nums) >= 2:
                st.feed, st.spindle = nums[0], nums[1]
            elif k == "F" and nums:
                st.feed = nums[0]
            elif k == "Bf" and len(nums) >= 2:
                st.buffer = (int(nums[0]), int(nums[1]))
        return st


@dataclass
class StreamResult:
    lines_sent: int = 0
    bytes_sent: int = 0
    max_in_flight: int = 0
    est_time_s: float = 0.0
    errors: list[str] = field(default_factory=list)  # validation (dry run) or ignored GRBL errors
    dry_run: bool = False
    aborted: bool = False

    @property
    def ok(self) -> bool:
        return not self.errors


ProgressCb = Callable[[int, int, int], None]  # (lines sent, lines acked, total lines)


class GrblSender:
    def __init__(
        self,
        port: Any = None,
        baud: int = 115200,
        rx_buffer_size: int = 128,
        *,
        dry_run: bool = False,
        continue_on_error: bool = False,
        machine: MachineConfig | None = None,
        poll_interval_s: float = 0.25,
        response_timeout_s: float = 30.0,
        wake_timeout_s: float = 3.0,
        progress: ProgressCb | None = None,
    ):
        self.rx_limit = rx_buffer_size - 1
        self.dry_run = dry_run
        self.continue_on_error = continue_on_error
        self.machine = machine or default_machine()
        self.poll_interval_s = poll_interval_s
        self.response_timeout_s = response_timeout_s
        self.wake_timeout_s = wake_timeout_s
        self.progress = progress
        self.last_status: GrblStatus | None = None
        self._inflight: deque[tuple[int, str]] = deque()
        self._abort = threading.Event()
        self._acked = 0
        self._errors: list[str] = []
        self._wlock = threading.Lock()
        self.ser: Any = None
        if not dry_run:
            if port is None:
                raise ValueError("port required unless dry_run=True")
            if isinstance(port, str):
                import serial

                self.ser = serial.Serial(port, baud, timeout=0.05, write_timeout=2)
            else:
                self.ser = port

    # ----------------------------------------------------------------- low level
    def _write(self, data: bytes) -> None:
        with self._wlock:
            self.ser.write(data)
            flush = getattr(self.ser, "flush", None)
            if flush:
                flush()

    def _readline(self) -> str | None:
        if getattr(self.ser, "in_waiting", 1) == 0:
            time.sleep(0.0005)
            return None
        raw = self.ser.readline()
        if not raw:
            return None
        return raw.decode("ascii", errors="replace").strip()

    def close(self) -> None:
        if self.ser is not None and hasattr(self.ser, "close"):
            self.ser.close()

    def __enter__(self) -> GrblSender:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def wake(self) -> str:
        """Wake GRBL: send blank lines, wait for the banner, flush. Returns the banner."""
        self._require_port()
        self._write(b"\r\n\r\n")
        banner = self._wait_banner(self.wake_timeout_s)
        if banner is None:  # no banner: ask for it with a soft reset
            self._write(b"\x18")
            banner = self._wait_banner(self.wake_timeout_s)
        if banner is None:
            raise GrblTimeout("no 'Grbl' banner received; check port, baud rate and board")
        while self._readline() is not None:  # flush leftovers
            pass
        if hasattr(self.ser, "reset_input_buffer"):
            self.ser.reset_input_buffer()
        self._inflight.clear()
        return banner

    def _wait_banner(self, timeout: float) -> str | None:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            ln = self._readline()
            if ln and ln.startswith("Grbl"):
                return ln
        return None

    def _require_port(self) -> None:
        if self.ser is None:
            raise RuntimeError("no serial port (dry_run sender)")

    # ----------------------------------------------------------------- realtime
    def pause(self) -> None:
        self._require_port()
        self._write(b"!")

    def resume(self) -> None:
        self._require_port()
        self._write(b"~")

    def abort(self) -> None:
        """Soft reset (0x18); the stream loop stops. Re-home afterwards (position may be lost)."""
        self._abort.set()
        if self.ser is not None:
            self._write(b"\x18")

    # ----------------------------------------------------------------- responses
    def _handle(self, ln: str) -> None:
        if ln == "ok" or ln.startswith("error:"):
            sent = self._inflight.popleft() if self._inflight else (0, "")
            self._acked += 1
            if ln.startswith("error:"):
                code = int(re.sub(r"\D", "", ln.split(":", 1)[1]) or 0)
                err = GrblError(code, sent[1])
                if not self.continue_on_error:
                    raise err
                self._errors.append(str(err))
        elif ln.startswith("ALARM:"):
            raise GrblAlarm(int(re.sub(r"\D", "", ln.split(":", 1)[1]) or 0))
        elif ln.startswith("<"):
            with contextlib.suppress(ValueError):
                self.last_status = GrblStatus.parse(ln)

    def status(self, timeout: float = 1.0) -> GrblStatus:
        """Query ``?`` and return the parsed report (not while streaming in another thread)."""
        self._require_port()
        self._write(b"?")
        self.last_status = None
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            ln = self._readline()
            if ln:
                self._handle(ln)
                if self.last_status is not None:
                    return self.last_status
        raise GrblTimeout("no status report")

    def command(self, line: str, timeout: float | None = None) -> list[str]:
        """Send one line while idle (not streaming) and wait for ok. Returns the response lines."""
        self._require_port()
        data = (line.strip() + "\n").encode()
        self._write(data)
        out: list[str] = []
        end = time.monotonic() + (timeout or self.response_timeout_s)
        while time.monotonic() < end:
            ln = self._readline()
            if not ln:
                continue
            if ln == "ok":
                return out
            if ln.startswith("error:"):
                raise GrblError(int(re.sub(r"\D", "", ln.split(":", 1)[1]) or 0), line)
            if ln.startswith("ALARM:"):
                raise GrblAlarm(int(re.sub(r"\D", "", ln.split(":", 1)[1]) or 0))
            out.append(ln)
        raise GrblTimeout(f"no response to {line!r}")

    def unlock(self) -> list[str]:
        return self.command("$X")

    def home(self, timeout: float = 120.0) -> list[str]:
        return self.command("$H", timeout=timeout)

    # ----------------------------------------------------------------- streaming
    @staticmethod
    def clean_lines(gcode: str | Iterable[str]) -> list[str]:
        src = gcode.splitlines() if isinstance(gcode, str) else list(gcode)
        out = []
        for ln in src:
            c = strip_comments(ln)
            if c:
                out.append(c)
        return out

    def _wait_ack(self, deadline_s: float | None = None) -> None:
        """Block until at least one in-flight line is acknowledged."""
        n0 = self._acked
        start = last_poll = time.monotonic()
        while self._acked == n0:
            if self._abort.is_set():
                raise GrblAborted("aborted")
            ln = self._readline()
            if ln:
                self._handle(ln)
                continue
            now = time.monotonic()
            if now - last_poll >= self.poll_interval_s:
                self._write(b"?")
                last_poll = now
            if now - start > (deadline_s or self.response_timeout_s):
                raise GrblTimeout("timed out waiting for ok from GRBL")

    def stream(
        self, gcode: str | Iterable[str], progress: ProgressCb | None = None
    ) -> StreamResult:
        """Stream G-code. In dry-run mode validate with the simulator instead of sending."""
        lines = self.clean_lines(gcode)
        cb = progress or self.progress
        res = StreamResult(dry_run=self.dry_run)
        if self.dry_run:
            sim = simulate("\n".join(lines), self.machine)
            res.lines_sent = len(lines)
            res.bytes_sent = sum(len(ln) + 1 for ln in lines)
            res.est_time_s = sim.est_time_s
            res.errors = sim.errors + [w for w in sim.warnings if "G1 without feed" in w]
            if cb:
                cb(len(lines), len(lines), len(lines))
            return res
        self._require_port()
        for ln in lines:
            if len(ln) + 1 > self.rx_limit:
                raise ValueError(f"line too long for GRBL RX buffer ({len(ln) + 1} bytes): {ln!r}")
        self._abort.clear()
        self._inflight.clear()
        self._acked = 0
        self._errors = []
        last_poll = time.monotonic()
        try:
            for ln in lines:
                data = (ln + "\n").encode("ascii")
                while sum(n for n, _ in self._inflight) + len(data) > self.rx_limit:
                    self._wait_ack()
                if self._abort.is_set():
                    raise GrblAborted("aborted")
                self._write(data)
                self._inflight.append((len(data), ln))
                res.lines_sent += 1
                res.bytes_sent += len(data)
                res.max_in_flight = max(res.max_in_flight, sum(n for n, _ in self._inflight))
                # drain whatever has arrived without blocking
                while (r := self._readline()) is not None:
                    self._handle(r)
                if time.monotonic() - last_poll >= self.poll_interval_s:
                    self._write(b"?")
                    last_poll = time.monotonic()
                if cb:
                    cb(res.lines_sent, self._acked, len(lines))
            while self._inflight:
                self._wait_ack()
                if cb:
                    cb(res.lines_sent, self._acked, len(lines))
        except GrblAborted:
            res.aborted = True
        res.errors = list(self._errors)
        return res

    def wait_idle(self, timeout: float = 600.0) -> GrblStatus:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            st = self.status()
            if st.state == "Idle":
                return st
            time.sleep(0.05)
        raise GrblTimeout("machine did not become idle")
