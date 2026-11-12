import threading
import time

import pytest

from hwclone.plotter.machine import MachineConfig
from hwclone.plotter.sender import (
    ALARM_CODES,
    ERROR_CODES,
    GrblAlarm,
    GrblError,
    GrblSender,
    GrblStatus,
)

BANNER = b"\r\nGrbl 1.1h ['$' for help]\r\n"


class FakeGrbl:
    """Serial-like GRBL emulator with a 128-byte RX buffer.

    Each call to readline/in_waiting lets GRBL 'execute' one buffered line (unless held), which
    frees its bytes and queues the response. Realtime bytes are handled immediately.
    """

    def __init__(self, rx_size=128, errors=None, alarm_on=None, no_banner=False, latency=8):
        self.latency = latency  # polls needed before GRBL finishes one line
        self._tick = 0
        self.rx_size = rx_size
        self.pending: list[bytes] = []  # complete lines in the RX buffer
        self.partial = b""
        self.out: list[bytes] = []
        self.written: list[bytes] = []
        self.realtime: list[bytes] = []
        self.lines: list[str] = []
        self.max_in_flight = 0
        self.overflow = False
        self.hold = False
        self.errors = errors or {}  # line text -> error code
        self.alarm_on = alarm_on
        self.state = "Idle"
        self.resets = 0
        if not no_banner:
            self.out.append(BANNER)

    # -- serial API
    def write(self, data: bytes):
        self.written.append(bytes(data))
        for b in data:
            c = bytes([b])
            if c in (b"?", b"!", b"~", b"\x18"):
                self._realtime(c)
            else:
                self.partial += c
                if c == b"\n":
                    if self.partial.strip():  # GRBL silently drops blank lines
                        self.pending.append(self.partial)
                    self.partial = b""
        used = sum(len(x) for x in self.pending) + len(self.partial)
        self.max_in_flight = max(self.max_in_flight, used)
        if used > self.rx_size:
            self.overflow = True
        return len(data)

    def flush(self):
        pass

    @property
    def in_waiting(self):
        self._advance()
        return sum(len(x) for x in self.out)

    def readline(self):
        self._advance()
        return self.out.pop(0) if self.out else b""

    def read(self, n=1):
        return self.readline()

    def reset_input_buffer(self):
        self.out.clear()

    # -- emulation
    def _realtime(self, c):
        self.realtime.append(c)
        if c == b"?":
            st = self.state
            self.out.append(f"<{st}|MPos:1.000,2.000,0.000|FS:500,0>\r\n".encode())
        elif c == b"!":
            self.hold = True
            self.state = "Hold:0"
        elif c == b"~":
            self.hold = False
            self.state = "Idle"
        elif c == b"\x18":
            self.pending.clear()
            self.partial = b""
            self.hold = False
            self.resets += 1
            self.out.append(BANNER)

    def _advance(self):
        if self.hold or not self.pending or self.state == "Alarm":
            return
        self._tick += 1
        if self._tick < self.latency:
            return
        self._tick = 0
        raw = self.pending.pop(0)
        text = raw.decode().strip()
        self.lines.append(text)
        if self.alarm_on and text == self.alarm_on:
            self.state = "Alarm"
            self.out.append(b"ALARM:1\r\n")
            self.pending.clear()
            return
        if text in self.errors:
            self.out.append(f"error:{self.errors[text]}\r\n".encode())
        else:
            self.out.append(b"ok\r\n")


def lines(n, width=20):
    return [f"G1 X{i % 200}.{i % 10} Y{(i * 7) % 300}.5 F1500" + " " * 0 for i in range(n)]


def make(fake, **kw):
    kw.setdefault("poll_interval_s", 0.01)
    return GrblSender(fake, **kw)


def test_wake_and_banner():
    f = FakeGrbl()
    s = make(f)
    assert s.wake().startswith("Grbl 1.1h")
    assert f.written[0] == b"\r\n\r\n"


def test_wake_soft_reset_fallback():
    f = FakeGrbl(no_banner=True)
    s = make(f, wake_timeout_s=0.1)
    assert s.wake().startswith("Grbl")
    assert f.resets == 1


def test_never_exceeds_rx_buffer_and_all_sent():
    f = FakeGrbl()
    s = make(f)
    s.wake()
    ls = lines(300)
    res = s.stream(ls)
    assert res.lines_sent == 300 and f.lines == ls
    assert not f.overflow
    assert f.max_in_flight <= 128
    assert res.max_in_flight <= 127
    assert f.max_in_flight > 60  # actually pipelined, not stop-and-wait


def test_comments_and_blank_lines_stripped():
    f = FakeGrbl()
    s = make(f)
    res = s.stream("; hi\nG21 (units)\n\nG90 ; abs\n")
    assert f.lines == ["G21", "G90"] and res.lines_sent == 2


def test_progress_callback():
    f = FakeGrbl()
    s = make(f)
    seen = []
    s.stream(lines(20), progress=lambda a, b, c: seen.append((a, b, c)))
    assert seen[-1] == (20, 20, 20)
    assert all(a >= b for a, b, _ in seen)


def test_error_raises_with_meaning():
    f = FakeGrbl(errors={"G1 X5 F100": 20})
    s = make(f)
    with pytest.raises(GrblError) as e:
        s.stream(["G21", "G1 X5 F100", "G90"])
    assert e.value.code == 20 and "Unsupported" in str(e.value) and "G1 X5 F100" in str(e.value)


def test_continue_on_error():
    f = FakeGrbl(errors={"G1 X5 F100": 20})
    s = make(f, continue_on_error=True)
    res = s.stream(["G21", "G1 X5 F100", "G90"])
    assert res.lines_sent == 3 and len(res.errors) == 1 and "error:20" in res.errors[0]
    assert f.lines[-1] == "G90"


def test_alarm_stops_stream():
    f = FakeGrbl(alarm_on="G1 X3 F100")
    s = make(f)
    with pytest.raises(GrblAlarm) as e:
        s.stream(["G21", "G1 X3 F100"] + ["G90"] * 50)
    assert e.value.code == 1 and "Hard limit" in str(e.value)
    assert f.lines.count("G90") < 50


def test_status_parse():
    st = GrblStatus.parse("<Run|MPos:1.000,2.500,-0.100|Bf:15,120|FS:1500,0|WCO:0,0,0>")
    assert st.state == "Run" and st.mpos == (1.0, 2.5, -0.1) and st.feed == 1500
    assert st.buffer == (15, 120)
    assert GrblStatus.parse("<Idle>").state == "Idle"
    f = FakeGrbl()
    s = make(f)
    s.wake()
    assert s.status().state == "Idle" and s.status().mpos == (1.0, 2.0, 0.0)
    assert f.realtime[-1] == b"?"


def test_pause_resume_bytes():
    f = FakeGrbl()
    s = make(f)
    s.pause()
    s.resume()
    assert f.realtime == [b"!", b"~"]


def test_abort_during_stream():
    f = FakeGrbl()
    s = make(f)
    s.wake()

    def cb(sent, acked, total):
        if sent == 10:
            s.abort()

    res = s.stream(lines(100), progress=cb)
    assert res.aborted and res.lines_sent < 100
    assert b"\x18" in f.realtime and f.resets >= 1


def test_pause_blocks_then_resume_completes():
    f = FakeGrbl()
    s = make(f, response_timeout_s=10)
    s.wake()
    s.pause()
    done = {}
    t = threading.Thread(target=lambda: done.setdefault("r", s.stream(lines(80))))
    t.start()
    time.sleep(0.1)
    assert t.is_alive()  # held: buffer filled, no acks
    assert f.max_in_flight <= 128
    s.resume()
    t.join(5)
    assert not t.is_alive() and done["r"].lines_sent == 80


def test_unlock_and_home():
    f = FakeGrbl()
    s = make(f)
    s.wake()
    s.unlock()
    s.home()
    assert f.lines == ["$X", "$H"]


def test_dry_run_validates_and_estimates():
    s = GrblSender(None, dry_run=True, machine=MachineConfig().validate())
    ok = "M3 S100\nG0 X10 Y10\nM3 S400\nG1 X110 Y10 F1000\nM3 S100\nM2\n"
    r = s.stream(ok)
    assert r.dry_run and r.ok and r.est_time_s > 5
    bad = s.stream("M3 S400\nG0 X10\nM3 S100\n")
    assert not bad.ok
    with pytest.raises(RuntimeError):
        s.pause()


def test_requires_port():
    with pytest.raises(ValueError):
        GrblSender(None)


def test_code_tables():
    assert ERROR_CODES[20].startswith("Unsupported") and set(range(1, 10)) <= set(ALARM_CODES)
