"""
Foot pedal on a UR controller digital input, read over RTDE, with software debounce.

RTDE exposes the controller's digital inputs as one bit field: bits 0-7 = standard inputs DI0-DI7,
bits 8-15 = configurable inputs CI0-CI7, bits 16-17 = tool inputs TI0-TI1 (so CI4 is bit 12).
"""

import argparse
import re
import time
from typing import Callable

N_INPUTS = 18


def bit_name(bit: int) -> str:
    if bit < 8:
        return f"DI{bit}"
    if bit < 16:
        return f"CI{bit - 8}"
    return f"TI{bit - 16}"


def parse_input(text: str) -> int:
    """'CI4' / 'DI2' / 'TI0' / a raw bit number (0-17) -> bit index."""
    m = re.fullmatch(r"(di|ci|ti)(\d+)", text.strip().lower())
    if m:
        base = {"di": 0, "ci": 8, "ti": 16}[m.group(1)]
        limit = {"di": 8, "ci": 8, "ti": 2}[m.group(1)]
        n = int(m.group(2))
        if n >= limit:
            raise argparse.ArgumentTypeError(f"{text}: {m.group(1).upper()} only has inputs 0-{limit - 1}")
        return base + n
    if text.isdigit() and int(text) < N_INPUTS:
        return int(text)
    raise argparse.ArgumentTypeError(f"{text!r}: use CI4 / DI2 / TI0 or a bit number 0-{N_INPUTS - 1}")


class DebouncedPedal:
    """Debounced press/release events for one digital input.

    The level read when the object is created is taken as "released" (idle), so it works with normally-open
    and normally-closed pedals: keep the pedal released while starting. A change only counts once the
    input has been stable for `debounce_s`.
    """

    def __init__(self, read_bits: Callable[[], int], bit: int, debounce_s: float = 0.08):
        self._read_bits = read_bits
        self.bit = bit
        self.debounce_s = debounce_s
        self.idle = read_bits() >> bit & 1
        self._state = self.idle  # accepted (debounced) level
        self._cand = self.idle  # level currently being timed
        self._cand_since = time.time()

    @property
    def pressed(self) -> bool:
        return self._state != self.idle

    def update(self) -> str | None:
        """Poll once. Returns "pressed" / "released" on a debounced edge, otherwise None."""
        now = time.time()
        raw = self._read_bits() >> self.bit & 1
        if raw != self._cand:
            self._cand, self._cand_since = raw, now
        if self._cand != self._state and now - self._cand_since >= self.debounce_s:
            self._state = self._cand
            return "pressed" if self.pressed else "released"
        return None


def gripper_target(mode: str, event: str | None, current: float) -> float | None:
    """Gripper command (0 = open, 1 = closed) for a pedal event, or None for no change.

    toggle: each press flips open <-> closed. hold: closed while the pedal is pressed, open when released.
    """
    if event is None:
        return None
    if mode == "hold":
        return 1.0 if event == "pressed" else 0.0
    if mode == "toggle":
        return (0.0 if current > 0.5 else 1.0) if event == "pressed" else None
    raise ValueError(f"unknown pedal mode {mode!r}")
