"""
Test the foot pedal wired to a UR3e digital input, read over RTDE.

The pedal is wired to Configurable Input 4 (CI4) on the UR3e controller. In RTDE the controller's digital
inputs are one bit field: bits 0-7 = standard inputs DI0-DI7, bits 8-15 = configurable inputs CI0-CI7,
bits 16-17 = tool inputs TI0-TI1. So CI4 is bit 12.

The script assumes the pedal is RELEASED when it starts, takes that level as "idle", and treats the opposite
level as "pressed" (so it works with normally-open or normally-closed pedals). It prints every press and
release with timing, debounces the pedal (a change only counts once it has been
stable for --debounce-ms, default 80 ms), and reports any OTHER input that changes, which also shows if
the pedal is on a different input than expected.

Usage:
    python test_pedal.py                      # watch CI4 for 30 s, pass if the pedal is pressed at least once
    python test_pedal.py --input CI4 --seconds 60
    python test_pedal.py --discover           # press the pedal: reports which input(s) change
    python test_pedal.py --expect 3           # pass only if pressed at least 3 times
    python test_pedal.py --expect 0           # just monitor, never fails on presses
    python test_pedal.py --debounce-ms 120    # ignore changes shorter than 120 ms (default 80)

Exit code: 0 = connected and the expectation was met, 1 = failed.
Read-only: nothing is written to the robot and no gripper is moved.
"""

import argparse
import sys
import time

import rtde_receive

from pedal import N_INPUTS, bit_name, parse_input

def main() -> int:
    parser = argparse.ArgumentParser(description="Test the foot pedal on a UR3e digital input over RTDE")
    parser.add_argument("--ip", default="192.168.0.111", help="UR3e IP")
    parser.add_argument("--input", type=parse_input, default=parse_input("CI4"), help="pedal input (default CI4)")
    parser.add_argument("--seconds", type=float, default=30.0, help="how long to watch")
    parser.add_argument("--expect", type=int, default=1, help="presses needed to pass (0 = monitor only)")
    parser.add_argument("--discover", action="store_true", help="report any input that changes (pedal input unknown)")
    parser.add_argument("--debounce-ms", type=float, default=80.0, help="pedal must be stable this long (default 80)")
    parser.add_argument("--hz", type=float, default=200.0, help="polling rate")
    args = parser.parse_args()

    bit = args.input
    print(f"Connecting to UR3e at {args.ip}...")
    try:
        rtde_r = rtde_receive.RTDEReceiveInterface(args.ip)
    except Exception as e:
        print(f"FAILED to connect over RTDE: {e}")
        return 1
    print("RTDEReceiveInterface connected OK")

    initial = rtde_r.getActualDigitalInputBits()
    print(f"Digital inputs at start: {initial:#07x}  (bit 17..0 = {initial:018b})")
    active = [bit_name(b) for b in range(N_INPUTS) if initial >> b & 1]
    print(f"Inputs currently HIGH: {', '.join(active) if active else 'none'}")

    if args.discover:
        print("\nDISCOVER mode: make sure the pedal is released, then press and release it a few times.\n")
    else:
        idle = initial >> bit & 1
        print(f"\nWatching {bit_name(bit)} (RTDE bit {bit}). Idle level assumed = {idle} (pedal released now); "
              f"pressed = {1 - idle}. Debounce: {args.debounce_ms:.0f} ms.")
        print(f"Press and release the pedal. Running for {args.seconds:g} s (Ctrl-C to stop early).\n")

    t0 = time.time()
    prev = initial
    presses = 0
    durations: list[float] = []
    raw_edges = 0  # every raw change of the pedal input
    accepted_edges = 0  # changes that stayed stable for the debounce time
    changed_bits: dict[int, int] = {}  # other inputs (raw) -> number of changes
    debounce = args.debounce_ms / 1000.0
    dt = 1.0 / args.hz
    # debounced state of the pedal input
    state = initial >> bit & 1  # accepted level
    cand, cand_since = state, t0  # level currently being timed, and when it first appeared
    pressed_at = None

    def stamp(t: float) -> str:
        return f"[{t - t0:7.3f}s]"

    try:
        while time.time() - t0 < args.seconds:
            now = time.time()
            bits = rtde_r.getActualDigitalInputBits()

            # all other inputs (and every input in --discover mode): report raw changes
            diff = bits ^ prev
            for b in range(N_INPUTS):
                if diff >> b & 1 and (args.discover or b != bit):
                    changed_bits[b] = changed_bits.get(b, 0) + 1
                    tag = "" if args.discover else "other input "
                    print(f"{stamp(now)} {tag}{bit_name(b)} (bit {b}) -> {bits >> b & 1}")
            prev = bits

            # the pedal input: a change counts only after it has been stable for the debounce time
            if not args.discover:
                raw = bits >> bit & 1
                if raw != cand:
                    cand, cand_since = raw, now
                    raw_edges += 1
                if cand != state and now - cand_since >= debounce:
                    state = cand
                    accepted_edges += 1
                    if state != idle:
                        pressed_at = cand_since
                        presses += 1
                        print(f"{stamp(cand_since)} {bit_name(bit)} PRESSED   (press #{presses})")
                    elif pressed_at is not None:
                        durations.append(cand_since - pressed_at)
                        print(f"{stamp(cand_since)} {bit_name(bit)} released  (held {durations[-1] * 1000:.0f} ms)")
                        pressed_at = None
            time.sleep(dt)
    except KeyboardInterrupt:
        print("\nStopped early.")
    finally:
        rtde_r.disconnect()

    # ── summary ──────────────────────────────────────────────────────────────
    print("\n" + "─" * 50)
    ok = True
    if args.discover:
        if changed_bits:
            names = ", ".join(f"{bit_name(b)} (bit {b}, {n} changes)" for b, n in sorted(changed_bits.items()))
            print(f"Inputs that changed: {names}")
            print("If the pedal is the only thing you touched, that is its input. Re-run with --input <name>.")
        else:
            print("No input changed. Check the wiring, that the pedal was pressed, and the controller I/O tab.")
            ok = False
    else:
        print(f"Presses detected on {bit_name(bit)}: {presses}")
        if durations:
            print(f"Press length: min {min(durations) * 1000:.0f} ms, mean {sum(durations) / len(durations) * 1000:.0f} ms, "
                  f"max {max(durations) * 1000:.0f} ms")
        ignored = raw_edges - accepted_edges
        print(f"Debounce {args.debounce_ms:.0f} ms: {accepted_edges} change(s) accepted, {ignored} ignored (bounce/glitch)")
        others = {b: n for b, n in changed_bits.items() if b != bit}
        if others:
            print("Other inputs that changed: " + ", ".join(f"{bit_name(b)} ({n}x)" for b, n in sorted(others.items())))
            print(f"  -> if {bit_name(bit)} never moved but one of these did, the pedal is on that input.")
        if state != idle:
            print("Note: the pedal was still pressed when the test ended.")
        ok = presses >= args.expect
        if args.expect:
            print(f"Expected at least {args.expect} press(es): {'OK' if ok else 'NOT MET'}")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
