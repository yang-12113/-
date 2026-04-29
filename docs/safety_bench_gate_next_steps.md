# Safety-Bench Gate Next Steps

Date: 2026-04-28

## Current Status

Receiver-only shadow validation has passed. The validated scope is limited to PC shadow state packets, car-side `pc_status_bridge.py` receiving, `/tmp` file updates, CRC/sequence checks, and confirming there is no `/car_cmd_vel` publisher.

## What This Stage Is Not

- Not real vehicle following.
- Not closed-loop control.
- Not steering validation.
- Not chassis validation.
- Not permission to start the full follow stack.
- Not permission to publish `/car_cmd_vel`.

## Safety-Bench Gate Goal

The next stage is a no-motion bench gate. Its purpose is to determine whether a later, separately approved bench test can be designed. A PASS from the safety-bench validator only means the shadow state stream is clean enough for bench-design review; it never authorizes motion.

## Preconditions Before Any Motion-Before-Bench Discussion

1. Receiver-only state remains stable over a longer run.
2. Stale watchdog behavior is proven by stopping or corrupting the PC state source and observing safe inactive output.
3. CRC and sequence anomalies are rejected.
4. `/car_cmd_vel` has no publisher before bench.
5. Control-chain entry points and all publishers are fully audited.
6. There is an independent manual emergency-stop or power-cut plan.
7. The vehicle is physically safe for bench work, with wheels off-ground or on a safety stand.
8. A separate explicit confirmation is given before any control node is started.

## Disallowed Without Separate Approval

- Starting the full follow stack.
- Starting controller or arbiter processes.
- Starting the chassis launch file.
- Publishing command topics.
- Treating `active=true` as permission to move. It only means the perception state currently sees a valid target.
- Treating UDP shadow packets as a control safety certification.

## Required Evidence for the Next Gate

- Safety validator summary JSON with `result=PASS`.
- Packet count and run duration.
- CRC/sequence summary.
- Unsafe-active count.
- Stale rate.
- Command-null and shadow-action checks.
- Fresh receiver status sample and stopped-send stale sample.
- `/car_cmd_vel` no-publisher output before and after the no-motion bench validation.

