"""Bounded Hand2 feedback jitter policy; no DDS or robot commands on import."""
import math


class FeedbackPolicy:
    arm_timeout = .05
    hand_warning = .25
    hand_timeout = 1.
    hand_period = .01  # Native BrainCo controller default is 100 Hz.

    def __init__(self):
        self.stale = {side: False for side in ('left', 'right')}
        self.last_hand_write = None
        self.hand_writes = 0

    def inspect(self, now, arm_stamp, hand_stamps, *, hands_enabled=True):
        stamps = {'arm': arm_stamp}
        if hands_enabled:
            stamps.update(hand_stamps)
        ages = {key: now - stamp for key, stamp in stamps.items()}
        for key, age in ages.items():
            if not math.isfinite(age) or age < -.01:
                raise RuntimeError(f'invalid {key} feedback timestamp: age={age}')
            limit = self.arm_timeout if key == 'arm' else self.hand_timeout
            if age > limit:
                raise RuntimeError(f'DDS feedback watchdog: {key} age={age:.6f}s > {limit:.3f}s')
        events = []
        if hands_enabled:
            for side in hand_stamps:
                stale = ages[side] > self.hand_warning
                if stale != self.stale[side]:
                    events.append(dict(kind='warning' if stale else 'feedback_recovered', side=side,
                                       age_s=ages[side], message='hand feedback delayed; holding last sent target'
                                       if stale else 'hand feedback recovered'))
                self.stale[side] = stale
        return ages, events

    def hand_target(self, requested, last_sent):
        target = requested.copy()
        for j, side in enumerate(self.stale):
            if self.stale[side]:
                target[j*6:j*6+6] = last_sent[j*6:j*6+6]
        return target

    def hand_due(self, now):
        return self.last_hand_write is None or now - self.last_hand_write >= self.hand_period

    def hand_written(self, now):
        self.last_hand_write = now
        self.hand_writes += 1
