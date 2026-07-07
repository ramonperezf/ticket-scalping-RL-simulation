"""
Defender variants for the co-evolutionary loop.

RuleBasedDefender adapts its parameters round to round based on
observed metrics (see class docstring below for the priority
logic). StaticDefender is a baseline that never changes anything -
used to isolate how much of the mechanism's effectiveness actually
comes from adaptation, versus what a frozen, non-reactive defender
would achieve on its own.
"""


class RuleBasedDefender:

    def __init__(
        self,
        initial_verification_strength,
        initial_max_units_per_identity,
        capture_threshold=0.05,
        false_positive_threshold=0.05,
        verification_step=0.15,
        verification_ceiling=0.95,
        cap_floor=1,
        oscillation_window=4,
    ):
        self.verification_strength = initial_verification_strength
        self.max_units_per_identity = initial_max_units_per_identity
        self.capture_threshold = capture_threshold
        self.false_positive_threshold = false_positive_threshold
        self.verification_step = verification_step
        self.verification_ceiling = verification_ceiling
        self.cap_floor = cap_floor
        self.oscillation_window = oscillation_window

        self.history = []

    def observe_round(self, scalper_capture_rate, false_positive_rate):
        action_taken = self._decide_action(scalper_capture_rate, false_positive_rate)

        self.history.append(
            {
                "scalper_capture_rate": scalper_capture_rate,
                "false_positive_rate": false_positive_rate,
                "action_taken": action_taken,
                "verification_strength": self.verification_strength,
                "max_units_per_identity": self.max_units_per_identity,
            }
        )

        return action_taken

    def _decide_action(self, scalper_capture_rate, false_positive_rate):
        if self._is_oscillating():
            if self.max_units_per_identity > self.cap_floor:
                self._tighten_cap()
                return "escalated_to_cap_after_oscillation"

            return "oscillating_no_room_left"

        if false_positive_rate > self.false_positive_threshold:
            self._lower_verification()
            return "lowered_verification"

        if scalper_capture_rate > self.capture_threshold:
            if self.verification_strength < self.verification_ceiling:
                self._raise_verification()
                return "raised_verification"

            if self.max_units_per_identity > self.cap_floor:
                self._tighten_cap()
                return "tightened_cap"

            return "no_room_left"

        return "no_change"

    def _is_oscillating(self):
        if len(self.history) < self.oscillation_window:
            return False

        recent_actions = [entry["action_taken"] for entry in self.history[-self.oscillation_window :]]
        verification_related = [
            action for action in recent_actions
            if action in ("raised_verification", "lowered_verification")
        ]

        if len(verification_related) < self.oscillation_window:
            return False

        has_raise = "raised_verification" in verification_related
        has_lower = "lowered_verification" in verification_related

        return has_raise and has_lower

    def _raise_verification(self):
        self.verification_strength = min(
            self.verification_ceiling, self.verification_strength + self.verification_step
        )

    def _lower_verification(self):
        self.verification_strength = max(0.0, self.verification_strength - self.verification_step)

    def _tighten_cap(self):
        self.max_units_per_identity = max(self.cap_floor, self.max_units_per_identity - 1)

    def current_params(self):
        return {
            "verification_strength": self.verification_strength,
            "max_units_per_identity": self.max_units_per_identity,
        }


class StaticDefender:

    def __init__(self, initial_verification_strength, initial_max_units_per_identity):
        self.verification_strength = initial_verification_strength
        self.max_units_per_identity = initial_max_units_per_identity

        self.history = []

    def observe_round(self, scalper_capture_rate, false_positive_rate):
        action_taken = "no_change"

        self.history.append(
            {
                "scalper_capture_rate": scalper_capture_rate,
                "false_positive_rate": false_positive_rate,
                "action_taken": action_taken,
                "verification_strength": self.verification_strength,
                "max_units_per_identity": self.max_units_per_identity,
            }
        )

        return action_taken

    def current_params(self):
        return {
            "verification_strength": self.verification_strength,
            "max_units_per_identity": self.max_units_per_identity,
        }