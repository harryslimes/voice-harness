"""Conversation history kept by a bridge so it matches what actually happened.

Rules shared by every bridge that sends history to its agent:
  - a turn enters history only when its reply finishes, or is interrupted;
  - a cancelled turn (continuation) leaves no trace; its text is re-sent
    merged with what the user said next;
  - an interrupted reply is recorded as only the part the user heard,
    marked as cut off.
"""

from __future__ import annotations

from dataclasses import dataclass

INTERRUPTED_MARK = "[interrupted by the user here]"


@dataclass
class Turn:
    turn_id: int
    user: str
    reply: str = ""
    heard: str | None = None  # set when the user cut the reply off


class ConversationHistory:
    def __init__(self, max_turns: int = 30):
        self.max_turns = max_turns
        self._done: list[Turn] = []
        self._pending: dict[int, Turn] = {}

    def begin(self, turn_id: int, user: str) -> Turn:
        turn = Turn(turn_id, user)
        self._pending[turn_id] = turn
        return turn

    def pending(self, turn_id: int) -> Turn | None:
        return self._pending.get(turn_id)

    def find(self, turn_id: int) -> Turn | None:
        return self._pending.get(turn_id) or next((t for t in self._done if t.turn_id == turn_id), None)

    def commit(self, turn: Turn) -> None:
        self._pending.pop(turn.turn_id, None)
        if turn not in self._done:
            self._done.append(turn)
        del self._done[: -self.max_turns]

    def cancel(self, turn_id: int) -> None:
        self._pending.pop(turn_id, None)

    def interrupted(self, turn_id: int, heard: str) -> Turn | None:
        turn = self.find(turn_id)
        if turn is not None:
            turn.heard = heard
            self.commit(turn)
        return turn

    def messages(self) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = []
        for t in self._done:
            msgs.append({"role": "user", "content": t.user})
            if t.heard is not None:
                msgs.append({"role": "assistant", "content": f"{t.heard or '(nothing)'} {INTERRUPTED_MARK}"})
            elif t.reply:
                msgs.append({"role": "assistant", "content": t.reply})
        return msgs
