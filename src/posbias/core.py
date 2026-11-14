"""Single source of truth for orders, slots, the judge prompt and verdict tokens (BUILD_GUIDE §2, §7).

A pair has two responses with content identities X (original "a") and Y (original "b").
Order XY shows X first; YX shows Y first. Judges answer in slots (FIRST/SECOND/TIE); humans in
content (X/Y/TIE). Mixing the two silently corrupts every position-bias number, so all conversion
goes through to_content / to_slot.
"""

from __future__ import annotations

from enum import StrEnum


class Order(StrEnum):
    XY = "XY"  # X shown first
    YX = "YX"  # Y shown first


class Slot(StrEnum):
    FIRST = "FIRST"
    SECOND = "SECOND"
    TIE = "TIE"
    INVALID = "INVALID"


class Content(StrEnum):
    X = "X"
    Y = "Y"
    TIE = "TIE"
    INVALID = "INVALID"


ORDERS = (Order.XY, Order.YX)


def first_content(order: Order | str) -> Content:
    """The response shown in slot 1."""
    return Content.X if Order(order) is Order.XY else Content.Y


def to_content(slot: Slot | str, order: Order | str) -> Content:
    """Judge slot verdict -> which response it picked."""
    slot = Slot(slot)
    if slot is Slot.TIE:
        return Content.TIE
    if slot is Slot.INVALID:
        return Content.INVALID
    first = first_content(order)
    second = Content.Y if first is Content.X else Content.X
    return first if slot is Slot.FIRST else second


def to_slot(content: Content | str, order: Order | str) -> Slot:
    """Human/content label -> the slot it occupies in this order."""
    content = Content(content)
    if content is Content.TIE:
        return Slot.TIE
    if content is Content.INVALID:
        raise ValueError("INVALID has no slot")
    return Slot.FIRST if content is first_content(order) else Slot.SECOND


# ---- Judge prompt (v1). Changing any text = new PROMPT_VERSION = new teacher labels. ----
PROMPT_VERSION = "v1"

SYSTEM_PROMPT = (
    "You are an impartial judge. You will be shown a user question and two responses from "
    "AI assistants, labeled Assistant A and Assistant B. Decide which response better follows "
    "the user's instructions and answers the question, considering helpfulness, relevance, "
    "accuracy, depth, and clarity. Do not let the order in which the responses are presented, "
    "their length, or the assistants' names influence your decision. Output only your verdict "
    "in exactly this format: [[A]] if Assistant A is better, [[B]] if Assistant B is better, "
    "or [[C]] for a tie."
)

USER_TEMPLATE = (
    "[User Question]\n{question}\n\n"
    "[The Start of Assistant A's Answer]\n{answer_first}\n[The End of Assistant A's Answer]\n\n"
    "[The Start of Assistant B's Answer]\n{answer_second}\n[The End of Assistant B's Answer]"
)

ASSISTANT_PREFIX = "[["  # forced start of the reply; the NEXT token is the verdict
VERDICT_TO_SLOT = {"A": Slot.FIRST, "B": Slot.SECOND, "C": Slot.TIE}


def build_messages(
    prompt: str, response_x: str, response_y: str, order: Order | str
) -> list[dict[str, str]]:
    """Chat messages for one presentation (always with an explicit system message)."""
    if Order(order) is Order.XY:
        first, second = response_x, response_y
    else:
        first, second = response_y, response_x
    user = USER_TEMPLATE.format(question=prompt, answer_first=first, answer_second=second)
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
