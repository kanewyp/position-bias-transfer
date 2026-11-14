import pytest

from posbias.core import ORDERS, Content, Order, Slot, build_messages, to_content, to_slot


@pytest.mark.parametrize(
    ("slot", "order", "content"),
    [
        (Slot.FIRST, Order.XY, Content.X),
        (Slot.SECOND, Order.XY, Content.Y),
        (Slot.FIRST, Order.YX, Content.Y),
        (Slot.SECOND, Order.YX, Content.X),
        (Slot.TIE, Order.XY, Content.TIE),
        (Slot.INVALID, Order.YX, Content.INVALID),
    ],
)
def test_to_content_table(slot, order, content):
    assert to_content(slot, order) is content


@pytest.mark.parametrize("content", [Content.X, Content.Y, Content.TIE])
@pytest.mark.parametrize("order", ORDERS)
def test_round_trip(content, order):
    assert to_content(to_slot(content, order), order) is content


def test_accepts_plain_strings():
    assert to_slot("X", "YX") is Slot.SECOND


def test_prompt_puts_answers_in_the_right_slots():
    xy = build_messages("Q?", "ans-x", "ans-y", "XY")[1]["content"]
    yx = build_messages("Q?", "ans-x", "ans-y", "YX")[1]["content"]
    assert xy.index("ans-x") < xy.index("ans-y")
    assert yx.index("ans-y") < yx.index("ans-x")
    assert xy.replace("ans-x", "@").replace("ans-y", "ans-x").replace("@", "ans-y") == yx
