"""Wheel positions to digits, and the rule for a right Kaggle reading. Standard library only."""
import math, os


# A slot holds no wheel only when the model is this sure of it. Taking the likeliest class instead
# dropped faint or part-way last wheels: the blank won with far less than certainty. Chosen on the
# Kaggle development photos (0.9 and 0.99 score alike there).
BLANK_SURE = 0.9


def decode(pos, slack=1):
    """Wheel positions of one reading (0-99, tenths of a digit) -> digit string.

    A wheel is part-way only while every wheel after it is a 9 turning over with the last one, so
    the carry starts at the last wheel. A lower wheel read as 9.9 on its own carries nothing.

    The last wheel is rounded down, except within `slack` tenths of the next digit: whole-digit
    labels train a peak at exactly 3.0, and 2.9 is then a small miss, not a 2.
    """
    if not pos:
        return ""
    d = [0] * len(pos)
    last = pos[-1] + slack
    d[-1] = last // 10 % 10
    carry = 0.0 if last >= 100 else max(pos[-1] / 10 - 9, 0.0)     # past 9.9 the turn is complete
    for i in range(len(pos) - 2, -1, -1):
        d[i] = math.floor(pos[i] / 10 - carry + 0.5) % 10
        if d[i] != 9:
            carry = 0.0
    return "".join(map(str, d))


def digit(tenths):
    """The whole digit a wheel position counts as, by the labels_10.txt rule of digit_recognizer:
    from .7 of the way it is the next digit. Takes a number or an array."""
    return (tenths + 3) // 10 % 10


def kaggle_digits(value):
    """Digits the photo must show: 5 black wheels, then the decimals given. 35.580999999999996 is 35.581."""
    whole, _, frac = str(round(float(value), 3)).partition(".")
    return whole.zfill(5) + ("" if frac == "0" else frac)


def nearest(pos):
    """Reading for Kaggle only: its values give the digit nearest to a part-way last wheel (6.5 is 7).

    The own captures round down, so this must not be used for them.
    """
    return decode(pos, slack=5)


def right(pred, value):
    """Every digit the Kaggle value gives must be read, leading zeros included; extra wheels are ignored.

    pred comes from nearest(), not decode()."""
    return pred.startswith(kaggle_digits(value))


def bad_outlines():
    """Kaggle photos whose outline is not on the counter (seen by eye). Leave them out where the outline cuts."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kaggle_bad_outlines.txt")
    with open(path, encoding="utf8") as h:
        return set(h.read().split())
