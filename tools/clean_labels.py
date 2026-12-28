"""Turn teacher outputs into labels, using the fact that a meter only counts upward.

In:  work/labels/{manifest.csv,probs.npz}   (tools/reread.py)
Out: work/labels/labels.csv

A rise faster than the household can use water is a misread. If lowering one wheel by one digit
explains it, that stretch is corrected; otherwise those captures cannot be anchors.

status: anchor   all 100-class teachers agree on all 8 digits, confidently, most 10-class teachers back
                 every wheel, and the value fits the time order
        bounded  not an anchor, but the reading falls between the anchors before and after it
        held     the meter did not move between those anchors, so their value is used
        rejected no trustworthy label
"""
import bisect, collections, csv, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import reading

MIN_CONF = 0.20   # lowest per-wheel top probability (100-class mean) accepted in an anchor
JITTER = 2        # allowed backward noise, in units of the last wheel
# Fastest plausible use, last-wheel units per day: about 2.5x this household's usual. Set per home.
MAX_PER_DAY = {"coldwater": 400, "hotwater": 200}
SLACK = 100


def decode(pos):
    """Wheel positions -> 8 digits. No slack: the teachers read tenths, so 2.9 is still a 2."""
    return [int(ch) for ch in reading.decode([int(p) for p in pos], slack=0)]


def backed(P10, pos):
    """(n, 8): more than half of the 10-class teachers back the wheel: they read the digit of the position,
    or one within 0.7 of it (a part-way wheel may be read as either digit)."""
    d = P10.argmax(-1)                                                 # n, model, wheel
    gap = (10 * d - pos[:, None] + 50) % 100 - 50
    digit = np.array([decode(p) for p in pos])[:, None]
    return ((np.abs(gap) <= 7) | (d == digit)).sum(1) * 2 > d.shape[1]


def value(d):
    return int("".join(map(str, d)))


def longest_non_decreasing(values):
    """Indices of a longest subsequence that never drops by more than JITTER."""
    tails, idx, prev = [], [], [-1] * len(values)
    for i, v in enumerate(values):
        k = bisect.bisect_right(tails, v + JITTER)
        if k == len(tails):
            tails.append(v)
            idx.append(i)
        elif v < tails[k]:
            tails[k], idx[k] = v, i
        else:
            continue
        prev[i] = idx[k - 1] if k else -1
    out, i = [], idx[-1] if idx else -1
    while i >= 0:
        out.append(i)
        i = prev[i]
    return out[::-1]


def rate_breaks(values, times, per_day):
    """Walk the anchors in time order. Returns [(start time, offset)] for stretches read too high."""
    fixes, offset, last, when = [], 0, None, None
    for v, t in zip(values, times):
        if last is not None:
            limit = SLACK + per_day * (t - when) / 86400
            if v - offset - last > limit:
                ok = [10 ** k for k in range(1, 8) if -JITTER <= v - offset - 10 ** k - last <= limit]
                if len(ok) != 1:
                    print("unexplained jump", last, "->", v - offset, "at", t)
                    continue
                offset += ok[0]
                fixes.append((t, ok[0], last))
                print("read too high by", ok[0], "from", t, ":", last, "->", v)
        last, when = v - offset, t
    return fixes


def longest_plausible(ids, read, times, per_day):
    """Longest non-decreasing chain, then drop anything that still rises too fast."""
    out = []
    for i in (ids[k] for k in longest_non_decreasing([value(read[i]) for i in ids])):
        if out and value(read[i]) - value(read[out[-1]]) > SLACK + per_day * (times[i] - times[out[-1]]) / 86400:
            continue
        out.append(i)
    return out


def main():
    rows = list(csv.DictReader(open("work/labels/manifest.csv", encoding="utf8")))
    saved = np.load("work/labels/probs.npz")
    if "probs10" not in saved:
        sys.exit("work/labels/probs.npz has no 10-class readings: run tools/reread.py again")
    P = saved["probs"].astype(np.float32)                              # n, model, wheel, class
    mean = P.mean(1)
    pos = mean.argmax(-1)
    single = [[decode(P[i, m].argmax(-1)) for m in range(P.shape[1])] for i in range(len(rows))]
    read = [decode(p) for p in pos]
    conf = mean.max(-1).min(-1)
    ok10 = backed(saved["probs10"], pos).all(1)

    status = ["rejected"] * len(rows)
    label = [None] * len(rows)
    corrected = set()
    for meter in sorted({r["meter"] for r in rows}):
        ids = sorted((i for i, r in enumerate(rows) if r["meter"] == meter and not r["error"]),
                     key=lambda i: int(rows[i]["time"]))
        cand = [i for i in ids if all(d == read[i] for d in single[i]) and ok10[i] and conf[i] >= MIN_CONF]
        when = {i: int(rows[i]["time"]) for i in ids}
        first = [cand[k] for k in longest_non_decreasing([value(read[i]) for i in cand])]
        for start, step, floor in rate_breaks([value(read[i]) for i in first], [when[i] for i in first],
                                              MAX_PER_DAY[meter]):
            end = when[first[-1]]        # the stretch ends with the last anchor read that way
            for i in ids:
                if start <= when[i] <= end and value(read[i]) - step >= floor - JITTER:
                    read[i] = [int(ch) for ch in f"{value(read[i]) - step:08d}"]
                    single[i] = [[int(ch) for ch in f"{max(value(d) - step, 0):08d}"] for d in single[i]]
                    corrected.add(i)
        anchors = longest_plausible(cand, read, when, MAX_PER_DAY[meter])
        for i in anchors:
            status[i], label[i] = "anchor", read[i]
        times = [int(rows[i]["time"]) for i in anchors]
        for i in ids:
            if label[i] is not None:
                continue
            k = bisect.bisect_left(times, int(rows[i]["time"]))
            if k == 0 or k == len(times):
                continue
            lo, hi = read[anchors[k - 1]], read[anchors[k]]
            if value(lo) - JITTER <= value(read[i]) <= value(hi) + JITTER:
                status[i], label[i] = "bounded", read[i]
            elif value(lo) == value(hi):
                status[i], label[i] = "held", lo

    with open("work/labels/labels.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["path", "meter", "batch", "time", "status", "reading", "positions", "device_value"])
        for i, r in enumerate(rows):
            digits = positions = ""
            if label[i] is not None:
                digits = "".join(map(str, label[i]))
                # keep the teachers' half-turn position when it matches the digit, else snap to the digit
                out = []
                for d, p in zip(label[i], pos[i]):
                    gap = min((p - 10 * d) % 100, (10 * d - p) % 100)
                    out.append(int(p) if gap <= 7 and i not in corrected else 10 * d)
                positions = " ".join(f"{p / 10:.1f}" for p in out)
            w.writerow([r["path"], r["meter"], r["batch"], r["time"], status[i], digits, positions,
                        r["device_value"]])

    for meter in sorted({r["meter"] for r in rows}):
        ids = [i for i, r in enumerate(rows) if r["meter"] == meter]
        c = collections.Counter(status[i] for i in ids)
        got = [i for i in ids if label[i] is not None]
        same = sum("".join(map(str, label[i])) == rows[i]["device_value"] for i in got)
        distinct = len({tuple(label[i]) for i in got})
        print(meter, len(ids), dict(c), "| distinct readings", distinct,
              "| label equals device reading", same, "of", len(got),
              "| corrected", sum(i in corrected for i in got))


if __name__ == "__main__":
    main()
