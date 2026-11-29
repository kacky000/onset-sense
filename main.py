"""Vibration trend classifier: one JSON series in, a label and an onset time out.

Steps: drop the low floor readings of inactive periods, drop isolated glitches and restart transients, apply the
insufficient-data rules, then compare a smoothed series with its early baseline to find a departure and say whether
it recovers (spike), settles (step) or keeps climbing (rise).
"""
import json
import math
import os
import statistics as st

FLOOR_ABS = 0.2
FLOOR_GAP = math.log(2.5)


def active_cut(values):
    """The value below which a reading is an inactive floor reading, or None.

    A two-cluster split of the log values (Otsu): the low cluster is a floor when it sits near zero amplitude and
    well apart from the rest.
    """
    s = sorted(max(v, 1e-12) for v in values)
    logs = [math.log(v) for v in s]
    n = len(s)
    total = sum(logs)
    best, best_i, run = -1.0, None, 0.0
    for i in range(1, n - 3):
        run += logs[i - 1]
        m1 = run / i
        m2 = (total - run) / (n - i)
        score = i * (n - i) * (m2 - m1) ** 2
        if score > best:
            best, best_i = score, i
    if best_i is None:
        return None
    low, high = s[:best_i], s[best_i:]
    low_med, high_med = st.median(low), st.median(high)
    if high_med / low_med < 2.5:
        return None
    if low_med > FLOOR_ABS and low_med > 0.02 * high_med:
        return None
    return math.sqrt(max(low) * min(high)) if min(high) > max(low) else (max(low) + min(high)) / 2


def noise_of(y):
    """A robust standard deviation of the reading-to-reading noise in log units."""
    if len(y) < 3:
        return 0.05
    d = [abs(y[i + 1] - y[i]) for i in range(len(y) - 1)]
    return max(st.median(d) * 1.4826 / math.sqrt(2), 0.01)


def drop_glitches(t, y, sigma):
    """Removes a reading that sits far from both its left and its right neighbours."""
    keep = []
    n = len(y)
    lim = max(math.log(1.8), 5 * sigma)
    for i in range(n):
        left = y[max(0, i - 3):i]
        right = y[i + 1:i + 4]
        if len(left) >= 2 and len(right) >= 2:
            dl = y[i] - st.median(left)
            dr = y[i] - st.median(right)
            if abs(dl) > lim and abs(dr) > lim and dl * dr > 0:
                continue
        elif len(left) >= 2 or len(right) >= 2:
            ref = left if len(left) >= 2 else right
            if abs(y[i] - st.median(ref)) > 1.5 * lim:
                continue
        keep.append(i)
    return [t[i] for i in keep], [y[i] for i in keep]


def drop_restarts(t, y, restarts, sigma):
    """Drops a decaying burst just after a restart: readings within 3 days that sit above what follows."""
    later_of = {}
    for r in restarts:
        later = [v for x, v in zip(t, y) if r + 3 < x <= r + 12]
        later_of[r] = st.median(later) if len(later) >= 3 else None
    out_t, out_y = [], []
    ri = -1
    for i in range(len(t)):
        while ri + 1 < len(restarts) and restarts[ri + 1] <= t[i]:
            ri += 1
        if ri >= 0 and t[i] - restarts[ri] <= 3:
            ref = later_of[restarts[ri]]
            if ref is not None and y[i] - ref > max(4 * sigma, math.log(1.25)):
                continue
        out_t.append(t[i])
        out_y.append(y[i])
    return out_t, out_y


def smooth(y, w):
    h = w // 2
    return [st.median(y[max(0, i - h):i + h + 1]) for i in range(len(y))]


def result(label, onset=None):
    return {"label": label, "onset_time": None if onset is None else round(float(onset), 4)}


def classify(times, values):
    cut = active_cut(values)
    act = [(a, b) for a, b in zip(times, values) if cut is None or b >= cut]
    full_t = [a for a, _ in act]
    if len(act) < 15 or full_t[-1] - full_t[0] < 14:
        return result("insufficient_data")
    restarts = []
    prev = None
    for a, b in zip(times, values):
        active = cut is None or b >= cut
        if active and (prev is None or not prev[1] or a - prev[0] > 2):
            restarts.append(a)
        prev = (a, active)
    restarts = restarts[1:]
    t = full_t
    y = [math.log(b) for _, b in act]
    sigma = noise_of(y)
    t, y = drop_glitches(t, y, sigma)
    t, y = drop_restarts(t, y, restarts, sigma)
    if len(y) < 15:
        return result("insufficient_data")
    t, y = thin(t, y)
    return judge(t, y, full_t, noise_of(y))


def thin(t, y, most=3000):
    """A long series as the medians of runs of consecutive readings, at most `most` of them."""
    if len(y) <= most:
        return t, y
    step = -(-len(y) // most)
    out_t, out_y = [], []
    for i in range(0, len(y), step):
        out_t.append(t[i])
        out_y.append(st.median(y[i:i + step]))
    return out_t, out_y


def baseline(t, y):
    """The early level: the median of the first fifth of the readings, at least 6 and 10 days' worth."""
    k = max(6, min(len(y) // 5, 40))
    while k < len(y) and t[k - 1] - t[0] < 10:
        k += 1
    return st.median(y[:k])


def onset_index(s, b, thr, peak_i):
    """The first index of the run that leads to the peak: walk back from the peak while above the threshold."""
    i = peak_i
    while i > 0 and s[i - 1] - b > thr:
        i -= 1
    return i


def judge(t, y, full_t, sigma):
    n = len(y)
    w = max(5, min(15, n // 12 * 2 + 1))
    s = smooth(y, w)
    b = baseline(t, y)
    thr = max(math.log(1.07), 2.2 * sigma / math.sqrt(w) + 0.02)
    peak_i = max(range(n), key=lambda i: s[i])
    m = s[peak_i] - b
    if m < 1.5 * thr:
        return result("no_change")
    # The elevated run that holds the peak, walked back to where it began.
    first_hi = peak_i
    while first_hi > 0 and s[first_hi - 1] >= b + max(thr, 0.4 * m):
        first_hi -= 1
    # The level just before the departure is the baseline the change is measured from.
    pre = [y[i] for i in range(max(0, first_hi - 20), first_hi)]
    if len(pre) >= 6:
        b = st.median(pre)
        m = s[peak_i] - b
        if m < 1.5 * thr:
            return result("no_change")
    s5 = smooth(y, 5)
    k = onset_index(s5, b, max(thr * 0.6, 0.25 * m), first_hi)
    post_t, post_y = t[k:], y[k:]
    tail = post_y[-max(4, len(post_y) // 6):]
    end = st.median(tail) - b
    if len(post_y) <= 5 and post_t[-1] - post_t[0] < 7:
        return result("insufficient_data")
    if k < 6 or post_t[-1] - post_t[0] < 7:
        return result("no_change")
    if end < 0.55 * m:
        elevated = [i for i in range(k, n) if s[i] - b > 0.5 * m]
        if len(elevated) >= 3 and t[elevated[-1]] - t[elevated[0]] >= 1:
            return result("spike_recovery", t[k])
        return result("no_change")
    label = rise_or_step(post_t, post_y, m, sigma)
    if label == "sustained_rise":
        return result(label, t[hinge_onset(t, y, k)])
    return result(label, t[step_onset(t, y, s5, k, thr)])


def step_onset(t, y, s5, k, thr):
    """The start of a step: the best two-level split near the departure, walked back over a ramp."""
    n = len(y)
    lo, hi = max(6, k - 30), min(n - 3, k + 30)
    pre = [0.0]
    for v in y:
        pre.append(pre[-1] + v)
    best, j = None, k
    for i in range(lo, hi + 1):
        a, c = i - max(0, i - 25), min(n, i + 25) - i
        m1 = (pre[i] - pre[i - a]) / a
        m2 = (pre[i + c] - pre[i]) / c
        score = (m2 - m1) * math.sqrt(a * c / (a + c))
        if best is None or score > best:
            best, j = score, i
    b = st.median(y[max(0, j - 20):j])
    top = st.median(y[j:min(n, j + 20)])
    lim = b + max(thr * 0.6, 0.4 * (top - b))
    while j > 1 and s5[j - 1] > lim:
        j -= 1
    return j


def hinge_onset(t, y, k):
    """The knee of a flat-then-linear fit of the square-rooted amplitudes, searched around the departure."""
    n = len(y)
    y = [math.exp(v / 2) for v in y]
    sy = sum(y)
    # Suffix sums of 1, t, t*t, y and t*y, so each knee's least-squares fit costs O(1).
    cnt, st_, stt, sty_, ssy = [0] * (n + 1), [0.0] * (n + 1), [0.0] * (n + 1), [0.0] * (n + 1), [0.0] * (n + 1)
    for i in range(n - 1, -1, -1):
        cnt[i] = cnt[i + 1] + 1
        st_[i] = st_[i + 1] + t[i]
        stt[i] = stt[i + 1] + t[i] * t[i]
        ssy[i] = ssy[i + 1] + y[i]
        sty_[i] = sty_[i + 1] + t[i] * y[i]
    best, best_i = None, k
    for i in range(max(6, k - 60), min(n - 4, k + 20)):
        tau = t[i]
        s1 = st_[i] - tau * cnt[i]
        s2 = stt[i] - 2 * tau * st_[i] + tau * tau * cnt[i]
        sxy = sty_[i] - tau * ssy[i]
        sxx = s2 - s1 * s1 / n
        if sxx <= 1e-12:
            continue
        cxy = sxy - s1 * sy / n
        gain = cxy * cxy / sxx
        if best is None or gain > best:
            best, best_i = gain, i
    return best_i


def rise_or_step(pt, py, m, sigma):
    """sustained_rise when the last third of the post-onset period still sits above the middle third."""
    span = pt[-1] - pt[0]
    a = pt[0] + span / 3
    c = pt[0] + 2 * span / 3
    mid = [v for x, v in zip(pt, py) if a <= x < c]
    last = [v for x, v in zip(pt, py) if x >= c]
    if len(mid) < 2 or len(last) < 2:
        return "step_stable"
    gain = st.median(last) - st.median(mid)
    if gain > max(0.15 * m, 3 * sigma / math.sqrt(min(len(mid), len(last)))):
        return "sustained_rise"
    return "step_stable"


def main():
    src = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    dst = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    for name in sorted(os.listdir(src)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(src, name), encoding="utf-8") as fh:
            data = json.loads(fh.readline())
        try:
            out = classify(data["timestamps"], data["values"])
        except Exception:
            out = result("no_change")
        with open(os.path.join(dst, name[:-3] + ".out"), "w", encoding="utf-8") as fh:
            fh.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
