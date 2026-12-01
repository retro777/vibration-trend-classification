import json
import os
from bisect import bisect_left, bisect_right
from math import log10
from pathlib import Path
from statistics import median

INSUFFICIENT = ("insufficient_data", None)
UNCHANGED = ("no_change", None)


def active_readings(logs):
    ordered = sorted(logs)
    gap, cut = 0.5, None
    # The floor can dominate a series with a long shutdown.
    for i in range(1, len(ordered) - 1):
        jump = ordered[i] - ordered[i - 1]
        if jump > gap and ordered[i - 1] - ordered[i // 2] < 0.8:
            gap, cut = jump, ordered[i]
    return [i for i in range(len(logs)) if cut is None or logs[i] >= cut]


def fit_rise_hinge(times, logs, candidates, noise):
    # Bound the fit cost on dense records while retaining their full time span.
    sample_stride = max(1, (len(times) + 255) // 256)
    samples = list(zip(times[::sample_stride], logs[::sample_stride]))
    cutoff = max(0.015, 1.5 * noise)

    def score(hinge):
        x = [max(0, t - hinge) for t, _ in samples]
        weights = [1.0] * len(samples)
        for _ in range(3):
            count = sum(weights)
            mean_x = sum(w * a for w, a in zip(weights, x)) / count
            mean_y = sum(w * y for w, (_, y) in zip(weights, samples)) / count
            variance = sum(w * (a - mean_x) ** 2 for w, a in zip(weights, x))
            if variance == 0:
                return float("inf"), float("inf")
            slope = sum(w * (a - mean_x) * (y - mean_y)
                        for w, a, (_, y) in zip(weights, x, samples)) / variance
            if slope <= 0:
                return float("inf"), float("inf")
            residuals = [abs(y - mean_y - slope * (a - mean_x))
                         for a, (_, y) in zip(x, samples)]
            weights = [cutoff / max(cutoff, r) for r in residuals]
        loss = sum(r * r if r <= cutoff else cutoff * (2 * r - cutoff)
                   for r in residuals)
        return loss, median(residuals)

    lo, hi = 0, len(candidates) - 1
    while lo <= hi:
        stride = max(1, (hi - lo) // 32)
        points = range(lo, hi, stride)
        (_, error), best = min((score(candidates[i]), i) for i in (*points, hi))
        if stride == 1:
            # Keep the local estimate when a single hinge poorly describes the rise.
            if error <= cutoff:
                return candidates[best]
            break
        lo, hi = max(lo, best - stride), min(hi, best + stride)
    return None


def classify(times, values):
    logs = [log10(value) for value in values]
    active = active_readings(logs)
    full = [times[i] for i in active]
    if len(full) < 15 or full[-1] - full[0] < 14:
        return INSUFFICIENT

    y = [logs[i] for i in active]
    differences = [b - a for a, b in zip(y, y[1:])]
    noise = median(map(abs, differences))
    glitch = max(0.20, 5 * noise)
    clean = []
    for i, value in enumerate(y):
        if 0 < i < len(y) - 1:
            left, right = y[i - 1], y[i + 1]
            if value > max(left, right) + glitch or value < min(left, right) - glitch:
                continue
        elif len(y) >= 3:
            neighbors = y[1:3] if i == 0 else y[-3:-1]
            if abs(value - median(neighbors)) > glitch and abs(neighbors[1] - neighbors[0]) < glitch / 2:
                continue
        clean.append(i)

    t = [full[i] for i in clean]
    y = [y[i] for i in clean]
    n = len(t)
    if n < 8:
        return UNCHANGED

    differences = [b - a for a, b in zip(y, y[1:])]
    center = median(differences)
    noise = median(abs(d - center) for d in differences)
    threshold = max(0.058, 3.0 * noise)
    cadence = median(b - a for a, b in zip(t, t[1:]))
    window = max(4, min(24, n // 12))
    restart = [
        i > 0 and (
            active[clean[i]] - active[clean[i - 1]] > clean[i] - clean[i - 1]
            or t[i] - t[i - 1] > max(5, 5 * cadence)
        )
        for i in range(n)
    ]

    def onset(i):
        j = clean[i]
        return (full[j - 1] + full[j]) / 2

    def before_valid(i):
        j = clean[i]
        return j >= 6 and full[j - 1] - full[0] >= 10

    def confirmed(i, end):
        return clean[end - 1] - clean[i] >= 6 and t[end - 1] - t[i] >= 14

    # A terminal burst is tested separately so it cannot dominate the trend fit.
    tail = None
    for i in range(max(6, n - 5), n - 1):
        if not before_valid(i) or any(restart[i:]):
            continue
        baseline = median(y[max(0, i - 3 * window):i])
        previous = sorted(y[:i])
        if min(y[i:]) > max(baseline + threshold, previous[int(0.85 * (i - 1))] + threshold / 2):
            tail = i
            break

    end = tail if tail is not None else n
    candidates = []
    if end > window:
        final = median(y[end - window:end])
        # Local medians locate abrupt departures, including pulses that occupy
        # only a small fraction of the post-onset record.
        for i in range(3, end - 2):
            if not before_valid(i):
                continue
            left = median(y[max(0, i - window):i])
            right = median(y[i:min(end, i + window)])
            jump = right - left
            if jump >= threshold:
                candidates.append((jump, i, left, right))

        def strength(candidate):
            jump, i, _, _ = candidate
            return jump, y[i] - y[i - 1], -i

        for jump, i, left, right in sorted(candidates, key=strength, reverse=True):
            if not confirmed(i, end):
                continue
            if right - final > max(threshold / 2, 0.43 * jump) and final - left < 0.57 * jump:
                if any(restart[max(1, i - 2):min(end, i + 3)]):
                    continue
                if i + 2 < end and t[i + 2] - t[i] < 0.25:
                    high = bisect_left(t, t[i] + 0.25, i, end)
                    if high == end or y[high] < left + jump / 2:
                        continue
                # Avoid mistaking a short excursion inside a longer rise for a pulse.
                if i + window < end and t[i + window - 1] < t[end - 2]:
                    return "spike_recovery", onset(i)

        # Compare the final plateau to the earlier record. A moving median
        # estimates when the baseline crosses the middle of the total gain.
        initial = median(y[:max(window, end // 4)])
        gain = final - initial
        if gain >= threshold:
            half = initial + gain / 2
            middle = next((i for i in range(window, end - window + 1)
                           if median(y[i:i + window]) >= half), end - window)
            near = [item for item in candidates if abs(item[1] - middle) <= window]
            strongest = max(near, key=strength, default=(0, middle, initial, final))
            jump, split, _, _ = strongest
            if jump < 0.55 * gain:
                split = middle

            # Compare separated post-transition windows on the time axis.
            elapsed = t[end - 1] - t[split]
            late = bisect_left(t, t[split] + 0.65 * elapsed, split, end)
            middle_left = bisect_left(t, t[split] + 0.23 * elapsed, split, end)
            middle_right = bisect_right(t, t[split] + 0.50 * elapsed, middle_left, end)
            earlier = median(y[middle_left:middle_right] or y[split:late] or [y[split]])
            later = median(y[late:end])
            rising = later - earlier > max(0.025, 2 * noise, 0.085 * gain)
            for stage_gain, i, left, right in candidates:
                if stage_gain < 0.18 * gain:
                    continue
                if i >= split + window and left >= initial + threshold and final >= right - threshold / 2:
                    rising = True
                    break
                if (i + 2 * window <= split and right >= initial + threshold
                        and final >= right + threshold and left <= initial + threshold / 2
                        and median(y[i + window:i + 2 * window]) >= right - threshold / 2):
                    rising, split = True, i
                    break
            abrupt = y[split] - y[split - 1] > max(2 * noise, 0.40 * gain)
            if not abrupt:
                # Backtrack from the transition until the smoothed level
                # first separates from the preceding baseline.
                transition_middle = split
                support = max(3, window // 2)
                departure = max(0.022, 1.5 * noise, 0.13 * gain)
                for i in range(split, support - 1, -1):
                    if median(y[i - support:i]) <= initial + departure:
                        split = i
                        break
                if rising and transition_middle - split >= 2 * support:
                    halfway = (split + transition_middle) // 2
                    a, b = median(y[split:halfway]), median(y[halfway:transition_middle])
                    ta = median(t[split:halfway])
                    tb = median(t[halfway:transition_middle])
                    if b - a > max(0.015, 2 * noise):
                        hinge = ta - (a - initial) * (tb - ta) / (b - a)
                        estimate = min(split, bisect_left(t, hinge))
                        if before_valid(estimate):
                            split = estimate
            if before_valid(split) and confirmed(split, end):
                if rising and not abrupt:
                    hinges = [onset(i) for i in range(1, transition_middle + 1)
                              if before_valid(i) and confirmed(i, end)]
                    hinge = fit_rise_hinge(t[:end], y[:end], hinges, noise)
                    if hinge is not None:
                        return "sustained_rise", hinge
                return ("sustained_rise" if rising else "step_stable"), onset(split)

    if tail is not None and full[-1] - onset(tail) < 7:
        return INSUFFICIENT
    for jump, i, _, right in candidates:
        remaining = end - i
        ambiguous = remaining == 6 or 7 <= t[end - 1] - t[i] < 14
        if ambiguous and abs(final - right) < jump / 2:
            if right >= initial + threshold and not any(restart[max(1, i - window):i + 1]):
                return INSUFFICIENT
    return UNCHANGED


def main():
    inputs = Path(os.environ.get("MAKEFUN_INPUT_DIR", "/input"))
    outputs = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    outputs.mkdir(parents=True, exist_ok=True)
    for path in inputs.glob("*.in"):
        if not path.is_file():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        label, onset_time = classify(data["timestamps"], data["values"])
        result = {"label": label, "onset_time": onset_time}
        (outputs / (path.stem + ".out")).write_text(json.dumps(result) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
