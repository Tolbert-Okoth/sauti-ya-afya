"""Breathing rate from chest recordings: a cross-check beside the health worker's own count.

What it does: each chest-spot recording is band-passed (250-1500 Hz, where breath noise is strongest), turned
into a log-energy envelope at 25 Hz, cleaned, and autocorrelated. The curves of all spots of one child are
averaged and the breathing period is the strongest repeat between 0.75 s and 6 s (10-80 breaths a minute),
preferring half that period when its peak is nearly as strong (one breath, not two, per period).

Where it comes from: the research run on SPRSound (Dec 15 2026; settings chosen on training children, checked
on validation, test touched once). On 100 held-out visits of children 2-59 months with all four chest spots it
caught fast breathing in 11 of 13 children with 92% specificity; with all recorded spots 12 of 13. With one
10-15 s spot it caught only 6 of 13, so a rate is only given from at least two spots and 20 s of audio.

Limits (shown to the health worker): about 1 visit in 5 reads at half or double the true rate (two sounds per
breath, or one breath missed); untested on phone recordings, on Kenyan children and against a real 60-second
count (the reference was the spacing of breaths marked on SPRSound recordings); no infants under 2 months were
tested; rates above 80 a minute cannot be measured.

The audio rate never changes the IMCI classification: the health worker's count is the one IMCI uses. When the
two fall on different sides of the IMCI cut-off for the child's age, the result asks for a full-minute recount.

numpy only (no scipy at serving time). The band-pass reproduces the magnitude response of the research code's
4th-order Butterworth applied forwards and backwards (scipy sosfiltfilt) in the frequency domain.
"""
import numpy as np

import audio_pipeline as ap
import imci

ENV_FS = 25                  # envelope sample rate (Hz)
BAND_HZ = (250.0, 1500.0)    # chosen on SPRSound training children
BUTTER_ORDER = 4
SMOOTH_S = 0.1               # moving-average window for the energy envelope
EDGE_S = 0.25                # envelope edges dropped before the autocorrelation
CLIP_MAD = 3.0
MIN_LAG_S, MAX_LAG_S = 0.75, 6.0    # 80 down to 10 breaths a minute
HALF_PEAK_RATIO = 0.6        # prefer the half period when its peak is >= 0.6 x the best peak

# When a rate is given. One spot (10-15 s) caught 6 of 13 fast-breathing children on SPRSound test, two caught 10.
MIN_SPOTS = 2
MIN_SECONDS = 20.0
# Confidence: "medium" needs all four spots and a clear repeat. The rule was fixed on SPRSound validation visits
# (see benchmarks/breathing_rate.json); below MIN_STRENGTH there is no clear rhythm and no rate is given.
MEDIUM_SPOTS = 4
MEDIUM_STRENGTH = 0.3
MIN_STRENGTH = 0.05

LIMITS = ("A rough check from the recordings, not a count. About 1 child in 5 reads at half or double the real rate. "
          "It needs at least two spots (all four is best), cannot measure above 80 a minute, and has not yet been "
          "tested on phone recordings, Kenyan children or babies under 2 months. Your own one-minute count is the "
          "one IMCI uses.")


def _bandpass_power(freqs, fs):
    """|H|^2 of a digital Butterworth band-pass (bilinear, pre-warped), i.e. the response of filtfilt."""
    warp = lambda f: 2 * fs * np.tan(np.pi * np.clip(f, 0, fs / 2 * 0.999999) / fs)
    lo, hi = warp(BAND_HZ[0]), warp(BAND_HZ[1])
    w = warp(freqs)
    w0sq, bw = lo * hi, hi - lo
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(w > 0, (w ** 2 - w0sq) / (w * bw), np.inf)
    return 1.0 / (1.0 + x ** (2 * BUTTER_ORDER))


def envelope(y, fs=ap.SAMPLE_RATE):
    """Log-energy envelope (25 Hz) of the breath band of one recording."""
    y = np.asarray(y, np.float64)
    n = len(y)
    if n < fs:
        return np.zeros(0)
    nfft = 1 << int(np.ceil(np.log2(n + fs)))      # >= 1 s of zero padding limits wrap-around
    spec = np.fft.rfft(y, nfft) * _bandpass_power(np.fft.rfftfreq(nfft, 1 / fs), fs)
    x = np.fft.irfft(spec, nfft)[:n]
    k = int(SMOOTH_S * fs)
    m = np.convolve(x ** 2, np.ones(k) / k, mode="same")[:: fs // ENV_FS]
    return np.log(m + 1e-12)


def _clean(e):
    k = int(EDGE_S * ENV_FS)
    x = np.asarray(e, float)[k:len(e) - k]
    if len(x) < 3 * ENV_FS:
        return None
    x = x - x.mean()
    med = np.median(x)
    mad = 1.4826 * np.median(np.abs(x - med)) + 1e-9
    x = np.clip(x, med - CLIP_MAD * mad, med + CLIP_MAD * mad)
    return x - x.mean()


def _pooled_acf(envs):
    """Autocorrelation of each cleaned envelope (unit variance), pooled over spots by overlap."""
    maxlag = int(MAX_LAG_S * ENV_FS)
    num, den = np.zeros(maxlag + 1), np.zeros(maxlag + 1)
    for e in envs:
        x = _clean(e)
        if x is None:
            continue
        n = len(x)
        L = min(maxlag, n - 1) + 1
        f = np.fft.rfft(x, 2 * n)
        a = np.fft.irfft(f * np.conj(f))[:L]
        v = a[0] / n
        if v <= 0:
            continue
        num[:L] += a / v
        den[:L] += n - np.arange(L)
    r = np.full(maxlag + 1, np.nan)
    ok = den > 2 * ENV_FS            # at least 2 s of overlap at that lag
    r[ok] = num[ok] / den[ok]
    return r


def _peaks(s):
    """Indices of local maxima (as scipy.signal.find_peaks, plateaus at their middle)."""
    out, i, n = [], 1, len(s)
    while i < n - 1:
        if s[i - 1] < s[i]:
            j = i
            while j + 1 < n and s[j + 1] == s[i]:
                j += 1
            if j + 1 < n and s[j + 1] < s[i]:
                out.append((i + j) // 2)
            i = j + 1
        else:
            i += 1
    return np.array(out, int)


def estimate(envs):
    """(breaths per minute, rhythm strength) from the envelopes of one child's spots, or (nan, nan)."""
    r = _pooled_acf(envs)
    lo, hi = int(MIN_LAG_S * ENV_FS), int(MAX_LAG_S * ENV_FS)
    seg = r[lo:hi + 1]
    good = ~np.isnan(seg)
    if good.sum() < 5:
        return np.nan, np.nan
    s = np.where(good, seg, -np.inf)
    pk = _peaks(s)
    pk = pk[np.isfinite(s[pk])] if len(pk) else pk
    if not len(pk):
        return np.nan, np.nan
    best = pk[np.argmax(s[pk])]
    while True:      # prefer the shorter period when a peak near half the lag is nearly as strong
        lag = best + lo
        half = [p for p in pk if abs((p + lo) - lag / 2) <= max(1, 0.15 * lag / 2)]
        if not half:
            break
        h = max(half, key=lambda p: s[p])
        if s[h] >= HALF_PEAK_RATIO * s[best]:
            best = h
        else:
            break
    lag = best + lo
    i = float(lag)
    if 0 < lag < len(r) - 1 and np.all(np.isfinite(r[lag - 1:lag + 2])):     # sub-sample lag
        a, b, c = r[lag - 1], r[lag], r[lag + 1]
        den = a - 2 * b + c
        i += float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den != 0 else 0.0
    return 60.0 * ENV_FS / i, float(r[lag])


def confidence(n_spots, strength):
    return "medium" if n_spots >= MEDIUM_SPOTS and strength >= MEDIUM_STRENGTH else "low"


def assess(audio_rate, age_months, breaths_per_minute):
    """Compare the audio rate with the hand count at the IMCI cut-off. Returns (audio_fast, agrees, recount, advice)."""
    cutoff = imci.fast_breathing_cutoff(age_months)
    if audio_rate is None or cutoff is None or age_months >= 60:
        return None, None, False, None
    audio_fast = audio_rate >= cutoff
    if breaths_per_minute is None:
        if audio_fast:
            return True, None, True, ("The recordings suggest fast breathing. Count the breaths for one full minute: "
                                      "IMCI needs your count.")
        return False, None, False, None
    hand_fast = breaths_per_minute >= cutoff
    if audio_fast == hand_fast:
        return audio_fast, True, False, None
    if audio_fast:
        return True, False, True, ("The recordings suggest fast breathing but your count is not fast. Count again for "
                                   "one full minute before you decide. Your count is the one IMCI uses.")
    return False, False, True, ("The recordings suggest breathing is not fast but your count is fast. Count again for "
                                "one full minute to check. Your count is the one IMCI uses.")


def audio_breathing(signals, age_months=None, breaths_per_minute=None):
    """The audio_breathing block of /analyze_child. signals: raw 16 kHz audio of the usable chest spots."""
    envs = [envelope(y) for y in signals]
    envs = [e for e in envs if _clean(e) is not None]
    seconds = round(float(sum(len(e) for e in envs)) / ENV_FS, 1)
    block = {"breaths_per_minute": None, "confidence": None, "rhythm_strength": None,
             "spots_used": len(envs), "seconds_used": seconds, "reason": None,
             "fast_breathing_cutoff": imci.fast_breathing_cutoff(age_months), "fast_breathing": None,
             "agrees_with_count": None, "recount_advised": False, "advice": None,
             "used_for_classification": False, "limits": LIMITS}
    if len(envs) < MIN_SPOTS or seconds < MIN_SECONDS:
        block["reason"] = "too_short"
        block["advice"] = "Not enough clear recording to estimate breathing: record at least two spots (all four is best)."
        return block
    rate, strength = estimate(envs)
    if not np.isfinite(rate) or strength < MIN_STRENGTH:
        block["reason"] = "no_rhythm"
        block["rhythm_strength"] = None if not np.isfinite(strength) else round(strength, 3)
        block["advice"] = "No clear breathing rhythm in the recordings (noise or movement). Rely on your own count."
        return block
    rate = int(round(rate))
    fast, agrees, recount, advice = assess(rate, age_months, breaths_per_minute)
    block.update(breaths_per_minute=rate, confidence=confidence(len(envs), strength),
                 rhythm_strength=round(strength, 3), fast_breathing=fast, agrees_with_count=agrees,
                 recount_advised=recount, advice=advice)
    return block
