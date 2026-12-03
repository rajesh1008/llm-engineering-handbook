"""Synthetic raster video sampling and deterministic queue lab. No model inference."""
import numpy as np
import unittest


def clip(start, duration, n=120):
    if not 0 <= start < start + duration <= n:
        raise ValueError('invalid event interval')
    frames = np.zeros((n, 32, 32), dtype=np.uint8)
    # A small stationary indicator is lit for a contiguous interval.
    frames[start:start+duration, 12:16, 12:16] = 255
    return frames


def uniform(n, budget):
    if not 1 <= budget <= n:
        raise ValueError('invalid budget')
    return np.arange(budget) * n // budget


def change_sample(frames, budget):
    """Keep initial frame, then greatest changes; sort chronologically."""
    if not 1 <= budget <= len(frames):
        raise ValueError('invalid budget')
    delta = np.abs(np.diff(frames.astype(np.int16), axis=0)).mean(axis=(1, 2))
    order = np.argsort(-delta, kind='stable')[:budget-1] + 1
    return np.sort(np.r_[0, order])


def seen(frames, indices):
    return bool((frames[indices, 12:16, 12:16].mean(axis=(1, 2)) > 127).any())


def simulate_queue(n=120, arrival_ms=50, service_ms=80, latest=False):
    """Single worker, non-preemptive; pending frames may be coalesced."""
    if n < 1 or min(arrival_ms, service_ms) <= 0:
        raise ValueError('invalid queue settings')
    now, i, ages, picked = 0, 0, [], []
    while i < n:
        now = max(now, i * arrival_ms)
        if latest:
            i = min(n-1, now // arrival_ms)
        picked.append(i)
        ages.append(now + service_ms - i * arrival_ms)
        now += service_ms
        i += 1
    return picked, np.array(ages)


class Tests(unittest.TestCase):
    def test_unsigned_difference(self):
        f = clip(10, 2)
        self.assertEqual(change_sample(f, 3).tolist(), [0, 10, 12])
    def test_initial_event(self):
        f = clip(0, 1)
        self.assertTrue(seen(f, change_sample(f, 2)))
    def test_budget(self):
        for b in (1, 12, 120):
            self.assertEqual(len(set(change_sample(clip(10, 1), b))), b)
            self.assertEqual(len(set(uniform(120, b))), b)
    def test_phase_formula(self):
        for d in (1, 2, 5, 10):
            hits = sum(seen(clip(20+s, d), uniform(120, 12)) for s in range(10))
            self.assertEqual(hits, d)
    def test_fifo(self):
        picked, age = simulate_queue(n=3)
        self.assertEqual(picked, [0, 1, 2]); self.assertEqual(age.tolist(), [80, 110, 140])
    def test_latest(self):
        picked, age = simulate_queue(latest=True)
        self.assertEqual(picked[-1], 119); self.assertTrue(np.all(age <= 130))
        self.assertEqual(len(set(picked)), len(picked))
    def test_underload(self):
        self.assertEqual(simulate_queue(service_ms=20)[0], simulate_queue(service_ms=20, latest=True)[0])
    def test_invalid(self):
        with self.assertRaises(ValueError): uniform(10, 11)
        with self.assertRaises(ValueError): clip(120, 1)
        with self.assertRaises(ValueError): simulate_queue(service_ms=0)


def main():
    print('Synthetic 120-frame clips, 12 selected frames, 100 starts per duration')
    print('duration frames | uniform hits | change hits')
    for d in (1, 2, 5, 10):
        f = [clip(s, d) for s in range(10, 110)]
        print(d, sum(seen(x, uniform(120, 12)) for x in f), sum(seen(x, change_sample(x, 12)) for x in f))
    print('Simulated queue: 120 arrivals at 50 ms, service 80 ms')
    for latest in (False, True):
        picked, age = simulate_queue(latest=latest)
        print('latest' if latest else 'FIFO', 'processed', len(picked), 'dropped', 120-len(picked), 'mean age', round(age.mean(), 2), 'max age', age.max())

if __name__ == '__main__':
    main()
    unittest.main(argv=['video_lab'], verbosity=2)
