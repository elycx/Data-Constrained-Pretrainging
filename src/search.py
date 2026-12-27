"""Offline rule for one fixed (U,N,LI,A). No jobs are submitted."""
from decimal import Decimal
from itertools import product

STEP = Decimal('0.002')
FIRST = tuple(product((0, 1), repeat=2))


def multiplier(i):
    # indices 0 and 1 straddle the reference in log space
    return 2 ** ((2*i-1)/4)


def adjacent(square, winner):
    """Share only the winning vertex with the immediately preceding square."""
    assert winner in square
    i, j = winner
    a = 1 if i == max(x for x, y in square) else -1
    b = 1 if j == max(y for x, y in square) else -1
    return tuple(product((i, i+a), (j, j+b)))


def decide(scores):
    """Map index pairs to calibrated dev ensemble NLL. Replays all complete rounds.

    'need' contains only uncached points. Extra scores from other searches can be
    cached but never enter the comparison unless this search visits their cell.
    """
    loss = {p: Decimal(str(value)) for p, value in scores.items()}
    if not all(v.is_finite() for v in loss.values()):
        raise ValueError('non-finite dev NLL requires review')
    square, incumbent, visited, r = FIRST, None, set(), 0
    while True:
        need = tuple(p for p in square if p not in loss)
        if need:
            return dict(status='measure', expansion=r, need=need, best=incumbent,
                        visited=sorted(visited))
        visited.update(square)
        winner = min(square, key=lambda p: (loss[p], p != incumbent,
                     sum((2*x-1)**2 for x in p), p))
        if incumbent is not None:
            gain = loss[incumbent]-loss[winner]
            if gain <= STEP:
                return dict(status='stop', expansion=r, need=(), best=winner,
                            gain=gain, visited=sorted(visited))
        incumbent = winner
        square = adjacent(square, winner)
        r += 1


if __name__ == '__main__':
    assert len(decide({})['need']) == 4
    for p in FIRST:
        scores = {x: '5.0' for x in FIRST}
        scores[p] = '4.1'
        nxt = decide(scores)['need']
        assert len(nxt) == 3 and not set(nxt).intersection(FIRST)
        scores.update(dict.fromkeys(nxt, '4.2'))
        assert decide(scores)['status'] == 'stop' and decide(scores)['best'] == p
        for x in nxt:
            test = {**scores, x: '4.098'}
            assert decide(test)['status'] == 'stop' and decide(test)['best'] == x
            test[x] = '4.097999'
            assert len(decide(test)['need']) == 3
            test.update(dict.fromkeys(decide(test)['need'], '4.11'))
            assert decide(test)['status'] == 'stop' and decide(test)['best'] == x
    print('Passed initial, directional, tie, threshold, and continuation checks.')
