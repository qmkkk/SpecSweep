"""Boundary FM with two intrusive bucket queues and best-prefix rollback."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
from numba import njit


@njit(inline="always")
def _remove(v, s, b, heads, prev, nxt):
    p, q = prev[v], nxt[v]
    if p < 0:
        heads[s, b] = q
    else:
        nxt[p] = q
    if q >= 0:
        prev[q] = p


@njit(inline="always")
def _insert(v, s, b, heads, prev, nxt, high):
    q = heads[s, b]
    prev[v], nxt[v] = -1, q
    if q >= 0:
        prev[q] = v
    heads[s, b] = v
    high[s] = max(high[s], b)


@njit(cache=True, nogil=True)
def _pass(ep, ec, vp, ve, vw, ew, y, lo, hi, budget, expand):
    n, m = len(y), len(ew)
    state = np.zeros(n, np.uint8)  # 0 untouched, 1 queued, 2 locked
    cnt = np.zeros((2, m), np.int64)
    locked = np.zeros((2, m), np.bool_)
    cut = 0
    for e in range(m):
        for j in range(ep[e], ep[e + 1]):
            cnt[y[ec[j]], e] += 1
        if cnt[0, e] and cnt[1, e]:
            cut += ew[e]
            for j in range(ep[e], ep[e + 1]):
                state[ec[j]] = True
    if expand:
        for v in np.where(state)[0]:
            for j in range(vp[v], vp[v + 1]):
                e = ve[j]
                if not (cnt[0, e] and cnt[1, e]):
                    for p in range(ep[e], ep[e + 1]):
                        state[ec[p]] = True
    gain = np.zeros(n, np.int64)
    width = 0
    total = vw.sum()
    weight = 0
    for v in range(n):
        s = int(y[v])
        if s == 0:
            weight += vw[v]
        cap = 0
        for j in range(vp[v], vp[v + 1]):
            e = ve[j]
            cap += ew[e]
            if state[v]:
                gain[v] += ew[e] * (int(cnt[s, e] == 1) - int(cnt[1 - s, e] == 0))
        width = max(width, cap)
    if width > 10000000:
        raise ValueError("gain range exceeds dense bucket memory budget")
    heads = np.full((2, 2 * width + 1), -1, np.int32)
    prev = np.empty(n, np.int32)
    nxt = np.empty(n, np.int32)
    high = np.full(2, -1, np.int64)
    for v in range(n):
        if state[v]:
            _insert(v, y[v], gain[v] + width, heads, prev, nxt, high)
    history = np.empty(n, np.int32)
    best, start = cut, cut
    steps = saved = 0
    while steps < n and steps - saved < budget:
        pick = -1
        for index in range(2):
            side = index if weight >= total - weight else 1 - index
            room = weight - lo if side == 0 else hi - weight
            if room <= 0:
                continue
            while high[side] >= 0 and heads[side, high[side]] < 0:
                high[side] -= 1
            for b in range(high[side], -1, -1):
                if pick >= 0 and b <= gain[pick] + width:
                    break
                u = heads[side, b]
                while u >= 0 and vw[u] > room:
                    u = nxt[u]
                if u >= 0:
                    pick = u
                    break
        if pick < 0:
            break
        s = int(y[pick])
        t = 1 - s
        _remove(pick, s, gain[pick] + width, heads, prev, nxt)
        state[pick] = 2
        history[steps] = pick
        steps += 1
        cut -= gain[pick]
        weight += vw[pick] if s else -vw[pick]
        y[pick] = t
        for j in range(vp[pick], vp[pick + 1]):
            e = ve[j]
            a, b = cnt[s, e], cnt[t, e]
            cnt[s, e], cnt[t, e] = a - 1, b + 1
            # Once both sides have locked pins this net cannot affect gains.
            skip = locked[0, e] and locked[1, e]
            locked[t, e] = True
            if skip or (a > 2 and b > 1):
                continue
            ds = (int(a == 2) + int(b == 0)) * ew[e]
            dt = -(int(b == 1) + int(a == 1)) * ew[e]
            if ds == 0 and dt == 0:
                continue
            for p in range(ep[e], ep[e + 1]):
                u = ec[p]
                if state[u] == 2:
                    continue
                side = y[u]
                if state[u] == 0:
                    if ep[e + 1] - ep[e] <= 2000:
                        # Counts include this net's move. Later incident nets
                        # of pick are updated below in their normal turn.
                        value = 0
                        for j2 in range(vp[u], vp[u + 1]):
                            f = ve[j2]
                            value += ew[f] * (int(cnt[side, f] == 1) - int(cnt[1 - side, f] == 0))
                        state[u] = 1
                        gain[u] = value
                        _insert(u, side, value + width, heads, prev, nxt, high)
                    continue
                delta = ds if side == s else dt
                if delta:
                    _remove(u, side, gain[u] + width, heads, prev, nxt)
                    gain[u] += delta
                    _insert(u, side, gain[u] + width, heads, prev, nxt, high)
        if cut < best:
            best, saved = cut, steps
    for j in range(saved, steps):
        y[history[j]] ^= 1
    return start, best


def refine(
    g, y, eps, max_passes=12, max_bad_moves=None, expand=False, balance_mode="hyspec", interval=None
):
    y = np.asarray(y)
    if max_passes < 1 or (max_bad_moves is not None and max_bad_moves < 1):
        raise ValueError("positive FM budgets required")
    lo, hi = interval if interval is not None else g.bounds(eps, mode=balance_mode)
    if (
        y.shape != (g.n,)
        or not np.all((y == 0) | (y == 1))
        or not lo <= g.v_weights[y == 0].sum() <= hi
    ):
        raise ValueError("FM needs a feasible binary seed")
    # Avoid a dense gain array for exceptionally large integer weights.
    if int(g.e_weights.max()) * int(np.diff(g.v_ptr).max()) > 10000000:
        from .kway import refine_kway

        cost, z = refine_kway(
            g, y.astype(np.int32), 2, eps, "cut", balance_mode, max_passes, max_bad_moves, (lo, hi)
        )
        return cost, z.astype(np.uint8)
    y = y.astype(np.uint8, copy=True)
    for _ in range(max_passes):
        start, cut = _pass(
            *g.fm_csr,
            g.v_weights,
            g.e_weights,
            y,
            lo,
            hi,
            max_bad_moves or max(400, g.n // 150),
            expand
        )
        if cut == start:
            break
    return int(cut), y


def parallel_fm(g, pool, eps, workers=8, **kw):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        results = list(ex.map(lambda item: refine(g, item[1], eps, **kw), pool))
    return sorted(results, key=lambda pair: pair[0])
