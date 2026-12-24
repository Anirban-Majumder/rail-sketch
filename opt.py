"""Annealed railway: the least track that serves enough people, keeps trips direct and strands few peaks.

State: a graph of straight links over movable nodes (nodes 0..P-1 are the peaks and never move).
Energy: track km + pc * (missing people share) + pd * (detour excess) + pb * (cut-off excess).
Speed comes from 2 facts. Every link remembers how much weighted peak-to-peak travel uses it (fl), so for any move that
leaves a path in place of the old one, new detour <= old detour + sum(flow * change in km), with no shortest-path search.
And every link remembers whether losing it strands a peak (br), so only moves that rewire need a fresh bridge search.
"""
import math
import numpy as np
from numba import njit

MAXN, DM = 1600, 8
RAD = 0.9993                                           # a hair under 1 km: check.py samples the track every 0.05 km
R2 = RAD * RAD
J = dict(cache=False, nogil=True, fastmath=True, boundscheck=False)


@njit(inline="always", **J)
def dist(X, a, b):
    dx, dy = X[a, 0] - X[b, 0], X[a, 1] - X[b, 1]
    return math.sqrt(dx * dx + dy * dy)


@njit(**J)
def cover(ax, ay, bx, by, sgn, bs, gx, gi, gy, cw, cnt):
    """Add (+1) or remove (-1) 1 straight piece of track; returns the change in people covered.

    Population cells lie on rows; row r starts at cell bs[r], at x = gx[r], with 1 / spacing gi[r]; rows are gy[1] apart from
    gy[0]. The zone within 1 km of the piece cuts each row in 1 interval, so no cell needs a distance test."""
    y0, dy, nr = gy[0], gy[1], len(gx)
    lo_, hi_ = (ay, by) if ay < by else (by, ay)
    r0 = max(0, int(math.ceil((lo_ - RAD - y0) / dy))); r1 = min(nr - 1, int(math.floor((hi_ + RAD - y0) / dy)))
    ex, ey = bx - ax, by - ay; q = math.sqrt(ex * ex + ey * ey); s = 0.0
    slant = abs(ey) > 1e-6; ox = oy = iy = 0.0
    if slant: iy = 1.0 / ey; ox = -ey / q * RAD; oy = ex / q * RAD
    for r in range(r0, r1 + 1):
        y = y0 + r * dy; ya, yb = y - ay, y - by; lo, hi = 1e9, -1e9
        h = R2 - ya * ya
        if h > 0: h = math.sqrt(h); lo = ax - h; hi = ax + h
        h = R2 - yb * yb
        if h > 0: h = math.sqrt(h); lo = min(lo, bx - h); hi = max(hi, bx + h)
        if slant:
            t = (ya - oy) * iy
            if 0.0 < t < 1.0: x = ax + ox + t * ex; lo = min(lo, x); hi = max(hi, x)
            t = (ya + oy) * iy
            if 0.0 < t < 1.0: x = ax - ox + t * ex; lo = min(lo, x); hi = max(hi, x)
        if hi < lo: continue
        c0 = bs[r]; m = bs[r + 1] - c0
        i0 = max(0, int(math.ceil(min(1e6, max(-1.0, (lo - gx[r]) * gi[r]))))); i1 = min(m - 1, int(math.floor(min(1e6, max(-1.0, (hi - gx[r]) * gi[r])))))
        if sgn > 0:
            for c in range(c0 + i0, c0 + i1 + 1):
                if cnt[c] == 0: s += cw[c]
                cnt[c] += 1
        else:
            for c in range(c0 + i0, c0 + i1 + 1):
                cnt[c] -= 1
                if cnt[c] == 0: s -= cw[c]
    return s


@njit(inline="always", **J)
def slot(adj, deg, a, b):
    for k in range(deg[a]):
        if adj[a, k] == b: return k
    return -1


@njit(**J)
def link(adj, fl, br, deg, a, b, f, g):
    k = deg[a]; adj[a, k] = b; fl[a, k] = f; br[a, k] = g; deg[a] = k + 1
    k = deg[b]; adj[b, k] = a; fl[b, k] = f; br[b, k] = g; deg[b] = k + 1


@njit(**J)
def unlink(adj, fl, br, deg, a, b):
    for q in range(2):
        u, v = (a, b) if q == 0 else (b, a)
        for k in range(deg[u]):
            if adj[u, k] == v:
                e = deg[u] - 1; deg[u] = e
                adj[u, k] = adj[u, e]; fl[u, k] = fl[u, e]; br[u, k] = br[u, e]
                break


@njit(**J)
def bridges(X, adj, deg, P, want, W, stamp):
    """Track km whose loss strands a peak (flags in W[6]); -1 if the network is not in 1 piece. W: int work rows."""
    disc, low, par, it, stack, held, flag = W[0], W[1], W[2], W[3], W[4], W[5], W[6]
    base = stamp[0]; t = base; sp = 0; stack[0] = 0; disc[0] = low[0] = t; t += 1; par[0] = -1; it[0] = 0; held[0] = 1; flag[0] = 0
    seen = 1; cut = 0.0
    while sp >= 0:
        u = stack[sp]
        if it[u] < deg[u]:
            v = adj[u, it[u]]; it[u] += 1
            if disc[v] < base:
                disc[v] = low[v] = t; t += 1; seen += 1; par[v] = u; it[v] = 0; held[v] = 1 if v < P else 0; flag[v] = 0
                sp += 1; stack[sp] = v
            elif v != par[u] and disc[v] < low[u]: low[u] = disc[v]
        else:
            sp -= 1; p = par[u]
            if p >= 0:
                held[p] += held[u]
                if low[u] < low[p]: low[p] = low[u]
                if low[u] > disc[p] and 0 < held[u] < P: cut += dist(X, u, p); flag[u] = 1
    stamp[0] = t
    return cut if seen == want and held[0] == P else -1.0


@njit(**J)
def set_br(adj, br, deg, lv, nl, W):
    par, flag = W[2], W[6]
    for i in range(nl):
        u = lv[i]
        for k in range(deg[u]):
            v = adj[u, k]
            br[u, k] = 1 if (par[v] == u and flag[v]) or (par[u] == v and flag[u]) else 0


@njit(**J)
def detour(X, adj, deg, lv, nl, extra, P, inv, wsum, H, F):
    """Exact mean detour over pairs of peaks, on the graph with plain chains collapsed. Leaves link flows in F[4]."""
    kid, key, hs, hn, hq, hp, pe, order = H[0], H[1], H[2], H[3], H[4], H[5], H[6], H[7]
    hw, dd, hd, acc, hf = F[0], F[1], F[2], F[3], F[4]
    K = P
    for i in range(P): kid[i] = i; key[i] = i
    for i in range(nl + 1):
        u = lv[i] if i < nl else extra
        if u >= P:
            if deg[u] >= 3: kid[u] = K; key[K] = u; K += 1
            else: kid[u] = -1
    m = 0
    for k in range(K):
        hs[k] = m; h = key[k]
        for q in range(deg[h]):
            prev, cur = h, adj[h, q]; w = dist(X, h, cur); dead = False
            while kid[cur] < 0:
                if deg[cur] < 2: dead = True; break
                nx = adj[cur, 0] if adj[cur, 0] != prev else adj[cur, 1]
                w += dist(X, nx, cur); prev, cur = cur, nx
            if not dead and kid[cur] != k: hn[m] = kid[cur]; hw[m] = w; hq[m] = q; hf[m] = 0.0; m += 1
    hs[K] = m; tot = 0.0
    for s in range(P - 1):
        for i in range(K): dd[i] = 1e18; acc[i] = 0.0
        dd[s] = 0.0; hd[0] = 0.0; hp[0] = s; hz = 1; left = P - 1 - s; no = 0; pe[s] = -1
        while hz > 0:
            d, u = hd[0], hp[0]; hz -= 1
            if hz > 0:
                ld, ln = hd[hz], hp[hz]; i = 0
                while True:
                    c = 2 * i + 1
                    if c >= hz: break
                    if c + 1 < hz and hd[c + 1] < hd[c]: c += 1
                    if hd[c] >= ld: break
                    hd[i] = hd[c]; hp[i] = hp[c]; i = c
                hd[i] = ld; hp[i] = ln
            if d > dd[u]: continue
            order[no] = u; no += 1
            if s < u < P:
                tot += d * inv[s, u]; acc[u] += inv[s, u]; left -= 1
                if left == 0: break
            for e in range(hs[u], hs[u + 1]):
                v = hn[e]; nd = d + hw[e]
                if nd < dd[v]:
                    dd[v] = nd; pe[v] = e; key[K + v] = u; i = hz; hz += 1
                    while i > 0:
                        p = (i - 1) // 2
                        if hd[p] <= nd: break
                        hd[i] = hd[p]; hp[i] = hp[p]; i = p
                    hd[i] = nd; hp[i] = v
        if left > 0: return 1e9
        for i in range(no - 1, 0, -1):
            u = order[i]
            if acc[u] > 0: hf[pe[u]] += acc[u]; acc[key[K + u]] += acc[u]
    H[8, 0] = K
    return tot / wsum


@njit(**J)
def set_fl(adj, fl, deg, lv, nl, H, F):
    kid, key, hs, hq, hf = H[0], H[1], H[2], H[4], F[4]
    for i in range(nl):
        for k in range(deg[lv[i]]): fl[lv[i], k] = 0.0
    for k in range(H[8, 0]):
        for m in range(hs[k], hs[k + 1]):
            f = hf[m]
            if f == 0.0: continue
            prev, q = key[k], hq[m]
            while True:
                cur = adj[prev, q]; fl[prev, q] += f; r = slot(adj, deg, cur, prev); fl[cur, r] += f
                if kid[cur] >= 0: break
                q = 1 - r; prev = cur


@njit(**J)
def measure(X, adj, deg, lv, nl, bs, gx, gi, gy, cw, cnt):
    L = 0.0; cov = 0.0; cnt[:] = 0
    for i in range(nl):
        a = lv[i]
        for k in range(deg[a]):
            b = adj[a, k]
            if a < b: L += dist(X, a, b); cov += cover(X[a, 0], X[a, 1], X[b, 0], X[b, 1], 1, bs, gx, gi, gy, cw, cnt)
    return L, cov


@njit(**J)
def anneal(X, adj, deg, n, P, inv, wsum, bs, gx, gi, gy, cw, Tc, Td, Tb, steps, t0, t1, s0, s1, seed, pen, mix, every, stat):
    np.random.seed(seed)
    pc, pd, pb, up, dn = pen[0], pen[1], pen[2], pen[3], pen[4]; top = pen[5]
    fl = np.zeros((MAXN, DM)); br = np.zeros((MAXN, DM), np.int64); cnt = np.zeros(len(cw), np.int64)
    W = np.zeros((7, MAXN), np.int64); stamp = np.ones(1, np.int64)
    H = np.zeros((9, MAXN * DM), np.int64); F = np.zeros((5, MAXN * DM))
    lv = np.zeros(MAXN, np.int64); lp = np.zeros(MAXN, np.int64); dead = np.zeros(MAXN, np.int64); nd = 0; nl = 0
    for i in range(MAXN - 1, -1, -1):
        if i >= n or (i >= P and deg[i] == 0): dead[nd] = i; nd += 1
    for i in range(n):
        if i < P or deg[i] > 0: lv[nl] = i; lp[i] = nl; nl += 1
    L, cov = measure(X, adj, deg, lv, nl, bs, gx, gi, gy, cw, cnt)
    cut = bridges(X, adj, deg, P, nl, W, stamp); set_br(adj, br, deg, lv, nl, W)
    det = detour(X, adj, deg, lv, nl, 0, P, inv, wsum, H, F); set_fl(adj, fl, deg, lv, nl, H, F)
    E = L + pc * max(0.0, Tc - cov) + pd * max(0.0, det - Td) + pb * max(0.0, cut / L - Tb)
    bL = 1e18; bX, bA, bD, bn = X.copy(), adj.copy(), deg.copy(), n; best = np.zeros(4)
    oa, ob, ot = np.zeros(40, np.int64), np.zeros(40, np.int64), np.zeros(40, np.int64); of, og = np.zeros(40), np.zeros(40, np.int64)
    acc = 0; tick = 0
    for step in range(steps):
        f = step / steps
        if step % 64 == 0: T = t0 * (t1 / t0) ** f; sig = s0 * (s1 / s0) ** f
        if acc >= every:                               # exact numbers again, then nudge the penalties
            acc = 0; tick += 1; stat[4] += 1
            det = detour(X, adj, deg, lv, nl, lv[0], P, inv, wsum, H, F); set_fl(adj, fl, deg, lv, nl, H, F)
            if tick % 50 == 0:
                L, cov = measure(X, adj, deg, lv, nl, bs, gx, gi, gy, cw, cnt)
                cut = bridges(X, adj, deg, P, nl, W, stamp)
            d_ = dn if f < 0.9 else 1.0
            pc = min(40000.0 * top, pc * up) if cov < Tc else max(300.0, pc * d_)
            pd = min(20000.0 * top, pd * up) if det > Td else max(20.0, pd * d_)
            pb = min(20000.0 * top, pb * up) if cut / L > Tb else max(20.0, pb * d_)
            E = L + pc * max(0.0, Tc - cov) + pd * max(0.0, det - Td) + pb * max(0.0, cut / L - Tb)
        r = np.random.random(); lim = E - T * math.log(np.random.random() + 1e-300)
        a = lv[np.random.randint(nl)]
        if r < mix[0]:                                 # nudge a plain node
            if a < P: continue
            stat[10] += 1
            h = sig * math.exp(1.5 * (np.random.random() - 0.7))
            x0, y0 = X[a, 0], X[a, 1]
            x1 = min(30.0, max(-30.0, x0 + h * np.random.normal())); y1 = min(30.0, max(-30.0, y0 + h * np.random.normal()))
            dL = 0.0; dD = 0.0; dC = 0.0
            for k in range(deg[a]):
                b = adj[a, k]; ux, uy = X[b, 0], X[b, 1]
                g = math.sqrt((x1 - ux) ** 2 + (y1 - uy) ** 2) - math.sqrt((x0 - ux) ** 2 + (y0 - uy) ** 2)
                dL += g; dD += g * fl[a, k]
                if br[a, k]: dC += g
            L1, C1, D1 = L + dL, cut + dC, det + dD / wsum
            e = L1 + pd * max(0.0, D1 - Td) + pb * max(0.0, C1 / L1 - Tb)
            if e > lim: continue
            stat[11] += 1
            c1 = cov
            for k in range(deg[a]): b = adj[a, k]; c1 += cover(x1, y1, X[b, 0], X[b, 1], 1, bs, gx, gi, gy, cw, cnt)
            for k in range(deg[a]): b = adj[a, k]; c1 += cover(x0, y0, X[b, 0], X[b, 1], -1, bs, gx, gi, gy, cw, cnt)
            e += pc * max(0.0, Tc - c1)
            if e > lim:
                for k in range(deg[a]): b = adj[a, k]; cover(x0, y0, X[b, 0], X[b, 1], 1, bs, gx, gi, gy, cw, cnt)
                for k in range(deg[a]): b = adj[a, k]; cover(x1, y1, X[b, 0], X[b, 1], -1, bs, gx, gi, gy, cw, cnt)
                continue
            X[a, 0], X[a, 1] = x1, y1; L, cut, det, cov, E = L1, C1, D1, c1, e; acc += 1; stat[0] += 1
        else:
            # list the changes: ot -1 remove, +1 add (flow of, stranding og), 2 more flow on a link that stays
            no = 0; topo = False; bound = True; new = -1; b = -1; mk = 0; k = 0
            if r < mix[1]:                             # bend a link
                mk = 1; k = np.random.randint(deg[a]); b = adj[a, k]; l = dist(X, a, b)
                if l < 0.3 or nd == 0: continue
                new = dead[nd - 1]; w = 0.2 + 0.6 * np.random.random(); h = min(0.35 * l, 2.5 * sig) * np.random.normal()
                X[new, 0] = min(30.0, max(-30.0, X[a, 0] + w * (X[b, 0] - X[a, 0]) - h * (X[b, 1] - X[a, 1]) / l))
                X[new, 1] = min(30.0, max(-30.0, X[a, 1] + w * (X[b, 1] - X[a, 1]) + h * (X[b, 0] - X[a, 0]) / l))
                oa[0], ob[0], ot[0] = a, b, -1
                oa[1], ob[1], ot[1], of[1], og[1] = a, new, 1, fl[a, k], br[a, k]
                oa[2], ob[2], ot[2], of[2], og[2] = new, b, 1, fl[a, k], br[a, k]; no = 3
            elif r < mix[2]:                           # straighten: drop a plain 2-way node
                if a < P or deg[a] != 2: continue
                mk = 2; u, v = adj[a, 0], adj[a, 1]; q = slot(adj, deg, u, v)
                oa[0], ob[0], ot[0] = a, u, -1; oa[1], ob[1], ot[1] = a, v, -1
                oa[2], ob[2], of[2] = u, v, max(fl[a, 0], fl[a, 1]); no = 3
                if q >= 0: ot[2] = 2; topo = True
                else: ot[2] = 1; og[2] = br[a, 0]
            elif r < mix[3]:                           # drop a link
                mk = 3; k = np.random.randint(deg[a]); b = adj[a, k]
                if br[a, k]: continue
                oa[0], ob[0], ot[0] = a, b, -1; no = 1
                if deg[a] > 1 and deg[b] > 1: topo = True; bound = fl[a, k] <= 1e-9
            elif r < mix[4]:                           # grow a short branch
                if nd == 0: continue
                mk = 4; new = dead[nd - 1]; w = 6.283185307 * np.random.random(); h = 0.2 + 1.6 * np.random.random()
                X[new, 0], X[new, 1] = X[a, 0] + h * math.cos(w), X[a, 1] + h * math.sin(w)
                if max(abs(X[new, 0]), abs(X[new, 1])) > 30: continue
                oa[0], ob[0], ot[0], of[0], og[0] = a, new, 1, 0.0, 0; no = 1
            elif r < mix[5]:                           # slide a link's end along to a neighbour
                if deg[a] < 2: continue
                mk = 5; i = np.random.randint(deg[a]); j = np.random.randint(deg[a] - 1); j += j >= i
                b, c = adj[a, i], adj[a, j]; g = fl[a, i]; topo = True
                oa[0], ob[0], ot[0] = a, b, -1
                oa[1], ob[1], of[1], og[1] = c, b, g, 0; ot[1] = 2 if slot(adj, deg, c, b) >= 0 else 1
                oa[2], ob[2], ot[2], of[2] = a, c, 2, g; no = 3
            elif r < mix[6]:                           # fold a plain node into a neighbour
                if a < P: continue
                mk = 6; k = np.random.randint(deg[a]); b = adj[a, k]; oa[0], ob[0], ot[0] = a, b, -1; no = 1; topo = deg[a] > 2
                if deg[a] + deg[b] > DM: continue
                for q in range(deg[a]):
                    if q == k: continue
                    c = adj[a, q]; oa[no], ob[no], ot[no] = a, c, -1; no += 1
                    oa[no], ob[no], of[no], og[no] = b, c, fl[a, q], br[a, q]
                    if slot(adj, deg, b, c) >= 0: ot[no] = 2; topo = True
                    else: ot[no] = 1
                    no += 1
            else:                                      # tie a node to a nearby node or link; past mix[7], let go of 1 of its links too
                mk = 7; rad = 0.5 + 3.5 * np.random.random() ** 1.5; c = -1; wt = 0.0; ax, ay = X[a, 0], X[a, 1]
                if r >= mix[7]:
                    mk = 8; k = np.random.randint(deg[a]); b = adj[a, k]; oa[0], ob[0], ot[0] = a, b, -1; no = 1
                    rad = max(rad, dist(X, a, b) * (0.5 + np.random.random()))         # long links may land far away
                rad *= rad
                for i in range(nl):                    # nearer nodes are likelier, weight 1 / distance squared
                    q = lv[i]; g = (X[q, 0] - ax) ** 2 + (X[q, 1] - ay) ** 2
                    if g < rad and q != a and q != b:
                        g = 1.0 / (g + 0.1); wt += g
                        if np.random.random() * wt < g: c = q
                if c < 0: continue
                topo = True; bound = mk == 7 or fl[a, k] <= 1e-9; k = np.random.randint(deg[c]); d = adj[c, k]
                if d != a and not (d == b and c == b) and nd > 0:
                    dx, dy = X[d, 0] - X[c, 0], X[d, 1] - X[c, 1]; q2 = dx * dx + dy * dy
                    t = ((ax - X[c, 0]) * dx + (ay - X[c, 1]) * dy) / (q2 + 1e-12); l = math.sqrt(q2)
                    if t * l > 0.15 and (1 - t) * l > 0.15:
                        new = dead[nd - 1]; X[new, 0], X[new, 1] = X[c, 0] + t * dx, X[c, 1] + t * dy
                        oa[no], ob[no], ot[no] = c, d, -1; no += 1
                        oa[no], ob[no], ot[no], of[no], og[no] = c, new, 1, fl[c, k], br[c, k]; no += 1
                        oa[no], ob[no], ot[no], of[no], og[no] = new, d, 1, fl[c, k], br[c, k]; no += 1
                        c = new
                if c != new and slot(adj, deg, a, c) >= 0: continue
                oa[no], ob[no], ot[no], of[no], og[no] = a, c, 1, 0.0, 0; no += 1
            stat[10 + 2 * mk] += 1
            dL = 0.0; dD = 0.0; dC = 0.0; ok = True
            for k in range(no):
                u, v = oa[k], ob[k]; l = dist(X, u, v)
                if ot[k] == -1:
                    q = slot(adj, deg, u, v); dL -= l; dD -= l * fl[u, q]
                    if br[u, q]: dC -= l
                else:
                    dD += l * of[k]
                    if ot[k] == 1:
                        dL += l
                        if og[k]: dC += l
                        if (u != new and deg[u] >= DM - 1) or (v != new and deg[v] >= DM - 1): ok = False
            if not ok: continue
            L1, C1, D1 = L + dL, cut + dC, det + dD / wsum
            e = L1
            if not topo: e += pd * max(0.0, D1 - Td) + pb * max(0.0, C1 / L1 - Tb)
            if e > lim: continue
            stat[11 + 2 * mk] += 1
            c1 = cov
            for k in range(no):
                if ot[k] == 1: c1 += cover(X[oa[k], 0], X[oa[k], 1], X[ob[k], 0], X[ob[k], 1], 1, bs, gx, gi, gy, cw, cnt)
            for k in range(no):
                if ot[k] == -1: c1 += cover(X[oa[k], 0], X[oa[k], 1], X[ob[k], 0], X[ob[k], 1], -1, bs, gx, gi, gy, cw, cnt)
            e += pc * max(0.0, Tc - c1); good = e <= lim; exact = False
            if good:
                # keep the old flows so a rejected rewiring can be put back
                for k in range(no):
                    if ot[k] == -1: q = slot(adj, deg, oa[k], ob[k]); of[k] = fl[oa[k], q]; og[k] = br[oa[k], q]
                if new >= 0: deg[new] = 0
                for k in range(no):
                    if ot[k] == -1: unlink(adj, fl, br, deg, oa[k], ob[k])
                for k in range(no):
                    if ot[k] == 1: link(adj, fl, br, deg, oa[k], ob[k], of[k], og[k])
                if topo:
                    want = nl + (new >= 0) - (deg[a] == 0) - (b >= 0 and deg[b] == 0)
                    C1 = bridges(X, adj, deg, P, want, W, stamp); stat[2] += 1
                    if C1 < 0: good = False
                    else: e += pb * max(0.0, C1 / L1 - Tb); good = e <= lim
                    if good:
                        if bound and e + pd * max(0.0, D1 - Td) <= lim: e += pd * max(0.0, D1 - Td)
                        else:
                            D1 = detour(X, adj, deg, lv, nl, new if new >= 0 else 0, P, inv, wsum, H, F); exact = True; stat[3] += 1
                            e += pd * max(0.0, D1 - Td); good = e <= lim
                if not good:
                    for k in range(no):
                        if ot[k] == 1: unlink(adj, fl, br, deg, oa[k], ob[k])
                    for k in range(no):
                        if ot[k] == -1: link(adj, fl, br, deg, oa[k], ob[k], of[k], og[k])
            if not good:
                for k in range(no):
                    if ot[k] == -1: cover(X[oa[k], 0], X[oa[k], 1], X[ob[k], 0], X[ob[k], 1], 1, bs, gx, gi, gy, cw, cnt)
                for k in range(no):
                    if ot[k] == 1: cover(X[oa[k], 0], X[oa[k], 1], X[ob[k], 0], X[ob[k], 1], -1, bs, gx, gi, gy, cw, cnt)
                continue
            if new >= 0: nd -= 1; lv[nl] = new; lp[new] = nl; nl += 1
            for q in range(2):
                z = a if q == 0 else b
                if z >= P and deg[z] == 0: nl -= 1; y = lv[nl]; lv[lp[z]] = y; lp[y] = lp[z]; dead[nd] = z; nd += 1
            if topo: set_br(adj, br, deg, lv, nl, W)
            if exact: set_fl(adj, fl, deg, lv, nl, H, F); acc = 0
            else:
                for k in range(no):
                    if ot[k] == 2:
                        fl[oa[k], slot(adj, deg, oa[k], ob[k])] += of[k]; fl[ob[k], slot(adj, deg, ob[k], oa[k])] += of[k]
            L, cut, det, cov, E = L1, C1, D1, c1, e; acc += 1; stat[1] += 1
        if f > 0.3 and L < bL - 0.002 and cov >= Tc and det <= Td and cut <= Tb * L:
            bL = L; bn = nl; best[0], best[1], best[2], best[3] = L, cov, det, cut / L
            for i in range(nl):
                u = lv[i]; bX[i, 0], bX[i, 1] = X[u, 0], X[u, 1]; bD[i] = deg[u]
                for k in range(deg[u]): bA[i, k] = lp[adj[u, k]]       # peaks stay 0..P-1: they never leave the list
    if bL > 1e17:                                      # never feasible: hand back where it ended
        bn = nl
        for i in range(nl):
            u = lv[i]; bX[i, 0], bX[i, 1] = X[u, 0], X[u, 1]; bD[i] = deg[u]
            for k in range(deg[u]): bA[i, k] = lp[adj[u, k]]
        best[0], best[1], best[2], best[3] = L, cov, det, cut / L
    pen[0], pen[1], pen[2] = pc, pd, pb
    return bL, bX, bA, bD, bn, best


MIX = np.array([.50, .59, .67, .72, .77, .85, .90, .93])
PEN = (2500., 300., 150., 1.02, 0.985)                # km per unit missed: people, detour, cut off; then growth and decay


def rows(people):
    """Population cells as rows of evenly spaced cells (gaps filled with empty cells)."""
    Q = np.array(people, float); Q = Q[np.lexsort((Q[:, 0], Q[:, 1]))]; u = np.unique(Q[:, 1]); g = np.diff(u); g = g[g > 0.01]
    dy = float(np.median(g)) if len(g) else 1.0
    k = np.round((Q[:, 1] - u[0]) / dy); dy = float((k @ (Q[:, 1] - u[0])) / (k @ k)) if k.any() else 1.0
    k = np.round((Q[:, 1] - u[0]) / dy).astype(int); n = int(k.max()) + 1
    b = np.polyfit(k, Q[:, 1], 1) if n > 1 else (1.0, u[0]); gy = np.array([b[1], b[0]], float)
    bs = np.zeros(n + 1, np.int64); gx = np.zeros(n); gi = np.ones(n); cw = []; tot = Q[:, 2].sum()
    for r in range(n):
        q = Q[k == r]; m = 0
        if len(q):
            x = q[:, 0]; h = np.diff(x); h = h[h > 0.3]; dx = float(h.min()) if len(h) else 1.0
            for _ in range(3):                         # refine the spacing over longer and longer runs
                j = np.concatenate(([0], np.cumsum(np.round(np.diff(x) / dx)))) if len(x) > 1 else np.zeros(1)
                if j[-1] > 0: dx = float(np.polyfit(j, x, 1)[0])
            gx[r] = float(np.mean(x - j * dx)); gi[r] = 1.0 / dx; j = j.astype(int); m = int(j[-1]) + 1
            v = np.zeros(m); np.add.at(v, j, q[:, 2] / tot); cw.append(v)
        bs[r + 1] = bs[r] + m
    return bs, gx, gi, gy, np.concatenate(cw)


def setup(people, peaks, w=None):
    F = np.array(peaks, float); P = len(F); bs, gx, gi, gy, cw = rows(people)
    d = np.hypot(F[:, None, 0] - F[None, :, 0], F[:, None, 1] - F[None, :, 1]); w = np.ones(P) if w is None else np.asarray(w, float)
    G = np.outer(w, w); inv = np.where(d > 0, G / np.where(d > 0, d, 1), 0.0); wsum = float(G[np.triu_indices(P, 1)].sum())
    # start from the shortest tree over the peaks (no more than 6 links at a peak)
    X = np.zeros((MAXN, 2)); X[:P] = F; adj = np.zeros((MAXN, DM), np.int64); deg = np.zeros(MAXN, np.int64)
    done = np.zeros(P, bool); done[0] = True
    for _ in range(P - 1):
        c = np.where(done[:, None] & ~done[None, :] & (deg[:P, None] < DM - 2), d, 1e9); a, b = divmod(int(np.argmin(c)), P)
        adj[a, deg[a]] = b; deg[a] += 1; adj[b, deg[b]] = a; deg[b] += 1; done[b] = True
    return dict(X=X, adj=adj, deg=deg, n=P, P=P, inv=inv, wsum=wsum, grid=(bs, gx, gi, gy, cw))


def pack(X, A, D, n, P):
    return {"nodes": [[float(X[i, 0]), float(X[i, 1])] for i in range(n)],
            "links": [[a, int(A[a, k])] for a in range(n) for k in range(D[a]) if a < A[a, k]], "peaks": list(range(P))}


def solve(people, peaks, Tc, Td, Tb, steps, seed=1, t0=0.3, t1=0.01, s0=0.6, s1=0.05, pen=PEN, mix=MIX, every=300, w=None, start=None, top=1.0):
    s = setup(people, peaks, w); stat = np.zeros(64, np.int64); pen = np.array([*pen, top], float)
    if start is not None: s["X"], s["adj"], s["deg"], s["n"] = start
    r = anneal(s["X"].copy(), s["adj"].copy(), s["deg"].copy(), s["n"], s["P"], s["inv"], s["wsum"], *s["grid"],
               float(Tc), float(Td), float(Tb), int(steps), t0, t1, s0, s1, int(seed), pen, np.asarray(mix, float), int(every), stat)
    bL, X, A, D, n, b = r
    return pack(X, A, D, n, s["P"]), dict(ok=bL < 1e17, L=b[0], cov=b[1], det=b[2], cut=b[3], n=n, pen=[round(float(v)) for v in pen[:3]], stat=stat, state=(X, A, D, n))


def simple(peaks):
    """Shortest tree over the peaks: always a legal network, rarely a winning one."""
    s = setup([[0.0, 0.0, 1.0]], peaks); return pack(s["X"], s["adj"], s["deg"], s["n"], s["P"])


def check(net, people, peaks, w=None):
    """The contest's own 3 measures over all peaks, recomputed from the finished network (track sampled every 0.05 km).
    w weights the peaks in the detour average, as in solve(); det50 is the plain average."""
    import networkx as nx
    from scipy.spatial import cKDTree
    V = np.array(net["nodes"]); P = len(peaks); Q = np.array(people, float); G = nx.Graph(); G.add_nodes_from(range(len(V))); pts = []
    for a, b in net["links"]:
        l = math.dist(V[a], V[b]); G.add_edge(a, b, km=l); m = max(2, int(l / 0.05) + 1)
        pts.append(V[a] + (V[b] - V[a]) * np.linspace(0, 1, m)[:, None])
    if not nx.is_connected(G): return None
    L = sum(k for _, _, k in G.edges(data="km")); near = cKDTree(np.vstack(pts)).query(Q[:, :2])[0] <= 0.9999
    det = []; wt = []; w = np.ones(P) if w is None else np.asarray(w, float)
    for i in range(P):
        d = nx.single_source_dijkstra_path_length(G, i, weight="km")
        J_ = [j for j in range(i + 1, P) if peaks[i] != peaks[j]]
        det += [d[j] / math.dist(peaks[i], peaks[j]) for j in J_]; wt += [w[i] * w[j] for j in J_]
    cut = 0.0
    for a, b in list(nx.bridges(G)):
        k = G[a][b]["km"]; G.remove_edge(a, b); held = sum(v < P for v in nx.node_connected_component(G, a)); G.add_edge(a, b, km=k)
        if 0 < held < P: cut += k
    return dict(L=L, cov=float(Q[near, 2].sum() / Q[:, 2].sum()), det=float(np.average(det, weights=wt)), det50=float(np.mean(det)), cut=cut / L)


def robust(people, peaks, Tc, Td, Tb, steps, seed, w=None):
    """solve(), then prove the result with check(); if it falls short, push on from where it ended with stiffer penalties."""
    c, d, b = Tc, Td, Tb; best = None; kw = dict(w=w)
    for turn in range(5):
        net, st = solve(people, peaks, c, d, b, steps if turn == 0 else max(3_000_000, steps // 10), seed + 100 * turn, **kw)
        m = check(net, people, peaks, w)
        if m:
            miss = max(0, Tc - m["cov"]) * 2500 + max(0, m["det"] - Td) * 300 + max(0, m["cut"] - Tb) * 500; m["ok"] = miss <= 0; m["miss"] = miss
            if best is None or (miss, m["L"]) < best[0]: best = ((miss, m["L"]), net, m)
            if m["ok"]: break
            if st["ok"]: c += max(0, Tc - m["cov"]) + 1e-4; d -= max(0, m["det"] - Td) + 1e-4; b = max(0.0, b - max(0, m["cut"] - Tb) - 1e-4)
        k = 3.0 ** (turn + 1); kw = dict(w=w, start=st["state"], t0=0.15, t1=0.02, pen=(5000 * k, 1000 * k, 1000 * k, 1.05, 1.0), top=1e7)
    return best[1], best[2]
