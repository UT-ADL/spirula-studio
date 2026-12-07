"""Split factors of the held-row split (--init-ply-frozen-split, src/kernels/densify/FrozenSplit.cu: child long
size 0.6 x parent's, centres +- parent long size / 2.8 along the long axis): light passed straight down through a
sheet of held seeds, opacity 0.99, alpha = min(0.99, o g) cut below 1/255 (as sheet_light of the road_seed step of
the gsplat_tartu pipeline).
1. Uniform tiling (pitch 1, sigma 0.7): every row split 1-4 times -> worst point must stay <= the unsplit sheet (1.37 %).
2. Mixed tilings: in each of 4 rounds every row splits with probability 0.5 (8 random trials) -> worst point <= 2 %.
3. For reference: the exact half-tile cover (0.5, 1/2.8) and other factors (printed, not asserted).
Exit 1 on failure. CPU, about a minute.
"""
import sys
import numpy as np


def T_of(splats, X, Y, op=0.99):
    lt = np.zeros_like(X)
    for (x, y, sx, sy, ang) in splats:
        c, s = np.cos(ang), np.sin(ang)
        dx, dy = X - x, Y - y
        u, v = c * dx + s * dy, -s * dx + c * dy
        a = np.minimum(0.99, op * np.exp(-0.5 * (u * u / sx / sx + v * v / sy / sy)))
        lt += np.log1p(-np.where(a < 1 / 255, 0, a))
    return np.exp(lt)


def split(sp, lf, df):
    """The kernel's rule: split along the longer in-plane axis; long size x lf; centres +- df x long size."""
    x, y, sx, sy, ang = sp
    L, ax = (sx, ang) if sx >= sy else (sy, ang + np.pi / 2)
    ux, uy, d = np.cos(ax), np.sin(ax), df * L
    ch = (sx * lf, sy) if sx >= sy else (sx, sy * lf)
    return [(x + d * ux, y + d * uy, ch[0], ch[1], ang), (x - d * ux, y - d * uy, ch[0], ch[1], ang)]


def worst_mixed(lf, df, trials=8, rounds=4, seed=1):
    n = 12
    base = [(i, j, 0.7, 0.7, 0.0) for i in range(n) for j in range(n)]
    x = np.linspace(3.5, 7.5, 121)
    X, Y = np.meshgrid(x, x)
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(trials):
        sps = list(base)
        for _ in range(rounds):
            new = []
            for s in sps:
                new += split(s, lf, df) if rng.random() < 0.5 else [s]
            sps = new
        res.append(T_of(sps, X, Y).max())
    return max(res), T_of(base, X, Y).max()


def main():
    LF, DF = 0.6, 1 / 2.8
    n = 12
    base = [(i, j, 0.7, 0.7, 0.0) for i in range(n) for j in range(n)]
    x = np.linspace(3.5, 7.5, 121)
    X, Y = np.meshgrid(x, x)
    t0 = T_of(base, X, Y).max()
    ok = True
    for k in (1, 2, 3, 4):
        sps = list(base)
        for _ in range(k):
            sps = [c for s in sps for c in split(s, LF, DF)]
        t = T_of(sps, X, Y).max()
        print(f'uniform, every row split {k}x: worst point {100 * t:.2f} % (unsplit {100 * t0:.2f} %)')
        ok &= t <= t0 + 1e-9
    w, _ = worst_mixed(LF, DF)
    print(f'mixed tilings (lf {LF}, df {DF:.3f}): worst point {100 * w:.2f} % (limit 2 %)')
    ok &= w <= 0.02
    for lf, df in [(0.5, 1 / 2.8), (0.55, 1 / 2.8), (0.65, 1 / 2.8)]:
        print(f'  reference lf {lf}, df {df:.3f}: mixed worst {100 * worst_mixed(lf, df)[0]:.2f} %')
    print('PASS' if ok else 'FAIL')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
