import numpy as np
d = 2; sd = np.sqrt(d)
def run(a, c, mu, n):
    A = np.diag([c, mu]); x = np.array([1.0, 0.3]) * sd; ang = []
    for l in range(n):
        x = a * x + A @ (sd * x / np.linalg.norm(x))
        ang.append(abs(x[1] / x[0]))
    return np.array(ang)
for c, mu in [(1.0, 0.5), (1.0, -0.5), (2.0, 1.0), (1.0, 0.9)]:
    g = run(1.0, c, mu, 200000)
    slope = np.log(g[-1] / g[len(g)//10 - 1]) / np.log(10.0)
    print(f"a=1 c={c} mu={mu}: fitted power-law exponent {slope:.4f}  predicted (mu-c)/c = {(mu-c)/c:.4f}")
for a, c, mu in [(0.5, 1.0, 0.5), (0.9, 1.0, -3.0), (0.9, 1.0, 0.5), (0.5, 1.0, -2.5)]:
    g = run(a, c, mu, 400)
    k = 300 if g[300] > 1e-250 else int(np.argmax(g < 1e-200)) - 1
    rate = g[k] / g[k - 1]
    print(f"a={a} c={c} mu={mu}: asymptotic ratio {rate:.6f}  predicted |a+(1-a)mu/c| = {abs(a + (1-a)*mu/c):.6f}")
