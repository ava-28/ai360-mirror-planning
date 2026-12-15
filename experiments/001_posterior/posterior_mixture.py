import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

L = 10.0
sigma_y = 0.02
x_true = np.array([5.0, 6.0])

m1 = np.array([2.0, 7.2])
m2 = np.array([8.0, 4.8])
s2 = 0.25  # Sigma = s2 * I


def H(u, v):
    return np.arctan(v / (20 - u))


def gauss2d(U, V, m, s2):
    return np.exp(-((U - m[0]) ** 2 + (V - m[1]) ** 2) / (2 * s2)) / (2 * np.pi * s2)


y = H(*x_true) + sigma_y * rng.standard_normal()

n = 400
us = np.linspace(0, L, n)
vs = np.linspace(0, L, n)
U, V = np.meshgrid(us, vs)
du = us[1] - us[0]
dv = vs[1] - vs[0]

lik = np.exp(-(y - H(U, V)) ** 2 / (2 * sigma_y**2))

prior_flat = np.full_like(U, 1 / L**2)
comp1 = 0.5 * gauss2d(U, V, m1, s2)
comp2 = 0.5 * gauss2d(U, V, m2, s2)
prior_mix = comp1 + comp2


def normalize(p):
    return p / (p.sum() * du * dv)


post_flat = normalize(prior_flat * lik)
post_mix = normalize(prior_mix * lik)

# posterior weight of each prior component
z1 = (comp1 * lik).sum()
z2 = (comp2 * lik).sum()
w1, w2 = z1 / (z1 + z2), z2 / (z1 + z2)


def summary(post):
    w = post * du * dv
    mu = np.array([(w * U).sum(), (w * V).sum()])
    sd = np.sqrt([(w * (U - mu[0]) ** 2).sum(), (w * (V - mu[1]) ** 2).sum()])
    i, j = np.unravel_index(post.argmax(), post.shape)
    return mu, sd, np.array([us[j], vs[i]])


def density_at(p, x):
    j = np.abs(us - x[0]).argmin()
    i = np.abs(vs - x[1]).argmin()
    return p[i, j]


print(f"y = {y:.4f} rad\n")
for name, post in [("uniform prior", post_flat), ("mixture prior", post_mix)]:
    mu, sd, xmap = summary(post)
    print(name)
    print(f"  MAP        = ({xmap[0]:.2f}, {xmap[1]:.2f})")
    print(f"  post mean  = ({mu[0]:.2f}, {mu[1]:.2f})")
    print(f"  post std   = ({sd[0]:.2f}, {sd[1]:.2f})")
    print(f"  p(x0* | y) = {density_at(post, x_true):.3g}")
print(f"\nP(component 1 | y) = {w1:.3f}")
print(f"P(component 2 | y) = {w2:.3f}")

ray_u = np.linspace(0, L, 200)
ray_v = np.tan(y) * (20 - ray_u)
keep = (ray_v >= 0) & (ray_v <= L)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
panels = [
    (normalize(prior_mix), r"mixture prior $p_0(x_0)$"),
    (post_flat, r"$p(x_0 \mid y)$, uniform prior"),
    (post_mix, r"$p(x_0 \mid y)$, mixture prior"),
]
for ax, (img, title) in zip(axes, panels):
    im = ax.imshow(img, origin="lower", extent=[0, L, 0, L], cmap="viridis", aspect="equal")
    ax.plot(ray_u[keep], ray_v[keep], "w--", lw=1, label="H(x) = y")
    ax.plot(*x_true, "r*", ms=14, label="true $x_0^*$")
    ax.plot(*m1, "w+", ms=10, mew=2)
    ax.plot(*m2, "w+", ms=10, mew=2, label="$m_1, m_2$")
    ax.set_xlabel("u")
    ax.set_ylabel("v")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
axes[0].legend(loc="upper right", fontsize=8)

fig.suptitle(f"Experiment 001b: mixture prior, y = {y:.4f}, "
             f"P(k=1|y) = {w1:.2f}, P(k=2|y) = {w2:.2f}")
fig.tight_layout()
fig.savefig("exp001b_mixture_prior.png", dpi=150)
plt.show()
