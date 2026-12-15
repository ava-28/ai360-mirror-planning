import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

L = 10.0
sigma_y = 0.02  # radians
x_true = np.array([5.0, 6.0])


def H(u, v):
    return np.arctan(v / (20 - u))


# observation
y = H(*x_true) + sigma_y * rng.standard_normal()

# grid over [0, L]^2
n = 400
us = np.linspace(0, L, n)
vs = np.linspace(0, L, n)
U, V = np.meshgrid(us, vs)

# uniform prior, so the posterior is just the normalized likelihood
log_prior = np.zeros_like(U)
log_lik = -(y - H(U, V)) ** 2 / (2 * sigma_y**2)
log_post = log_prior + log_lik

post = np.exp(log_post - log_post.max())
du = us[1] - us[0]
dv = vs[1] - vs[0]
post /= post.sum() * du * dv

# summaries
i, j = np.unravel_index(post.argmax(), post.shape)
x_map = np.array([us[j], vs[i]])
w = post * du * dv
mean_u = (w * U).sum()
mean_v = (w * V).sum()
std_u = np.sqrt((w * (U - mean_u) ** 2).sum())
std_v = np.sqrt((w * (V - mean_v) ** 2).sum())

print(f"y          = {y:.4f} rad  (noise-free H = {H(*x_true):.4f})")
print(f"true x0    = ({x_true[0]:.2f}, {x_true[1]:.2f})")
print(f"MAP        = ({x_map[0]:.2f}, {x_map[1]:.2f})")
print(f"post mean  = ({mean_u:.2f}, {mean_v:.2f})")
print(f"post std   = ({std_u:.2f}, {std_v:.2f})")

# every point on the ray v = tan(y) (20 - u) explains y exactly
ray_u = np.linspace(0, L, 200)
ray_v = np.tan(y) * (20 - ray_u)
keep = (ray_v >= 0) & (ray_v <= L)

fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

ax = axes[0]
im = ax.imshow(post, origin="lower", extent=[0, L, 0, L], cmap="viridis", aspect="equal")
ax.plot(ray_u[keep], ray_v[keep], "w--", lw=1, label="H(x) = y")
ax.plot(*x_true, "r*", ms=14, label="true $x_0^*$")
ax.plot(*x_map, "wx", ms=9, mew=2, label="MAP")
ax.plot(mean_u, mean_v, "o", mfc="none", mec="orange", ms=9, mew=2, label="post. mean")
ax.set_xlabel("u")
ax.set_ylabel("v")
ax.set_title(r"$p(x_0 \mid y)$")
ax.legend(loc="upper left", fontsize=8)
fig.colorbar(im, ax=ax, fraction=0.046)

ax = axes[1]
ax.plot(us, post.sum(axis=0) * dv)
ax.axvline(x_true[0], color="r", ls=":")
ax.set_xlabel("u")
ax.set_title(r"marginal $p(u \mid y)$")

ax = axes[2]
ax.plot(vs, post.sum(axis=1) * du)
ax.axvline(x_true[1], color="r", ls=":")
ax.set_xlabel("v")
ax.set_title(r"marginal $p(v \mid y)$")

fig.suptitle(f"Experiment 001: y = {y:.4f}, $\\sigma_y$ = {sigma_y}")
fig.tight_layout()
fig.savefig("exp001_posterior.png", dpi=150)
plt.show()