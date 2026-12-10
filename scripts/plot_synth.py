import matplotlib.pyplot as plt
import numpy as np

from ml_model_audit.synth import generate, generate_binary

x, y = generate()
xb, p, label = generate_binary()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.scatter(x, y, s=10)
ax1.set_title("generate(): linear with noise")
ax1.set_xlabel("x")
ax1.set_ylabel("y")

order = np.argsort(xb)
ax2.scatter(xb, label, s=10, alpha=0.6, label="observed label (0/1)")
ax2.plot(xb[order], p[order], color="red", label="true probability p")
ax2.set_title("generate_binary(): labels and true p")
ax2.set_xlabel("x")
ax2.set_ylabel("label / probability")
ax2.legend()

fig.tight_layout()
fig.savefig("scripts/synth_plots.png", dpi=120)
plt.show()
