"""The smallest useful ounce script. Needs nothing but ounce itself.

    python examples/quickstart.py
    ounce ls
    ounce plot -m loss
"""

import math
import random

import ounce

run = ounce.init(project="quickstart", config={"lr": 0.05, "decay": 0.01})

loss = 2.0
for step in range(500):
    loss = loss * (1 - run.config.lr) + random.random() * 0.02
    run.log({"loss": loss, "lr": run.config.lr * math.exp(-run.config.decay * step)})
    if step % 100 == 99:
        run.event(f"reached step {step + 1}", loss=round(loss, 4))

run.summary["final_loss"] = loss
run.finish()
