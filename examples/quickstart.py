"""The smallest useful ounce script. Needs nothing but ounce itself.

    python examples/quickstart.py
    ounce ls
    ounce plot -m loss
"""

import math
import random

import ounce

# total_steps is optional: with it, `ounce ls` shows how far along the run
# is and how long it has left.
run = ounce.init(project="quickstart", config={"lr": 0.05, "decay": 0.01}, total_steps=500)

loss = 2.0
for step in range(500):
    loss = loss * (1 - run.config.lr) + random.random() * 0.02
    run.log({"loss": loss, "lr": run.config.lr * math.exp(-run.config.decay * step)})
    if step % 100 == 99:
        run.event(f"reached step {step + 1}", loss=round(loss, 4))
        print(f"step {step + 1}: loss {loss:.4f}")  # kept too: read it with `ounce logs`
    if run.should_stop():  # someone ran `ounce stop`
        break

run.summary["final_loss"] = loss
run.finish()
