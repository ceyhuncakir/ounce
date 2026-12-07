//! Record a handful of simulated training runs, to have something to look at.
//!
//! ```text
//! cargo run -p ounce --example demo            # writes ./.ounce
//! cargo run -p ounce --example demo -- /tmp/x  # writes /tmp/x
//! ounce ls
//! ```

// The simulated weights are `f32`, as real ones are; the numbers they are
// made from are `f64`.
#![allow(clippy::cast_possible_truncation)]

use std::time::Duration;

use ounce::{ArtifactOptions, Level, TensorStats};
use serde_json::json;

/// A small deterministic random number generator, so the demo needs no
/// dependencies and always produces the same curves.
struct Rng(u64);

impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn normal(&mut self) -> f64 {
        let (u, v) = (self.uniform().max(1e-12), self.uniform());
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

struct Plan {
    name: &'static str,
    lr: f64,
    batch_size: u64,
    optimizer: &'static str,
    steps: u64,
    /// Step at which training blows up, if it does.
    diverges_at: Option<u64>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let store = std::env::args().nth(1);
    let plans = [
        Plan {
            name: "baseline",
            lr: 1e-3,
            batch_size: 64,
            optimizer: "adam",
            steps: 1500,
            diverges_at: None,
        },
        Plan {
            name: "big-batch",
            lr: 1e-3,
            batch_size: 256,
            optimizer: "adam",
            steps: 1500,
            diverges_at: None,
        },
        Plan {
            name: "sgd",
            lr: 1e-2,
            batch_size: 64,
            optimizer: "sgd",
            steps: 1500,
            diverges_at: None,
        },
        Plan {
            name: "lr-too-high",
            lr: 0.5,
            batch_size: 64,
            optimizer: "sgd",
            steps: 1500,
            diverges_at: Some(420),
        },
    ];

    let scratch = std::env::temp_dir().join(format!("ounce-demo-{}", std::process::id()));
    std::fs::create_dir_all(&scratch)?;

    for (seed, plan) in plans.iter().enumerate() {
        let mut rng =
            Rng(0x9E37_79B9_7F4A_7C15 ^ (seed as u64 + 1).wrapping_mul(0xA24B_AED4_963E_E407));
        let mut init = ounce::init("demo")
            .name(plan.name)
            .config(json!({
                "lr": plan.lr,
                "batch_size": plan.batch_size,
                "optimizer": plan.optimizer,
                "model": {"layers": [784, 128, 10], "activation": "relu"},
            }))
            .tag(plan.optimizer)
            .total_steps(plan.steps)
            // The demo is over in a blink; sample the system quickly so it
            // has something to show.
            .system_interval(Some(Duration::from_millis(100)));
        if let Some(dir) = &store {
            init = init.store(dir);
        }
        let run = init.start()?;
        run.event(Level::Info, "training started");

        // Made-up but plausible: Adam gets going faster than SGD, a larger
        // batch takes more steps but is less noisy, and SGD settles higher.
        let adam = plan.optimizer == "adam";
        let batches = 64.0 / plan.batch_size as f64;
        let speed = (plan.lr.log10() + 4.0) * if adam { 1.4 } else { 0.3 } * batches.powf(0.35);
        let floor = 0.02 + batches * 0.00625 + if adam { 0.0 } else { 0.05 };
        let noise = 0.04 * batches.sqrt();
        let mut best_acc: f64 = 0.0;
        let mut weights: Vec<f32> = (0..20_000).map(|_| (rng.normal() * 0.05) as f32).collect();

        for step in 0..plan.steps {
            let progress = step as f64 / 300.0 * speed;
            let mut loss = floor
                + 2.3 * (-progress).exp()
                + rng.normal().abs() * noise * (-progress * 0.3).exp();
            if let Some(at) = plan.diverges_at {
                if step >= at {
                    loss *= ((step - at) as f64 * 0.35).exp();
                }
                if step >= at + 25 {
                    run.log_at(step, [("train/loss", f64::NAN)]);
                    run.event_with(Level::Error, "loss is NaN, stopping", json!({"step": step}));
                    run.fail("loss diverged to NaN")?;
                    break;
                }
            }
            let acc = (1.0 - loss / 2.4).clamp(0.0, 1.0);
            let lr = plan.lr
                * 0.5
                * (1.0 + (std::f64::consts::PI * step as f64 / plan.steps as f64).cos());
            run.log_at(step, [("train/loss", loss), ("train/acc", acc), ("lr", lr)]);

            // Weights drift and spread as training goes on; gradients shrink.
            for w in weights.iter_mut().step_by(7) {
                *w += (rng.normal() * 0.004 * plan.lr.sqrt() * 30.0) as f32;
            }
            if step % 100 == 0 {
                run.log_tensor("fc1.weight", "weight", &weights);
                let scale = 0.02 * (-progress * 0.5).exp() + 0.001;
                let grads: Vec<f32> = (0..20_000).map(|_| (rng.normal() * scale) as f32).collect();
                run.log_tensor_stats(
                    "fc1.weight",
                    "grad",
                    vec![128, 784],
                    TensorStats::from_f32(&grads, ounce::DEFAULT_BINS),
                    None,
                );
            }

            if step % 150 == 149 {
                let val_loss = loss * 1.08 + 0.01;
                let val_acc = (1.0 - val_loss / 2.4).clamp(0.0, 1.0);
                run.log_at(step, [("val/loss", val_loss), ("val/acc", val_acc)]);
                // A Rust program hands over what it prints itself; the
                // Python package does this for everything printed.
                run.write_output(
                    false,
                    format!(
                        "epoch {}: val loss {val_loss:.4}, val acc {val_acc:.3}\n",
                        step / 150
                    ),
                );
                run.event_with(
                    Level::Info,
                    format!("epoch {} done", step / 150),
                    json!({"val_acc": (val_acc * 1e4).round() / 1e4}),
                );
                if val_acc > best_acc {
                    best_acc = val_acc;
                    let checkpoint = scratch.join("model.bin");
                    let bytes: Vec<u8> = weights.iter().flat_map(|w| w.to_le_bytes()).collect();
                    std::fs::write(&checkpoint, bytes)?;
                    run.log_artifact(
                        &checkpoint,
                        ArtifactOptions::named("model")
                            .kind("model")
                            .alias("best")
                            .metadata(json!({"val_acc": val_acc})),
                    )?;
                }
            }
            if step == plan.steps / 2 {
                run.event_with(Level::Warn, "learning rate halved", json!({"lr": lr}));
            }
            // Spread the run over a little wall time so charts against time
            // and the system samples have something to show.
            if step % 250 == 0 {
                std::thread::sleep(Duration::from_millis(60));
            }
        }
        if run.is_active() {
            let mut summary = serde_json::Map::new();
            summary.insert("best_val_acc".to_owned(), json!(best_acc));
            run.update_summary(summary);
            run.finish()?;
        }
        println!("{:<12} {}  {}", plan.name, run.id(), run.dir().display());
    }
    std::fs::remove_dir_all(&scratch)?;
    Ok(())
}
