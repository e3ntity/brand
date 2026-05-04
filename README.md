# brand

> Reinforcement learning for Rust.

`brand` is a reinforcement learning library written in Rust, designed to be backend-agnostic over modern Rust ML frameworks (Burn, Candle, ...). It provides the algorithms, abstractions, and training infrastructure to build, train, and deploy RL agents: from classic control to large-scale distributed training.

## Status

**Early development.** APIs will change. Not yet on crates.io as a stable release.

## Why brand?

- **Backend-agnostic.** Generic over the underlying tensor framework. Swap Burn for Candle (or vice versa) without rewriting your agent.
- **Rust-native.** Zero-cost abstractions, fearless concurrency for vectorized environments, and a single binary for deployment.
- **Built for both research and production.** Clean algorithm implementations you can read, plus the infrastructure to scale them.
- **First-class environments.** Native Rust environment trait, with adapters for Gymnasium-compatible environments.

## Planned algorithms

- [ ] DQN, Double DQN, Dueling DQN
- [ ] TRPO
- [ ] PPO
- [ ] SAC
- [ ] DDPG, TD3
- [ ] Distributional RL (C51, QR-DQN, IQN, DPPO)
- [ ] Model-based methods (MCTS, MuZero-style)

## Quick example (planned API)

```rust
use brand::prelude::*;
use brand::algorithms::Ppo;
use brand::envs::CartPole;

fn main() -> Result {
    let env = CartPole::new();
    let agent = Ppo::builder()
        .hidden_sizes(&[64, 64])
        .learning_rate(3e-4)
        .build(&env)?;

    let trainer = Trainer::new(agent, env)
        .total_steps(1_000_000)
        .num_envs(8);

    trainer.train()?;
    Ok(())
}
```
