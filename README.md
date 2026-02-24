# takopi-kimi

Kimi Code CLI engine plugin for [Takopi](https://github.com/kaiships/takopi).

## Installation

```sh
pip install takopi-kimi
```

Requires [Kimi Code CLI](https://github.com/MoonshotAI/kimi-cli) to be installed and configured.

## Configuration

In `takopi.toml`:

```toml
[kimi]
model = "kimi-k2.5"          # optional model override
extra_args = ["--thinking"]   # optional extra CLI flags
```

## Usage

Use `/agent kimi` in your transport to route messages to Kimi.
