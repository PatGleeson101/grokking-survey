# Two-layer transformer on modular addition, as in Power et al 2022.

# Differences from the actual experiment in Power et al:
# 1. No <op> token
# 2. Last layer masks out the last token (CHECK??)

from .helpers import parser_from_defaults
from .transformer_modular_addition import train_tma, default_config as nanda_config

# Updated config to match Power et al 2022.
default_config = nanda_config | dict(
  n_layers=2,
  p=97,
  train_frac=0.5,
  use_layernorm=True,
  lr=1e-3,
  weight_decay=1,
  n_epochs=30000,
  batch_size=512,
  record_every=1,
  test_every=1
)

if __name__ == "__main__":
  parser = parser_from_defaults(default_config)
  args = parser.parse_args()
  train_tma(**vars(args))
