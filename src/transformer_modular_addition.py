# Transformer on modular addition, as in Power et al 2022 and Nanda et al 2023.

import torch
from tqdm.auto import tqdm
# Custom imports:
from .helpers import cross_entropy_loss, save_experiment, parser_from_defaults, Namespace
from .transformer import ManyToOneTransformer

# Default arguments reflect Nanda et al 2023.
default_config = dict(
  # General
  seed=353253,
  # Dataset
  p=113, # Modulus
  train_frac=0.3, # Fraction of dataset to use as training data
  # Model
  n_layers=1,
  d_model=128,
  n_heads=4,
  d_mlp=512,
  use_layernorm=False,
  # Loss precision (default float64)
  ce32=False, # Use float32 for cross-entropy loss
  # Training
  n_epochs=75000,
  batch_size=0, # 0 = full batch
  lr=0.001,
  weight_decay=1,
  disable_wd=-1, # Epoch at which to disable weight decay (-1 = never)
  record_every=50,
  test_every=50,
  # Misc
  device=None # str, torch.device, or None for auto 
)

def train_tma(**kwargs):
  """
  Cross-entropy loss
  
  kwargs override default_config
  """
  # Namespace for .attr access
  config = Namespace(**(default_config | kwargs))

  # Unpack helpful config
  n_epochs = config.n_epochs
  p = config.p
  loss_prec = torch.float32 if config.ce32 else torch.float64
  
  # Device and seed
  torch.manual_seed(config.seed) # All devices

  if config.device is not None:
    device = torch.device(config.device)
  elif torch.cuda.is_available():
    device = torch.device("cuda")
  elif torch.backends.mps.is_available():
    device = torch.device("mps")
    loss_prec = torch.float32
    print("Warning: MPS doesn't support float64") # NOTE: could move loss to cpu
  else:
    device = torch.device("cpu")
  print(f"Using device: {device}")

  # Generate dataset (addition modulo P; <a> b <eq> c
  p = config.p
  A = torch.arange(p).repeat(p)
  B = torch.arange(p).repeat_interleave(p)
  C = (A + B) % p
  eq_token = torch.ones_like(A) * p # '=' is the token p; numbers are 0 to p-1.
  XY = torch.stack([A, B, eq_token, C], dim=1).long() # CELoss likes long.

  # Shuffle the dataset and move to device.
  perm = torch.randperm(p*p)
  XY = XY[perm].to(device)

  # Split into train and test sets
  N_train = int(p * p * config.train_frac)
  X_train = XY[:N_train, :-1] # (N_train, 3)
  Y_train = XY[:N_train, -1] # (N_train,)
  X_test = XY[N_train:, :-1]
  Y_test = XY[N_train:, -1]

  # Batch size for later (0 or None -> full batch)
  bs = config.batch_size or N_train

  # Init model
  model = ManyToOneTransformer(
    n_tokens=p + 1, # p numbers + 1 for '=' token
    n_layers=config.n_layers,
    d_model=config.d_model,
    n_heads=config.n_heads,
    d_mlp=config.d_mlp,
    use_layernorm=config.use_layernorm
  ).to(device)

  optimiser = torch.optim.AdamW(
    model.parameters(),
    lr=config.lr,
    weight_decay=config.weight_decay,
    betas=(0.9, 0.98)
  )

  # Linear learning rate warmup over the first 10 updates
  scheduler = torch.optim.lr_scheduler.LambdaLR(optimiser, lambda step: min(step/10, 1))

  # Progress bar
  epoch_iter = tqdm(range(n_epochs), total=n_epochs, unit=" epochs",
            unit_scale=True, unit_divisor=1000, dynamic_ncols=True, colour='green',leave=True, miniters=n_epochs/300,maxinterval=float("inf"), position=0)

  # Track losses
  train_losses = []
  train_epochs = []
  test_losses = []
  test_epochs = []

  # Full-batch training
  for epoch in epoch_iter:
    # Disable weight decay after a certain epoch
    if config.disable_wd is not None and epoch == config.disable_wd:
      for param_group in optimiser.param_groups:
        param_group['weight_decay'] = 0
    
    # Train (batched and re-shuffled)
    perm = torch.randperm(N_train)
    X_train, Y_train = X_train[perm], Y_train[perm]
    epoch_loss = 0.0
    for (Xb,Yb) in zip(X_train.split(bs), Y_train.split(bs)):
      optimiser.zero_grad()
      Y_pred = model(Xb)#[:,-1,:] # (N_train, p) # Last token only
      batch_loss = cross_entropy_loss(Y_pred, Yb, precision=loss_prec) # Y_train is (N_train,)
      batch_loss.backward()
      optimiser.step()
      epoch_loss += batch_loss.item() * Xb.shape[0] #Total batch loss

    # Average loss
    epoch_loss /= N_train
    
    # LR scheduler
    scheduler.step()

    # Occasionally record average loss
    if epoch % config.record_every == 0:
      train_losses.append(epoch_loss)
      train_epochs.append(epoch)
      # Initial train loss
      if epoch == 0:
        epoch_iter.set_description(f"(Init L: {epoch_loss:.3e})")
    
    # Update test loss occasionally
    if epoch % config.test_every == 0:
      with torch.no_grad():
        Y_test_pred = model(X_test)#[:,-1,:] # (N_test, p) # Last token only
        test_loss = cross_entropy_loss(Y_test_pred, Y_test, precision=loss_prec).item()
        test_losses.append(test_loss)
        test_epochs.append(epoch)

    # Update progress bar (occasionally; note refresh=False)
    epoch_iter.set_postfix({
      "Train": f"{epoch_loss:.3e}",
      "Test": f"{test_loss:.3e}",
    }, refresh=False)

  # Save
  save_experiment("tma", vars(config), {
    'train_losses': torch.tensor(train_losses),
    'train_epochs': torch.tensor(train_epochs),
    'test_losses': torch.tensor(test_losses),
    'test_epochs': torch.tensor(test_epochs),
  })

if __name__ == "__main__":
  parser = parser_from_defaults(default_config)
  args = parser.parse_args()
  train_tma(**vars(args))