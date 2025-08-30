# MLP trained to identify the parity of a (typically) sparse subset of
# the input dimensions. As in Barak et al 2022.

import torch
import torch.nn as nn
from tqdm.auto import tqdm
from .helpers import save_experiment, parser_from_defaults, Namespace

default_config = dict(
  # General
  seed = 667,
  #Dataset
  N_train=1000, # Train-set size
  N_test=5000, # Test-set size
  n_bits=40, # Number of input bits
  n_relevant=3, # Number of relevant bits
  # Model
  d_hidden=100, # Hidden neurons
  # Training
  batch_size=32, # Batch size (0 or None for full batch)
  n_epochs=1000,
  lr=0.1,
  weight_decay=0.001, # Weight decay
  wd_off_at=-1, # Epoch to turn off weight decay (-1 to never turn off)
  test_every=10, # How often to record test loss
  record_every=10, # How often to record train loss
  criterion="MSE", # str for argparse, but train_mlp_parities accepts callable.
  # Misc
  device="cpu" # Tends to be faster for small models/datasets.
)

# Hinge loss is:
# lambda output, target: (1-output*target).clamp(min=0).mean(),

# Architecture and dataset
class OneLayerNet(torch.nn.Module):
  def __init__(self, d_in, d_hidden):
    super().__init__()
    self.fc1 = torch.nn.Linear(d_in, d_hidden, bias=True)
    self.fc2 = torch.nn.Linear(d_hidden, 1, bias=False)

  def forward(self, x):
    return self.fc2(torch.relu(self.fc1(x)))

# +1 or -1
def sparse_parity_dataset(n_bits, relevant, n_samples, relevant_bits = None, device='cpu'):
  # relevant: int or list of int
  if isinstance(relevant, int):
    relevant_bits = torch.randperm(n_bits)[:relevant]
  else: # Assume iterable
    relevant_bits = torch.as_tensor(relevant)

  X = torch.randint(0, 2, (n_samples, n_bits)).float() * 2 - 1
  Y = X[:, relevant_bits].prod(dim=1).unsqueeze(1)

  return X.to(device), Y.to(device), relevant_bits

# Batch loader that shuffles data each epoch.
class BatchLoader:
  def __init__(self, X, Y, batch_size):
    self.X = X
    self.Y = Y
    self.batch_size = batch_size

  def __iter__(self):
    self.n_seen = 0 # Number of samples seen this epoch
    self.order = torch.randperm(len(self.X))
    return self

  def __next__(self):
    if self.n_seen >= len(self.X):
      raise StopIteration
    X_batch = self.X[self.order[self.n_seen:self.n_seen+self.batch_size]]
    Y_batch = self.Y[self.order[self.n_seen:self.n_seen+self.batch_size]]
    self.n_seen += self.batch_size
    return X_batch, Y_batch

def train_mlp_parities(**kwargs):
  # Namespace for .attr access
  config = Namespace(**(default_config | kwargs))
  # Unpack helpful variables
  n_epochs = config.n_epochs
  n_bits = config.n_bits
  N_train = config.N_train

  # Set random seed (all devices)
  torch.manual_seed(config.seed)

  # Device
  if config.device is None:
    device = torch.device(
      "cuda" if torch.cuda.is_available() else (
      "mps" if torch.backends.mps.is_available() else 
      "cpu" ))
  else:
    device = torch.device(config.device) # config.device: str or device.

  # Create dataset
  X_train, Y_train, rel_bits = sparse_parity_dataset(
    n_bits, config.n_relevant, N_train, device=device)
  X_test, Y_test, _ = sparse_parity_dataset(
    n_bits, rel_bits, config.N_test, device=device)

  # Batch loader
  batch_size = config.batch_size or N_train # Default to full batch if 0 or None
  batch_loader = BatchLoader(X_train, Y_train, batch_size)

  # Model
  model = OneLayerNet(n_bits, config.d_hidden).to(device)

  # Loss and optimiser
  if callable(config.criterion): # If callable, use it directly
    criterion = config.criterion
  elif config.criterion == "MSE":
    criterion = nn.MSELoss()
  elif config.criterion == "CE":
    criterion = nn.BCEWithLogitsLoss()
    # TODO: think carefully about how to use this.
  else:
    raise ValueError("For criterion, use a callable or 'MSE'/'CE'")

  optimiser = torch.optim.SGD(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

  # Progress bar (note miniters)
  epoch_iter = tqdm(range(n_epochs), total=n_epochs, unit=" epochs",
            unit_scale=True, unit_divisor=1000, dynamic_ncols=True, colour='green',leave=True, miniters=n_epochs/300, position=0)
  
  # Full batch training
  train_losses = []
  train_epochs = []

  test_losses = []
  test_epochs = []

  for epoch in epoch_iter:
    # Turn off weight decay if requested
    if epoch == config.wd_off_at:
      for param_group in optimiser.param_groups:
        param_group['weight_decay'] = 0

    # Train
    loss_train = 0 # Accumulate loss over the epoch
    for (Xb, Yb) in batch_loader:
      optimiser.zero_grad()
      output = model(Xb)
      batch_loss = criterion(output, Yb)
      batch_loss.backward()
      optimiser.step()
      loss_train += batch_loss.item()
    # Record average loss
    loss_train *= batch_size / N_train
    if epoch % config.record_every == 0:
      train_losses.append(loss_train)
      train_epochs.append(epoch)

    # Test loss
    if epoch % config.test_every == 0:
      with torch.no_grad():
        output_test = model(X_test)
        loss_test = criterion(output_test, Y_test)
        test_losses.append(loss_test.item())
        test_epochs.append(epoch)
      # Show initial loss:
      if epoch == 0:
        epoch_iter.set_description(f"(Init. L: {loss_test:.3e})")

    # Update progress bar (don't refresh)
    epoch_iter.set_postfix({
      "Train": f"{loss_train:.3e}",
      "Test": f"{loss_test.item():.3e}",
    }, refresh=False)
  
  
  # Save experiment
  save_experiment("mlp-sp", vars(config), {
    "train_losses": torch.tensor(train_losses),
    "train_epochs": torch.tensor(train_epochs),
    "test_losses": torch.tensor(test_losses),
    "test_epochs": torch.tensor(test_epochs)
  })

if __name__ == "__main__":
  # Parse command line arguments
  parser = parser_from_defaults(default_config)
  args = parser.parse_args()
  # Run the experiment
  train_mlp_parities(**vars(args))