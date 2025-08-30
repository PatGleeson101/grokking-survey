# MLP on modular addition (as in Kumar et al 2024, Gromov 2023)
import torch
import torch.nn as nn
from tqdm.auto import tqdm
from .helpers import save_experiment, parser_from_defaults, Namespace

# Default config # As in Kumar; Gromov doesn't provide parameters.
default_config = dict(
  p = 23, # Modulus
  d_hidden = 100, # Hidden layer size ('N' in Gromov)
  train_frac = 0.8, # 'alpha' in Gromov; same as Fig 2 in Kumar.
  seed = 235,
  criterion = "MSE", # "CE" or "MSE"
  lr = 100,
  n_epochs = 80000,
  record_every = 100,
  test_every = 100,
  device = "cpu", # CPU best for this setup.
)

# Biase-free MLP, but uses table lookup on integer inputs.
# This avoids one-hot encoding the (a,b) inputs.
class AdditionMLP(torch.nn.Module):
  def __init__(self, p, d_hidden, nonlin=lambda x: x**2):
    super().__init__()
    self.fcA = nn.Embedding(p, d_hidden)
    self.fcB = nn.Embedding(p, d_hidden)
    self.layer2 = nn.Linear(d_hidden, p, bias=False)

    self.p = p
    self.d_hidden = d_hidden
    self.nonlin = nonlin

    # Mean-field init as per Gromov eq.1-2
    # Embedding modules are standard normal by default,
    # but we include them here to be explicit.
    nn.init.normal_(self.fcA.weight, mean=0, std=1)
    nn.init.normal_(self.fcB.weight, mean=0, std=1)
    nn.init.normal_(self.layer2.weight, mean=0, std=1)
    
  def forward(self, a, b):
    # Scaling as in Gromov eq.1-2
    x = (self.fcA(a) + self.fcB(b))/(self.d_hidden**0.5)
    return self.layer2(self.nonlin(x))/self.p


# Full-batch GD on modular arithmetic
def train_mlp_ma(**config):
  config = Namespace(**(default_config | config))

  # Reproducible RNG
  if config.seed is not None:
    torch.manual_seed(config.seed)

  # Use GPU if no device specified
  if config.device is None:
    device = torch.device(
      "cuda" if torch.cuda.is_available() else (
      "mps" if torch.backends.mps.is_available() else 
      "cpu" ))
  else:
    device = torch.device(config.device) # config.device = str or device.

  # Set up model
  p = config.p
  model = AdditionMLP(p, config.d_hidden).to(device)

  # Generate dataset
  perm = torch.randperm(p*p)
  A = torch.arange(p).repeat(p)[perm].to(device)
  B = torch.arange(p).repeat_interleave(p)[perm].to(device)

  N_train = int(p*p*config.train_frac)
  A_train = A[:N_train]
  B_train = B[:N_train]
  A_test = A[N_train:]
  B_test = B[N_train:]
  Y_train = (A_train + B_train) % p
  Y_test = (A_test + B_test) % p
  
  # Loss and optimiser
  if config.criterion == "CE":
    criterion = nn.CrossEntropyLoss()
  elif config.criterion == "MSE":
    criterion = nn.MSELoss()
    # MSE requires one-hot encoding
    Y_train = nn.functional.one_hot(Y_train, num_classes=p).float().to(device)
    Y_test = nn.functional.one_hot(Y_test, num_classes=p).float().to(device)
  else:
    raise ValueError(f"Unknown criterion: {config.criterion}")

  optimiser = torch.optim.SGD(model.parameters(), lr=config.lr)

  # Progress bar
  n_epochs = config.n_epochs

  epoch_iter = tqdm(range(n_epochs), total=n_epochs, unit=" epochs",
          unit_scale=True, unit_divisor=1000, dynamic_ncols=True, colour='green', miniters=n_epochs/300,
          leave=True, desc="(Init. L: ?????)")
  
  # Full batch training
  train_losses = []
  train_epochs = []

  test_losses = []
  test_epochs = []

  for epoch in epoch_iter:
    optimiser.zero_grad()
    Y_pred = model(A_train, B_train) # (N_train, p)
    train_loss = criterion(Y_pred, Y_train) # Y_train is (N_train,)
    train_loss.backward()
    optimiser.step()
    # Record average loss
    if epoch % config.record_every == 0:
      train_losses.append(train_loss.item())
      train_epochs.append(epoch)
      # Initial train loss
      if epoch == 0:
        epoch_iter.set_description(f"(Init L: {train_loss:.3e})")
    
    # Update test loss occasionally
    if epoch % config.test_every == 0:
      with torch.no_grad():
        Y_test_pred = model(A_test, B_test) # (N_test, p)
        test_loss = criterion(Y_test_pred, Y_test)
        test_losses.append(test_loss.item())
        test_epochs.append(epoch)

    # Update progress bar (don't refresh)
    epoch_iter.set_postfix({
      "Train": f"{train_loss:.3e}",
      "Test": f"{test_loss:.3e}",
    }, refresh=False)

  # Finished training; return everything useful.
  save_experiment("mlp-ma", vars(config), {
    'train_losses': torch.tensor(train_losses),
    'train_epochs': torch.tensor(train_epochs),
    'test_losses': torch.tensor(test_losses),
    'test_epochs': torch.tensor(test_epochs),
  })

if __name__ == "__main__":
  parser = parser_from_defaults(default_config)
  args = parser.parse_args()
  train_mlp_ma(**vars(args))