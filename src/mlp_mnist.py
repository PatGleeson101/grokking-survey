# MLP trained to classify MNIST digits. Based on Liu et al 2022
# (https://github.com/KindXiaoming/Omnigrok/blob/main/mnist/grokking/mnist-grokking.ipynb)
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from tqdm.auto import tqdm
# Custom imports
from .helpers import Namespace, save_experiment, parser_from_defaults

# Same default params as Omnigrok (see their code, and their appendix A)
default_config = dict(
  # General
  seed=0,
  # Model (always depth 3)
  width=200,
  init_scale=8.0, # Initial parameters scaled by this factor
  # Dataset
  N_train=1000, # Number of training examples
  # Training
  n_epochs = 100000,
  batch_size=200,
  weight_decay=0.01,
  lr=1e-3,
  # Misc
  device=None # None = auto-select
)

# Batch loader (shuffles data)
class BatchLoader:
  def __init__(self, X, Y, batch_size):
    self.X = X
    self.Y = Y
    self.batch_size = batch_size

  def __iter__(self):
    self.n_seen = 0 # Number of samples seen this epoch
    self.order = torch.randperm(len(self.X)).to(self.X.device)
    return self

  def __next__(self):
    if self.n_seen >= len(self.X):
      raise StopIteration
    X_batch = self.X[self.order[self.n_seen:self.n_seen+self.batch_size]]
    Y_batch = self.Y[self.order[self.n_seen:self.n_seen+self.batch_size]]
    self.n_seen += self.batch_size
    return X_batch, Y_batch

# MSE between output probabilities and labels.
# It's strange to do classification without softmax,
# but that's what Omnigrok does.
def label_mse(pred, labels):
  return F.mse_loss(pred, F.one_hot(labels, num_classes=pred.shape[1]).to(pred.dtype))

# Main training function
def train_mlp_mnist(**kwargs):
  # Config (kwargs override defaults)
  config = Namespace(**(default_config | kwargs))
  # Unpack useful variables
  width = config.width
  n_epochs = config.n_epochs

  # Seed
  if config.seed is not None:
    torch.manual_seed(config.seed)

  # dtype
  torch.set_default_dtype(torch.float32)

  # Device
  if config.device is not None:
    device = torch.device(config.device)
  elif torch.cuda.is_available():
    device = torch.device("cuda")
  elif torch.backends.mps.is_available():
    device = torch.device("mps")
  else:
    device = torch.device("cpu")

  print(f"Using device: {device}", flush=True)
  if device.type == "cpu":
    print(f"Available CPU threads: {torch.get_num_threads()}", flush=True)

  # Download dataset
  print("Prepping MNIST dataset...", flush=True)
  train_all = torchvision.datasets.MNIST(root="./datasets", train=True, 
    transform=torchvision.transforms.ToTensor(), download=True)
  test = torchvision.datasets.MNIST(root="./datasets", train=False, 
    transform=torchvision.transforms.ToTensor(), download=True)
  
  # Get first N_train examples
  train = torch.utils.data.Subset(train_all, range(config.N_train))

  # Convert to in-memory tensor datasets
  X_train = torch.stack([x.flatten() for x, _ in train]).to(device)
  Y_train = torch.tensor([y for _, y in train]).to(device)
  X_test = torch.stack([x.flatten() for x, _ in test]).to(device)
  Y_test = torch.tensor([y for _, y in test]).to(device).to(device)

  # Batch loader for train set
  train_loader = BatchLoader(X_train, Y_train, config.batch_size)

   # Create MLP
  model = nn.Sequential(
    #nn.Flatten(), # Flatten all except batch dimension (obsolete)
    nn.Linear(28*28, width), # bias=True by default
    nn.ReLU(),
    nn.Linear(width, width),
    nn.ReLU(),
    nn.Linear(width, width),
    nn.ReLU(),
    nn.Linear(width, 10)
  ).to(device)

  # Initialise weights
  for p in model.parameters():
    p.data *= config.init_scale # No grad for this

  criterion = label_mse

  # Optimiser
  optimiser = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

  #optimiser = getattr(torch.optim, config.optimiser)(
  #  model.parameters(), lr=config.lr, weight_decay=config.weight_decay)

  # Records
  record_every = 100
  test_every = 100

  train_losses = []
  train_accs = []
  train_epochs = []

  test_losses = []
  test_accs = []
  test_epochs = []

  epoch_iter = tqdm(range(n_epochs), total=n_epochs, unit=" epochs",
            unit_scale=True, unit_divisor=1000, dynamic_ncols=True, colour='green', leave=True, miniters=n_epochs/300)

  print("Training MLP on MNIST...")
  # Loop
  for epoch in epoch_iter:
    epoch_loss, epoch_acc = 0, 0
    for Xb, Yb in train_loader:
      optimiser.zero_grad()
      Ypred = model(Xb) # (batch_size, 10)
      train_loss = criterion(Ypred, Yb) # (batch_size, 10)
      train_loss.backward()
      optimiser.step()
      epoch_loss += train_loss.item() # Batch-mean
      epoch_acc += (Ypred.argmax(dim=1) == Yb).float().sum().item() # Batch-sum

    # Average over epoch
    epoch_loss *= config.batch_size/config.N_train
    epoch_acc /= config.N_train

    # Record average loss and acc
    if epoch % record_every == 0:
      train_losses.append(epoch_loss)
      train_epochs.append(epoch)
      train_accs.append(epoch_acc)
    
    # Update test loss occasionally
    if epoch % test_every == 0:
      with torch.no_grad():
        Y_test_pred = model(X_test) # (N_test, p)
        test_loss = criterion(Y_test_pred, Y_test)
        test_losses.append(test_loss.item())
        test_epochs.append(epoch)
        test_acc = (Y_test_pred.argmax(dim=1) == Y_test).float().mean().item()
        test_accs.append(test_acc)

    # Update progress bar
    epoch_iter.set_postfix({
      "Train": f"{epoch_loss:.3e}",
      "Test": f"{test_loss:.3e}",
    }, refresh=False)

  # Save experiment
  save_experiment("mlp-mnist", vars(config),{
    "train_losses": torch.tensor(train_losses),
    "train_accs": torch.tensor(train_accs),
    "train_epochs": torch.tensor(train_epochs),
    "test_losses": torch.tensor(test_losses),
    "test_accs": torch.tensor(test_accs),
    "test_epochs": torch.tensor(test_epochs),
  })

if __name__ == "__main__":
  # Parse command line arguments
  parser = parser_from_defaults(default_config)
  args = parser.parse_args()
  # Run experiment
  train_mlp_mnist(**vars(args))