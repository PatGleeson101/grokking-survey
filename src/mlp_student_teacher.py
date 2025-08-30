# MLP student-teacher task. Based on Liu et al 2022
# (https://github.com/KindXiaoming/Omnigrok/blob/main/teacher-student/grokking/regression_grokking.ipynb) 

import torch
import torch.nn as nn
from tqdm.auto import tqdm # Works with both Jupyter and terminal
from .helpers import parser_from_defaults, Namespace, save_experiment

# The default config reproduces Fig 2b top middle from the Omnigrok paper.
default_config = dict(
  # General
  seed=3531,
  # Model (always depth 3)
  d_in=5,
  d_out=5,
  d_hidden=100,
  alpha=2.0, # Student initialisation scale
  # Dataset
  n_train=100,
  n_test=100,
  threshold=1e-3, # Accuracy threshold
  # Training
  n_epochs=int(1e5),
  lr=3e-4,
  weight_decay=0.05,
  # Misc
  record_every=100,
  test_every=100
  # Runs on CPU because the dataset is so small.
)

class MLP(nn.Module):
  def __init__(self, d_in, d_hidden, d_out, alpha=1.0):
    super().__init__()
    # Initialize layers
    self.linear1 = nn.Linear(d_in, d_hidden)
    self.linear2 = nn.Linear(d_hidden, d_hidden)
    self.linear3 = nn.Linear(d_hidden, d_out)
    # Rescale the weights and biases by alpha
    for layer in [self.linear1, self.linear2, self.linear3]:
      layer.weight.data *= alpha
      layer.bias.data *= alpha

  def forward(self, x):
    x = torch.tanh(self.linear1(x))
    x = torch.tanh(self.linear2(x))
    x = self.linear3(x)
    return x


# Now main training function
def train_mlp_student_teacher(**kwargs):
  #args = {k:v for k,v in args.items() if v is not None} # Remove None args
  config = Namespace(**(default_config | kwargs)) # Override defaults

  # Unpack frequently-used arguments
  d_in, n_train, n_test = config.d_in, config.n_train, config.n_test
  n_train, n_test, n_epochs = config.n_train, config.n_test, config.n_epochs

  # Reproducibility (seed all devices)
  if config.seed is not None:
    torch.manual_seed(config.seed)
  
  # Initialise models
  student = MLP(d_in, config.d_hidden, config.d_out, alpha=config.alpha)
  teacher = MLP(d_in, config.d_hidden, config.d_out, alpha=1.0)

  # Initialise dataset
  X_train = torch.randn(n_train, d_in)
  Y_train = teacher(X_train).detach() # Don't need gradients.
  X_test = torch.randn(n_test, d_in)
  Y_test = teacher(X_test).detach()

  # Training
  optimiser = torch.optim.AdamW(student.parameters(), lr=config.lr, weight_decay=config.weight_decay)

  # Progress bar
  epoch_iter = tqdm(range(n_epochs), total=n_epochs, unit=" epochs",
        unit_scale=True, unit_divisor=1000, dynamic_ncols=True, colour='green',
        leave=True, miniters=n_epochs/300)

  # Full batch training
  train_losses = []
  train_accs = []
  train_epochs = []

  test_losses = []
  test_accs = []
  test_epochs = []

  for epoch in epoch_iter:
    optimiser.zero_grad()
    Y_pred = student(X_train)
    train_loss_vec = torch.mean( (Y_pred-Y_train)**2, dim=1)
    # NOTE: threshold is thus on the *mean over dimensions*, as per Omnigrok's
    # code.
    train_acc = torch.sum(train_loss_vec < config.threshold) / n_train
    train_loss = torch.mean(train_loss_vec)
    train_loss.backward()
    optimiser.step()
    # Record train performance
    if epoch % config.record_every == 0:
      train_accs.append(train_acc.item())
      train_losses.append(train_loss.item())
      train_epochs.append(epoch)

    # Test performance
    if epoch % config.test_every == 0:
      with torch.no_grad():
        Y_test_pred = student(X_test)
        test_loss_vec = torch.mean( (Y_test_pred-Y_test)**2, dim=1)
        test_acc = torch.sum(test_loss_vec < config.threshold) / n_test
        test_loss = torch.mean(test_loss_vec)
        test_accs.append(test_acc.item())
        test_losses.append(test_loss.item())
        test_epochs.append(epoch)

    # Update progress bar
    epoch_iter.set_postfix({
      "Train": f"{train_loss.item():.3e}",
      "Test": f"{test_loss.item():.3e}",
    }, refresh=False)

  # Save experiment
  save_experiment("mlp-st", vars(config), {
    "train_losses": torch.tensor(train_losses),
    "train_accs": torch.tensor(train_accs),
    "train_epochs": torch.tensor(train_epochs),
    "test_losses": torch.tensor(test_losses),
    "test_accs": torch.tensor(test_accs),
    "test_epochs": torch.tensor(test_epochs),
  })

# For default arguments, see default_args.
if __name__ == "__main__":
  # Parse command line arguments
  parser = parser_from_defaults(default_config)
  args = parser.parse_args()
  # Train model
  train_mlp_student_teacher(**vars(args))