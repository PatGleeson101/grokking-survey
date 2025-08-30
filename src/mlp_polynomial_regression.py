"""
MLP on polynomial regression, as in Kumar et al 2024.

Model:
- A two-layer MLP with readout weights fixed to 1.
- The nonlinearity is phi(h) = h + (epsilon * h^2) / 2.
- The network output is scaled by alpha/N.

Data:
- Input dimension D.
- P input examples, sampled from N(0, 1/D)
- Target function y(x) = 0.5 (beta.x)^2 where beta ~ N(0,1)
  is a random coefficient vector [see Kumar's code].
"""

import torch
import torch.nn as nn
from tqdm.auto import tqdm
from .helpers import Namespace, save_experiment, parser_from_defaults

default_config = dict(
  seed = 5,
  n_train = 550, # 'P' in Kumar paper
  n_test = 1000, # As per Kumar code
  d_in = 100, # 'D' in Kumar paper
  d_hidden = 500, # 'N' in Kumar paper
  n_epochs = 100000,
  epsilon = 0.02, # Nonlinearity parameter
  alpha = 1.0,
)

def target_fn(x, beta):
  # beta: (D,) vector of coefficients
  # x: (N, D) matrix of inputs
  return 0.5 * (beta @ x.T)**2 # (N,) vector of outputs

# MLP with 1 hidden layer and readout weights fixed to 1.
# Epsilon is the nonlinearity parameter. Output is scalar.
class CommitteeMachine(nn.Module):
  def __init__(self, d_in, d_hidden, epsilon, alpha=1.0):
    super().__init__()
    self.fc1 = nn.Linear(d_in, d_hidden, bias=False) # No bias term
    self.fc1.weight.data.normal_(0, 1) # As per Kumar code
    self.nonlin = lambda h: h + (epsilon * h**2) / 2
    self.alpha = alpha
  
  def forward(self, x):
    return self.alpha * torch.mean(self.nonlin(self.fc1(x)), dim=-1, keepdim=True)
    # Output is scaled by alpha/N, as per Kumar paper (note torch.mean).

# Main training function
def train_mlp_sparse_parities(**kwargs):
  config = Namespace(**(default_config | kwargs))
  d_in = config.d_in
  n_epochs = config.n_epochs

  # Set random seed for reproducibility
  torch.manual_seed(config.seed)

  # DATASET:
  beta = torch.randn(d_in) # Target 
  #Train inputs ~ N(0, 1/D)
  X_train = torch.randn(config.n_train, d_in)/(d_in**0.5) 
  Y_train = target_fn(X_train, beta) # Training targets
  X_test = torch.randn(config.n_test, d_in)/(d_in**0.5) # Test inputs
  Y_test = target_fn(X_test, beta) # Test targets

  # Model and loss
  model = CommitteeMachine(d_in, config.d_hidden, config.epsilon, config.alpha)
  loss_fn = nn.MSELoss()
  # NOTE: in Kumar's code, they 'center' their loss by subtracting the initial
  # network function. Here, we don't.
  lr = config.d_hidden/config.alpha**2 # As in Kumar paper code
  optimiser = torch.optim.SGD(model.parameters(), lr=lr)

  epoch_iter = tqdm(range(n_epochs), total=n_epochs, unit=" epochs",
            unit_scale=True, unit_divisor=1000, dynamic_ncols=True,leave=True, miniters=n_epochs/300, position=0)

  train_losses, test_losses = [], []

  for _ in epoch_iter:
    model.zero_grad()
    Y_pred = model(X_train).squeeze()
    loss = loss_fn(Y_pred, Y_train)
    loss.backward()
    optimiser.step()
    train_losses.append(loss.item())
    with torch.no_grad():
      Y_test_pred = model(X_test).squeeze()
      test_loss = loss_fn(Y_test_pred, Y_test)
      test_losses.append(test_loss.item())
    
    # Update progress bar
    epoch_iter.set_postfix({
      "Train": f"{loss.item():.3e}",
      "Test": f"{test_loss.item():.3e}",
    }, refresh=False)
    
  # Save the model and training history
  save_experiment("mlp-pr", vars(config), {
    'train_losses': torch.tensor(train_losses),
    'test_losses': torch.tensor(test_losses)
  })

if __name__ == "__main__":
  # Parse command line arguments
  parser = parser_from_defaults(default_config)
  args = parser.parse_args()
  train_mlp_sparse_parities(**vars(args))