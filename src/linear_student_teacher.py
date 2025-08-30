# Linear student-teacher setup from Levi et al 2024.
import torch
import torch.nn as nn
import math
from tqdm import tqdm
from .helpers import Namespace, save_experiment, parser_from_defaults

default_config = dict(
  d_in = 1000, # Input dimension (as in Levi et al)
  d_out = 1,
  lam = 0.9, # Capacity parameter d_in / N_train
  threshold = 1e-3, # 'epsilon' in Levi et al 2024. This is the loss threshold that defines correctness on a sample.
  lr = 1e-2, # Learning rate (eta in Levi et al)
  n_epochs = 40000 # Number of training epochs
)

# Linear model with init scale as per Levi.
def LinearModel(d_in, d_out):
  model = nn.Linear(d_in, d_out, bias=False)
  nn.init.normal_(model.weight, mean=0.0, std=1.0/math.sqrt(2*d_in*d_out))
  return model

def train_linear_student_teacher(**kwargs):
  config = Namespace(**(default_config | kwargs)) # Override defaults
  d_in, d_out = config.d_in, config.d_out

  # Initialise model, optimiser and loss
  student = LinearModel(d_in, d_out)
  optimiser = torch.optim.SGD(student.parameters(), lr=config.lr)
  mse = nn.MSELoss(reduction='none')

  # Inputs
  N_train = int(d_in / config.lam) # Training samples
  N_test = 10 * d_in # SHOULD BE >> d_in
  X_train = torch.randn(N_train, d_in)
  X_test = torch.randn(N_test, d_in)

  # Outputs
  with torch.no_grad():
    teacher = LinearModel(d_in, d_out)
    Y_train = teacher(X_train)
    Y_test = teacher(X_test)

  # Records
  train_losses, test_losses = [], []
  train_accs, test_accs = [], []

  # Loop
  for _ in tqdm(range(config.n_epochs)):
    # Zero gradients
    optimiser.zero_grad()

    # Train loss
    train_loss_pointwise = mse(student(X_train), Y_train).mean(dim=1)
    train_loss = train_loss_pointwise.mean()

    # Backward pass
    train_loss.backward()
    optimiser.step()

    # Record train losses and accuracies
    train_losses.append(train_loss.item())
    train_correct = (torch.abs(train_loss_pointwise) < config.threshold)
    train_accs.append(train_correct.float().mean().item())

    # Test losses and accuracies
    test_loss_pointwise = mse(student(X_test), Y_test).mean(dim=1)
    test_loss = test_loss_pointwise.mean()
    test_losses.append(test_loss.item())
    test_accs.append((torch.abs(test_loss_pointwise) < config.threshold).float().mean().item())
  
  # Save experiment
  save_experiment("linear-st", vars(config), {
    "train_losses": torch.tensor(train_losses),
    "test_losses": torch.tensor(test_losses),
    "train_accs": torch.tensor(train_accs),
    "test_accs": torch.tensor(test_accs)
    })

if __name__ == "__main__":
  # Parse command line arguments
  parser = parser_from_defaults(default_config)
  args = parser.parse_args()
  train_linear_student_teacher(**vars(args)) # Unpack Namespace to kwargs
  