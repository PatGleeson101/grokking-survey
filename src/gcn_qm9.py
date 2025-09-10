# Graph convolutional network trained to predict molecular polarisability
# on the QM9 dataset. Based on Liu et al 2023 (https://github.com/KindXiaoming/Omnigrok/blob/main/qm9/grokking/qm9-grokking.ipynb)

import torch
from torch_geometric.datasets import QM9
from torch_geometric.loader import DataLoader
from torch_geometric.nn import NNConv, global_add_pool
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import random_split
import os
from .helpers import Namespace, save_experiment, parser_from_defaults
from tqdm.auto import tqdm

default_config = dict(
  init_scale=3, # Scale initial model params by this factor
  n_train=50, # Number of training examples
  n_test=50, # Number of test examples
  batch_size=32,
  lr=0.001, # Learning rate
  weight_decay=0.0, 
  split_seed=0, # For train-test split
  other_seed=None, # For everything else
  n_epochs=50000,
  device=None # None = auto-select
)

# Two convolutional layers, followed by a two-layer MLP.
class ExampleNet(nn.Module):
  def __init__(self, num_node_features, num_edge_features):
    super().__init__()
    conv1_net = nn.Sequential(
        nn.Linear(num_edge_features, 32),
        nn.ReLU(),
        nn.Linear(32, num_node_features*32))
    conv2_net = nn.Sequential(
        nn.Linear(num_edge_features, 32),
        nn.ReLU(),
        nn.Linear(32, 32*16))
    self.conv1 = NNConv(num_node_features, 32, conv1_net)
    self.conv2 = NNConv(32,16, conv2_net)
    self.fc_1 = nn.Linear(16, 32)
    self.out = nn.Linear(32, 1)

  def forward(self, data):
    batch, x, edge_index, edge_attr = (
        data.batch, data.x, data.edge_index, data.edge_attr)
    # First graph conv layer
    x = F.relu(self.conv1(x, edge_index, edge_attr))
    # Second graph conv layer
    x = F.relu(self.conv2(x, edge_index, edge_attr))
    x = global_add_pool(x,batch)
    x = F.relu(self.fc_1(x))
    return self.out(x)

def train_gcn_qm9(**kwargs):
  config = Namespace(**(default_config | kwargs))
  n_train, n_test = config.n_train, config.n_test
  n_epochs = config.n_epochs

  # Device
  if config.device is None:
    device = torch.device("cuda" if torch.cuda.is_available() else 
      ("mps" if torch.backends.mps.is_available() else "cpu"))
  else:
    device = torch.device(config.device)
  print(f"Using device: {device}")

  # Load dataset
  qm9_dir = './datasets/qm9'
  os.makedirs(qm9_dir, exist_ok=True)
  dset = QM9(qm9_dir).copy(slice(0,n_train+n_test)).to(device)

  # Random split with specific seed
  torch.manual_seed(config.split_seed)
  train_set, test_set = random_split(dset,[n_train,n_test])

  # Optional different seed for batch-shuffling and model init.
  # other_seed=None + split_seed=0 will reproduce the original experiment.
  if config.other_seed is not None:
    torch.manual_seed(config.other_seed)
  
  # Data loaders
  bs = config.batch_size

  # Passing torch.default_generator ensures they use CPU randomness,
  # as in the original experiment.
  trainloader = DataLoader(train_set, batch_size=bs, shuffle=True, 
    generator=torch.default_generator)
  testloader = DataLoader(test_set, batch_size=bs, shuffle=True,
    generator=torch.default_generator)

  target_idx = 1 # index position of the polarizability label
  
  # Model
  qm9_node_feats, qm9_edge_feats = 11, 4
  net = ExampleNet(qm9_node_feats, qm9_edge_feats).to(device)
  # Rescale params
  for p in net.parameters():
    p.data *= config.init_scale

  # Optimizer
  optimizer = torch.optim.AdamW(net.parameters(), lr=config.lr, weight_decay=config.weight_decay)

  # Progress bar
  epoch_iter = tqdm(range(n_epochs), total=n_epochs, unit=" epochs",
            unit_scale=True, unit_divisor=1000, dynamic_ncols=True,leave=True, miniters=n_epochs/300)

  # Train
  train_losses = []
  test_losses = []

  for _ in epoch_iter:
    epoch_loss = 0
    total_graphs_train = 0
    for batch in trainloader:
      optimizer.zero_grad()
      loss = F.mse_loss(net(batch), batch.y[:, target_idx].unsqueeze(1))
      loss.backward()
      optimizer.step()
      epoch_loss += loss.item()
      total_graphs_train += batch.num_graphs
    # Average loss
    train_losses.append(epoch_loss / total_graphs_train)

    # Test
    with torch.no_grad():
      test_loss = 0
      total_graphs_test = 0
      for batch in testloader:
        loss = F.mse_loss(net(batch), batch.y[:, target_idx].unsqueeze(1))
        test_loss += loss.item()
        total_graphs_test += batch.num_graphs
      # Average loss
      test_losses.append(test_loss / total_graphs_test)

    # Update progress bar
    epoch_iter.set_postfix({
      "Train": f"{train_losses[-1]:.3e}",
      "Test": f"{test_losses[-1]:.3e}",
    }, refresh=False)
  
  # Save experiment
  save_experiment("gcn-qm9", vars(config), {
    'train_losses': torch.tensor(train_losses),
    'test_losses': torch.tensor(test_losses)
  })
    
if __name__ == "__main__":
  parser = parser_from_defaults(default_config)
  args = parser.parse_args()
  train_gcn_qm9(**vars(args))