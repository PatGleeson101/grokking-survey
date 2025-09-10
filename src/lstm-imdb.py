# LSTM trained to do binary sentiment classification of IMDB movie
# reviews. Based on Liu et al 2023 (https://github.com/KindXiaoming/Omnigrok/blob/main/imdb/grokking/imdb-grokking)

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
import pandas as pd
from tqdm.auto import tqdm

from collections import Counter
import re

from .helpers import Namespace, save_experiment, parser_from_defaults

# Default config values, based on Liu et al 2023 (paper + code)
default_config = dict(
  # General
  seed = 0, # Seed for batching and model init (same as Liu et al)
  split_seed = 351, # Seed for train/test split (arbitrary).
  # Dataset
  n_total = 1000, # Total number of examples (train + test)
  train_frac = 0.75, # Liu implicitly uses 0.75 (sklearn default)
  # Model
  init_scale = 6.0, # 6.0 in paper
  d_embed = 64, # 64 in paper
  d_hidden = 256, # 128 in paper, but their code uses 256.
  # Training hyperparameters
  batch_size = 50, # 50 in paper
  n_epochs = 5000, # 5000 in original paper
  lr = 0.0003, # 0.001 in paper, but their code uses 0.0003.
  weight_decay = 1, # As in their code.
  # Misc
  record_every = 1, # Number of epochs between recording train stats
  test_every = 1, # Number of epochs between testing
  device = None # None = auto-select; otherwise str or torch.device.
)

max_len = 250 # Pad each review to this length
clip = 5 # gradient clipping
# Note original paper uses max length 500, but almost all reviews are
# < 250 words long after preprocessing.

# 2-layer LSTM, scalar output.
class SentimentRNN(nn.Module):
  def __init__(self,vocab_size,d_hidden,d_embed,alpha=1.0):
    super(SentimentRNN,self).__init__()

    self.d_hidden = d_hidden
    self.d_embed = d_embed
    self.vocab_size = vocab_size

    # embedding and LSTM layers
    self.embedding = nn.Embedding(vocab_size, d_embed)

    self.lstm = nn.LSTM(input_size=d_embed,hidden_size=d_hidden,
                        num_layers=2, batch_first=True)

    # linear layer
    self.fc = nn.Linear(self.d_hidden, 1)

    # Rescale initial parameters by alpha
    for param in self.parameters():
      param.data *= alpha
  
  # forward pass  
  def forward(self,x): # Batch-first
    # embeddings and lstm_out
    embeds = self.embedding(x) # shape B x S x Feature, as lstm batch_first=True
    lstm_out, _ = self.lstm(embeds)

    lstm_out = lstm_out.contiguous().view(-1, self.d_hidden) 

    # fully connected layer
    out = self.fc(lstm_out)

    # sigmoid function
    sig_out = torch.sigmoid(out)

    # reshape to be batch_size first
    sig_out = sig_out.view(x.size(0), -1)
    sig_out = sig_out[:, -1] # get last batch of labels

    # return last sigmoid output and hidden state
    return sig_out


def train_lstm_imdb(**kwargs):
  # Config (kwargs override defaults)
  config = Namespace(**(default_config | kwargs))

  # Set seed
  torch.manual_seed(config.seed)

  # Select device if not specified
  if config.device is None:
    if torch.cuda.is_available():
      config.device = 'cuda'
    elif torch.backends.mps.is_available():
      config.device = 'mps'
    else:
      config.device = 'cpu'
  # Set device
  device = torch.device(config.device) # config["device"] = str or device.
  print(f"Using device: {device}", flush=True)

  # Load dataset
  try:
    df = pd.read_csv('./datasets/IMDB Dataset.csv')[:config.n_total] # First n_total reviews
  except FileNotFoundError:
    raise "Please download 'IMDB Dataset.csv' into 'datasets/IMDB Dataset.csv', from https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews"
  
  # Stopwords to remove from reviews
  with open('./datasets/stopwords.txt', 'r') as f:
    stop_words = f.read().split(' ')

  # Extract targets
  y = torch.tensor([1.0 if label == 'positive' else 0.0 for label in df['sentiment']])

  # Preprocess reviews
  X = []
  word_list = []
  for review_str in df['review']: # \w = alphanumeric chars, \s = whitespace
    # Remove everything except alphanumeric and whitespace.
    review_str = re.sub(r"[^\w\s]", '', review_str)
    # Remove numbers
    review_str = re.sub(r"\d", '', review_str)
    # Replace all whitespace runs with a single space
    review_str = re.sub(r"\s+", ' ', review_str)
    # Remove empty/stop words, and append to list
    review_list = [word for word in review_str.split() if word not in stop_words and word != '']
    # Append to X and to word_list
    X.append(review_list)
    word_list.extend(review_list)

  # Count the most common words
  corpus = Counter(word_list)
  # Sort by frequency (descending) and take the top 1000
  corpus_ = sorted(corpus, key=corpus.get, reverse=True)[:1000]
  word_dict = {w: i+1 for i, w in enumerate(corpus_)}
  # NOTE: Index 0 is reserved as a padding token.

  # Replace each word with its index, or remove if not in word_dict.
  # Pad each review to length max_len. Note hidden_state is initialised to 0,
  # so we pad by PREpending 0s to the review.
  # Also, exclude empty reviews.
  X_tensor = torch.zeros((len(X), max_len), dtype=torch.long)
  for i, review_list in enumerate(X):
    review_idx = [
      word_dict[word] for word in review_list[:max_len] if word in word_dict
    ]
    # Now torchify and pad
    X_tensor[i, -len(review_idx):] = torch.tensor(review_idx)

  # Split into train and test sets
  X_train, X_test, y_train, y_test = train_test_split(
    X_tensor, y, 
    train_size=config.train_frac, stratify=y, random_state=config.split_seed
  )
  # Stratification ensures each batch has the same proportion of positive/negative reviews.
  # train_test_split only works on CPU, so move to device *after*:
  X_train = X_train.to(device)
  X_test = X_test.to(device)
  y_train = y_train.to(device)
  y_test = y_test.to(device)

  # Create the dataloader
  train_loader = DataLoader(TensorDataset(X_train, y_train), shuffle=True, batch_size=config.batch_size)

  # Model
  model = SentimentRNN(len(corpus_)+1,   # vocab size + 1 for padding
    config.d_hidden, config.d_embed, alpha=config.init_scale
    ).to(device)
  
  criterion = nn.BCELoss()
  optimiser = torch.optim.AdamW(model.parameters(), lr=config.lr,
    weight_decay = config.weight_decay)

  # Progress bar
  epoch_iter = tqdm(range(config.n_epochs), total=config.n_epochs, 
    unit=" epochs", unit_scale=True, unit_divisor=1000, dynamic_ncols=True, colour='green',leave=True, miniters=config.n_epochs/300, maxinterval=float('inf'))

  # train for some number of epochs
  train_accs = []
  test_accs = []
  test_losses = []
  train_losses = []
  train_epochs = []
  test_epochs = []

  for epoch in epoch_iter:
    epoch_loss = 0.0 # Training loss (total)
    epoch_correct = 0.0 # Total correct

    model.train()
    for xb, yb in train_loader:
      # The original code explicitly initialises hidden as 0,
      # but this is already the PyTorch default, so we don't need to.
      model.zero_grad()
      pred = model(xb)
      train_loss = criterion(pred.squeeze(), yb)
      train_loss.backward()
      #`clip_grad_norm` helps prevent the exploding gradient problem
      nn.utils.clip_grad_norm_(model.parameters(), clip)
      optimiser.step()

      epoch_correct += torch.sum((pred > 0.5).float() == yb).item()
      epoch_loss += train_loss.item() * xb.shape[0]
    # Average over epoch
    train_loss = epoch_loss / len(train_loader.dataset)
    train_acc = epoch_correct / len(train_loader.dataset)
    
    # Record train performance
    if epoch % config.record_every == 0:
      train_accs.append(train_acc)
      train_losses.append(train_loss)
      train_epochs.append(epoch)

    # Update test loss occasionally
    if epoch % config.test_every == 0:
      with torch.no_grad():
        model.eval()
        pred_test = model(X_test)
        test_loss = criterion(pred_test.squeeze(), y_test)
        test_acc = torch.sum((pred_test > 0.5).float() == y_test).item() / len(y_test)
        test_losses.append(test_loss.item())
        test_accs.append(test_acc)
        test_epochs.append(epoch)
      # Update progress bar
      epoch_iter.set_postfix({
        "Train": f"{train_loss:.3e}",
        "Test": f"{test_loss:.3e}",
      })

  # Save training curves
  save_experiment("lstm-imdb", vars(config), {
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
  train_lstm_imdb(**vars(args))