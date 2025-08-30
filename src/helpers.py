import os
import json
import torch
import time
import sys
import glob
from argparse import ArgumentParser, Namespace
# Namespace is imported to expose to other files.

def hash_dict(d):
  """
  Hash a dictionary by converting it to a string and then to bytes.
  This is a simple way to create a hash for a dictionary.
  """
  return hash(str(sorted(d.items()))) % 2**sys.hash_info.width
  # Note hash() depends on system size (32/64 bit) and PYTHONHASHSEED
  # Use hash_info.width to make the hash nonnegative.

def cross_entropy_loss(logits, labels, precision=torch.float32):
  """
  Use a specified precision for logits (to avoid underflow).
  Credit to Nanda's paper.
  """
  logprobs = torch.log_softmax(logits.to(precision), dim=-1)
  prediction_logprobs = torch.gather(logprobs, index=labels[:, None], dim=-1)
  loss = -torch.mean(prediction_logprobs)
  return loss

def save_experiment(title, config:dict, data, path="results/"):
  """Save experiment data and metadata to a file."""
  os.makedirs(path, exist_ok=True)
  name = f"{title}_{int(time.time())}_{hash_dict(config)}"
  data_path = os.path.join(path, f"{name}.pt")
  meta_path = os.path.join(path, f"{name}.meta.json")
  
  torch.save(data, data_path)
  with open(meta_path, 'w', encoding='utf-8') as f:
    json.dump(config, f, indent=2)
  
  print(f"Saved to {name}")

def parser_from_defaults(defaults:dict):
  """Create a parser from a dict of defaults."""
  parser = ArgumentParser()

  # Note parser.add_argument sets default to None if not specified.
  for k, v in defaults.items():
    if v is None: # Assume str if None
      parser.add_argument(f"--{k}", type=str, default=v)
    elif isinstance(v, bool): # Boolean args
      parser.add_argument(f"--{k}", action='store_true', default=v)
    else:
      parser.add_argument(f"--{k}", type=type(v), default=v)
  
  return parser

def search_runs(title="", path="results/", config={}, debug=False, **kwargs):
  """
  Return filenames of all the runs matching config (no extension).

  'None' in config means 'any value'.
  Empty config will match all runs with prefix 'title'.
  """
  # Override defaults
  config = config | kwargs
  # Ignore None values
  config = {k: v for k, v in config.items() if v is not None}
  # Format everything as *sequences* of allowed values
  for k, v in config.items():
    if not isinstance(v, (list,tuple,set)):
      config[k] = (v,)

  # Find all meta files. Note this will recursively search subdirectories.
  meta_files = glob.glob(os.path.join(path, f"{title}*.meta.json"))
  # Filter by config
  matching_files = []
  for meta_file in meta_files:
    # Load the metadata
    with open(meta_file, 'r', encoding='utf-8') as f:
      metadata = json.load(f)
    # Check if the config matches
    match = True
    for k, vs in config.items():
      if metadata.get(k) not in vs:
        match = False
        if debug:
          print(f"Skipping {meta_file} as {k}={metadata.get(k)} not in {vs}")
        break
      # Note .get() returns None if the key is not found
    # Return filename without extension.
    if match:
      matching_files.append(meta_file.replace(".meta.json", ""))

  return matching_files

# Return list of run data, including metadata
def load_runs(prefix_list):
  data = []
  for prefix in prefix_list:
    # Load the metadata
    with open(prefix+".meta.json", 'r') as f:
      metadata = json.load(f)
    # Load the data
    run_data = torch.load(prefix+".pt")
    # Add metadata and filename to data
    run_data['meta'] = metadata
    run_data['name'] = prefix
    data.append(run_data)
  return data