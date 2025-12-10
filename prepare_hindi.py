import os
import pickle
import numpy as np
from datasets import load_dataset
from tqdm import tqdm # Optional, just for progress bars

# --- CONFIGURATION ---
# Set to 1.0 to use the full dataset (WARNING: Large).
# Set to 0.05 (5%) for a quick first test run.
SCALE_FACTOR = 0.05 
# ---------------------

print(f"Loading dataset (Scale: {SCALE_FACTOR*100}%)...")
# Load the IIT Bombay dataset directly using the library
dataset = load_dataset("cfilt/iitb-english-hindi")

# 1. Extract Hindi Text
# We use the official 'train' and 'validation' splits.
# We join sentences with a newline '\n' so the model learns to end sentences.

def extract_hindi(data_split, limit_ratio=1.0):
    text_list = []
    # Calculate how many samples to take
    total_count = len(data_split)
    take_count = int(total_count * limit_ratio)
    
    print(f"Processing {take_count} lines from {len(data_split)} total...")
    
    # We iterate and grab just the Hindi part
    for i in range(take_count):
        text_list.append(data_split[i]['translation']['hi'])
    
    return '\n'.join(text_list)

# Extract Training Data (Scaled)
train_data = extract_hindi(dataset['train'], limit_ratio=SCALE_FACTOR)

# Extract Validation Data (Keep 100% of validation since it's small, usually ~500 lines)
val_data = extract_hindi(dataset['validation'], limit_ratio=1.0)

print(f"Train length: {len(train_data):,} chars")
print(f"Val length:   {len(val_data):,} chars")

# 2. Build Vocabulary
# We build the vocab from the characters present in the training text
chars = sorted(list(set(train_data)))
vocab_size = len(chars)
print("Unique characters:", ''.join(chars))
print(f"Vocab size: {vocab_size:,}")

# 3. Create Encoders (Character <-> Integer)
stoi = { ch:i for i,ch in enumerate(chars) }
itos = { i:ch for i,ch in enumerate(chars) }

def encode(s):
    # Encoder: take a string, output a list of integers
    # We silently ignore characters not in vocab (rare edge case if val has weird chars)
    return [stoi[c] for c in s if c in stoi] 

def decode(l):
    # Decoder: take a list of integers, output a string
    return ''.join([itos[i] for i in l])

# 4. Encode Data
print("Encoding training data...")
train_ids = encode(train_data)
print("Encoding validation data...")
val_ids = encode(val_data)

print(f"Train tokens: {len(train_ids):,}")
print(f"Val tokens:   {len(val_ids):,}")

# 5. Save to .bin files
# We use uint16 because vocab_size (524) > 255, so it won't fit in uint8.
train_ids = np.array(train_ids, dtype=np.uint16)
val_ids = np.array(val_ids, dtype=np.uint16)

train_ids.tofile(os.path.join(os.path.dirname(__file__), 'train.bin'))
val_ids.tofile(os.path.join(os.path.dirname(__file__), 'val.bin'))

# 6. Save Meta Info (for the model to know the vocab)
meta = {
    'vocab_size': vocab_size,
    'itos': itos,
    'stoi': stoi,
}
with open(os.path.join(os.path.dirname(__file__), 'meta.pkl'), 'wb') as f:
    pickle.dump(meta, f)

print("Done! Saved train.bin, val.bin, and meta.pkl")