# config/train_hindi.py

out_dir = 'out-hindi'
eval_interval = 250 # Evaluate every 250 steps
eval_iters = 200
log_interval = 10 # Log every 10 steps

always_save_checkpoint = True

wandb_log = False # Set to True if you want to use Weights & Biases
wandb_project = 'hindi-gpt'
wandb_run_name = 'mini-gpt'

dataset = 'hindi' # Refers to folder data/hindi
gradient_accumulation_steps = 1
batch_size = 64
block_size = 256 # Context length (how much it reads back)

# Model Size (Baby GPT)
# You can increase these if you have more powerful hardware
n_layer = 6
n_head = 6
n_embd = 384
dropout = 0.2

learning_rate = 1e-3
max_iters = 5000
lr_decay_iters = 5000
min_lr = 1e-4 
beta2 = 0.99 

warmup_iters = 100 

# DEVICE SETTINGS
# On Mac M4, we will override these via command line, but defaults:
device = 'cuda' 
compile = True