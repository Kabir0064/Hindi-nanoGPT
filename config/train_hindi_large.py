# config/train_hindi_large.py

out_dir = 'out-hindi-large'
eval_interval = 500
eval_iters = 200
log_interval = 10

always_save_checkpoint = True

wandb_log = False # Turn on if you have an account
wandb_project = 'hindi-gpt'
wandb_run_name = 'gpt2-small-hindi'

dataset = 'hindi'
gradient_accumulation_steps = 40 # 40 * 12 = 480 samples per step (Stable training)
batch_size = 12 # Lower batch size per GPU to fit larger model in VRAM
block_size = 1024 # Full GPT-2 context length (learns longer sentences)

# Model Size (GPT-2 Small equivalent ~124M Params)
n_layer = 12
n_head = 12
n_embd = 768
dropout = 0.1 # Slight dropout to prevent overfitting on 4hr run

learning_rate = 6e-4 # Standard GPT-2 learning rate
max_iters = 5000
lr_decay_iters = 5000
min_lr = 6e-5 
beta2 = 0.95 

warmup_iters = 200 

device = 'cuda' 
compile = True