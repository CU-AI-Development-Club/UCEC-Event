# falcon_personality_finetune.py
# Script to fine-tune Falcon-7B using LoRA for a custom personality dataset
# The script loads a base model, applies LoRA adapters, fine-tunes on your data,
# and allows a test generation at the end.

# pip install \ transformers==4.38.2 \ accelerate==0.27.2 \ peft==0.10.0 \ datasets \ bitsandbytes \ gradio

import torch  # PyTorch, used for tensors, models, and GPU computation
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
# AutoTokenizer: automatically load the correct tokenizer for the model
# AutoModelForCausalLM: causal language model (for text generation)
# Trainer & TrainingArguments: utility classes for training/fine-tuning
from datasets import load_dataset  # Hugging Face datasets library to load JSONL dataset
from peft import LoraConfig, get_peft_model, TaskType  # PEFT for parameter-efficient fine-tuning
import os  # To create directories and handle file paths

from transformers import TrainerCallback

class SampleGenerationCallback(TrainerCallback):
    """
    Prints a sample multi-turn conversation every `log_steps` steps
    to monitor personality learning.
    """
    def __init__(self, tokenizer, model, device, log_steps=50, max_length=200):
        self.tokenizer = tokenizer
        self.model = model
        self.device = device
        self.log_steps = log_steps
        self.max_length = max_length
        self.conversation_prompt = [
            "Q: Hey! How's your day going?\nA:",
            "Q: Did you finish that project?\nA:",
            "Q: What are you doing this weekend?\nA:"
        ]

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step % self.log_steps == 0:
            print(f"\n--- Sample generation at step {state.global_step} ---")
            for prompt in self.conversation_prompt:
                inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    output_ids = self.model.generate(
                        **inputs,
                        max_length=self.max_length,
                        do_sample=True,
                        top_k=30,
                        temperature=0.8,
                        pad_token_id=self.tokenizer.eos_token_id
                    )
                print(self.tokenizer.decode(output_ids[0], skip_special_tokens=True))
            print("--- End of sample ---\n")
        return control


# ---------------- Settings ----------------
model_name = "tiiuae/falcon-7b"        # Name of the base Falcon model
data_file = "persona_data.jsonl"       # JSONL dataset file containing prompt-completion pairs
output_dir = "falcon_lora_personality" # Directory to save fine-tuned model and tokenizer
max_length = 1024                        # Maximum token length for each example
num_train_epochs = 1                    # Number of epochs to train
batch_size = 1                          # Batch size per device (adjust to GPU VRAM)
gradient_accumulation_steps = 8         # Accumulate gradients to simulate larger batch size
device = "cuda" if torch.cuda.is_available() else "cpu"  # Use GPU if available

# ---------------- Debug Prints ----------------
print("Step 1: Checking CUDA availability...")  # Inform user that GPU detection is happening
print("CUDA available:", torch.cuda.is_available())   # Print whether GPU is available
if torch.cuda.is_available():
    print("GPU name:", torch.cuda.get_device_name(0))  # Print GPU model name

# ---------------- Load Model ----------------
print("Step 2: Loading tokenizer and base model...")  # Inform user model loading begins
tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
# trust_remote_code=True is needed if Falcon repo contains custom code for tokenizer

# Falcon tokenizer has no pad token by default, but training requires one
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token  # Use EOS token as padding token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    device_map="auto",            # Automatically place model layers on available GPUs
    torch_dtype=torch.bfloat16,   # Use BF16 for faster training on A100 GPUs
    trust_remote_code=True         # Load Falcon custom code safely
)
print("Base model loaded successfully!")  # Confirm model loaded

# ---------------- Load Dataset ----------------
print(f"Step 3: Loading dataset from {data_file}...")
dataset = load_dataset("json", data_files=data_file, split="train")
dataset = dataset.train_test_split(test_size=0.1)
train_dataset = dataset["train"]
eval_dataset = dataset["test"]

# Loads the JSONL file as a Hugging Face dataset
# split="train" ensures we treat all data as training data

# ---------------- Multi-Turn Sliding Window ----------------
window_size = 5  # Number of previous Q/A exchanges to include

def create_multi_turn_examples(dataset, window_size):
    """
    Converts single-turn prompt/completion dataset into multi-turn dataset
    using a sliding window of previous exchanges.
    """
    # Extract list of prompt/completion pairs
    pairs = list(zip(dataset["prompt"], dataset["completion"]))
    
    multi_turn_examples = []

    for i in range(len(pairs)):
        # Get previous window_size exchanges
        start_idx = max(0, i - window_size)
        context_pairs = pairs[start_idx:i]

        # Build prompt from previous exchanges
        system_context = (
            "System: You are a person meeting someone for the first time. "
            "You are inquisitive, slightly cautious, and trying to understand who they are. "
            "You are attempting to figure out if you are speaking to an AI or a human. "
            "You ask follow-up questions naturally and avoid repeating yourself.\n\n"
        )

        prompt_text = system_context

        for j, (p, c) in enumerate(context_pairs):
            prompt_text += f"Q{j+1}: {p}\nA{j+1}: {c}\n"

        # Current exchange
        current_prompt, current_completion = pairs[i]
        prompt_text += f"Q{len(context_pairs)+1}: {current_prompt}\nA{len(context_pairs)+1}:"

        multi_turn_examples.append({
            "prompt": prompt_text,
            "completion": current_completion
        })

    # RETURN must be inside the function block
    return multi_turn_examples


# Convert to multi-turn examples
# ---------------- Multi-Turn Creation (FIXED) ----------------
print("Step 3b: Creating multi-turn examples...")

train_multi_turn = create_multi_turn_examples(train_dataset, window_size=window_size)
eval_multi_turn = create_multi_turn_examples(eval_dataset, window_size=window_size)

from datasets import Dataset

train_dataset = Dataset.from_list(train_multi_turn)
eval_dataset = Dataset.from_list(eval_multi_turn)

print("Train size:", len(train_dataset))
print("Eval size:", len(eval_dataset))


# ---------------- Tokenization ----------------

def tokenize_fn(batch):
    input_ids_list = []
    attention_mask_list = []
    labels_list = []

    for p, c in zip(batch["prompt"], batch["completion"]):
        full_text = p + c

        tokenized = tokenizer(
            full_text,
            truncation=True,
            max_length=max_length,
            padding="max_length"
        )

        input_ids = tokenized["input_ids"]
        attention_mask = tokenized["attention_mask"]

        prompt_ids = tokenizer(
            p,
            truncation=True,
            max_length=max_length,
            padding=False
        )["input_ids"]

        prompt_len = len(prompt_ids)

        labels = input_ids.copy()
        
        labels[:prompt_len] = [-100] * prompt_len
        labels = [
        (l if m == 1 else -100)
        for l, m in zip(labels, attention_mask)
    ]


        input_ids_list.append(input_ids)
        attention_mask_list.append(attention_mask)
        labels_list.append(labels)

    return {
        "input_ids": input_ids_list,
        "attention_mask": attention_mask_list,
        "labels": labels_list
    }

print("Step 4: Tokenizing datasets...")

tokenized_train = train_dataset.map(
    tokenize_fn,
    batched=True,
    batch_size=4,
    remove_columns=train_dataset.column_names
)

tokenized_eval = eval_dataset.map(
    tokenize_fn,
    batched=True,
    batch_size=4,
    remove_columns=eval_dataset.column_names
)

print("Tokenization complete!")


# ---------------- Apply LoRA ----------------
print("Step 5: Applying LoRA to the model...")
lora_config = LoraConfig(
    task_type=TaskType.CAUSAL_LM,      # Task type: causal LM
    r=16,                               # Rank of LoRA decomposition (low-rank)
    lora_alpha=32,                      # Scaling factor for LoRA updates
    target_modules=["query_key_value"], # Apply LoRA only to Falcon's attention module
    lora_dropout=0.13,                   # Dropout applied to LoRA weights
    bias="none"                         # Do not modify bias terms
)
model = get_peft_model(model, lora_config)
# Wrap original model with LoRA adapters for parameter-efficient training
print("LoRA applied!")  # Confirm LoRA setup

# ---------------- Fine-Tune ----------------
print("Step 6: Starting fine-tuning...")
training_args = TrainingArguments(
    output_dir=output_dir,                   # Where checkpoints and logs are saved
    per_device_train_batch_size=batch_size,  # Batch size per device
    gradient_accumulation_steps=gradient_accumulation_steps,  # Simulate larger batch
    learning_rate= 3e-5,                      # AdamW learning rate
    num_train_epochs=num_train_epochs,       # Number of passes over the dataset
    bf16=True,                               # Use BF16 precision for A100 GPU
    fp16=False,                              # Disable FP16
    logging_steps=1,                         # Log training loss every step
    save_steps=50,                            # Save model checkpoint every 50 steps
    save_total_limit=2,                       # Keep only last 2 checkpoints
    report_to="none",                         # Disable reporting to WandB or other tools

    max_grad_norm=1.2,

    evaluation_strategy="steps",
    eval_steps=50,
    load_best_model_at_end=True,

)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_train,
    eval_dataset=tokenized_eval,
    callbacks=[SampleGenerationCallback(tokenizer, model, device)]
)

trainer.train()  # Start the training loop
print("Fine-tuning finished!")  # Confirm training completed

# ---------------- Save Model ----------------
print(f"Step 7: Saving fine-tuned model to {output_dir}...")
os.makedirs(output_dir, exist_ok=True)  # Create output directory if it doesn’t exist
model.save_pretrained(output_dir)       # Save LoRA-adapted model
tokenizer.save_pretrained(output_dir)   # Save tokenizer (with pad token)
print("Model saved successfully!")       # Confirm save finished

# ---------------- Test Generation ----------------
print("Step 8: Testing your personality model with a sample prompt...")

prompt = "Q: Hello! How are you feeling today?\nA:"  # Example prompt
inputs = tokenizer(prompt, return_tensors="pt").to(device)  # Convert to PyTorch tensors on GPU

with torch.no_grad():  # Disable gradient computation for inference
    output_ids = model.generate(
        **inputs,                  # Input tensor
        max_length=250,            # Max tokens to generate
        do_sample=True,            # Sample randomly instead of greedy decoding
        top_k=55,                  # Consider top 10 candidates at each step
        top_p=.85,
        temperature=.8,           # Sampling temperature for creativity
        repetition_penalty=1.2,
        pad_token_id=tokenizer.eos_token_id  # Ensure padding uses EOS token
    )

# Decode generated token IDs back to text
print("Sample output:\n", tokenizer.decode(output_ids[0], skip_special_tokens=True))
