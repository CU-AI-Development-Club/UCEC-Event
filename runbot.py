import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# ---------------- Settings ----------------
base_model = "tiiuae/falcon-7b"         # Base Falcon-7B
lora_model_dir = "falcon_lora_personality"  # Directory with LoRA fine-tuned weights
max_context_tokens = 1024               # Limit conversation history to this many tokens

# ---------------- Load Model ----------------
print("Loading base model...")
tokenizer = AutoTokenizer.from_pretrained(base_model)
model = AutoModelForCausalLM.from_pretrained(base_model, device_map="auto", torch_dtype="auto")

print("Applying LoRA weights...")
model = PeftModel.from_pretrained(model, lora_model_dir)
model.eval()
print("Model ready! Type 'quit' or 'exit' to stop.\n")

# ---------------- Chat Loop ----------------
conversation_history = ""  # Keep context for the chat

while True:
    user_input = input("You: ")
    if user_input.lower() in ["quit", "exit"]:
        print("Exiting chat. Goodbye!")
        break

    # Add user input to conversation
    conversation_history += f"Q: {user_input}\nA:"

    # Tokenize
    inputs = tokenizer(conversation_history, return_tensors="pt").to(model.device)

    # Truncate if context too long
    if inputs.input_ids.shape[1] > max_context_tokens:
        inputs.input_ids = inputs.input_ids[:, -max_context_tokens:]
        inputs.attention_mask = inputs.attention_mask[:, -max_context_tokens:]

    # Generate response
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=inputs.input_ids.shape[1] + 100,  # generate 100 tokens past input
            do_sample=True,
            top_k=10,
            temperature=0.8,
            pad_token_id=tokenizer.eos_token_id
        )

    # Decode response
    generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    # Extract model's answer (after last "A:")
    if "A:" in generated_text:
        model_response = generated_text.split("A:")[-1].strip()
    else:
        model_response = generated_text.strip()

    print(f"Bot: {model_response}\n")

    # Append model response to conversation history
    conversation_history += f" {model_response}\n"
