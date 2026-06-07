import time
import torch
torch.set_num_threads(4)
from transformers import AutoTokenizer, AutoModelForCausalLM

print("Loading model and tokenizer...")
tokenizer = AutoTokenizer.from_pretrained("distilgpt2")
model = AutoModelForCausalLM.from_pretrained("distilgpt2")

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = model.config.eos_token_id

prompt = "### Instruction:\nWhat was the weather like in Unjha on 2023-08-15?\n\n### Response:\n"
input_ids = tokenizer.encode(prompt, return_tensors="pt")

print("Generating 64 tokens...")
start = time.time()
with torch.no_grad():
    output_ids = model.generate(
        input_ids,
        max_new_tokens=64,
        pad_token_id=tokenizer.eos_token_id,
        no_repeat_ngram_size=2,
        do_sample=True,
        top_k=50,
        top_p=0.95,
        temperature=0.7
    )
end = time.time()
print(f"Generation completed successfully in {end - start:.2f} seconds.")
print("\nGenerated Text:")
print(tokenizer.decode(output_ids[0], skip_special_tokens=True))
