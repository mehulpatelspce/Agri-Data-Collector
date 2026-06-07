import os
import sys
import json
import argparse
import torch
torch.set_num_threads(4)
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    TrainerCallback,
    DataCollatorForLanguageModeling
)

class LiveMetricsCallback(TrainerCallback):
    """
    A callback to log training metrics (loss, learning rate, epoch) and validation metrics
    to a file in real-time. This file is read by the web backend to display live charts.
    """
    def __init__(self, metrics_file_path):
        self.metrics_file_path = metrics_file_path
        self.history = []

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs:
            # Clean up logs and add timestamp/step details
            log_entry = {
                "step": state.global_step,
                "epoch": round(state.epoch, 2) if state.epoch else 0,
                "learning_rate": logs.get("learning_rate"),
                "loss": logs.get("loss"),
                "eval_loss": logs.get("eval_loss"),
                "eval_runtime": logs.get("eval_runtime")
            }
            
            # Since HF logs train loss and eval loss at different steps/events,
            # we want to merge them if they occur at the same epoch/step,
            # or simply append.
            # To keep charting clean, let's append.
            # If the last entry has the same step, we can update it (e.g. adding eval_loss)
            if self.history and self.history[-1]["step"] == log_entry["step"]:
                for k, v in log_entry.items():
                    if v is not None:
                        self.history[-1][k] = v
            else:
                self.history.append(log_entry)
                
            # Write to disk
            with open(self.metrics_file_path, "w", encoding="utf-8") as f:
                json.dump(self.history, f, indent=2)

def main():
    parser = argparse.ArgumentParser(description="Fine-tune DistilGPT2 on Mehsana agricultural data")
    parser.add_argument("--epochs", type=int, default=3, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Training batch size")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate")
    parser.add_argument("--dataset", type=str, default="qa_dataset.jsonl", help="Preprocessed JSONL dataset")
    parser.add_argument("--model_name", type=str, default="distilgpt2", help="Base model to fine-tune")
    parser.add_argument("--output_dir", type=str, default="trained_mehsana_model", help="Directory to save final model")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    dataset_path = os.path.join(base_dir, args.dataset)
    metrics_path = os.path.join(base_dir, "metrics.json")
    output_model_path = os.path.join(base_dir, args.output_dir)

    print(f"Loading dataset: {dataset_path}")
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset {dataset_path} not found. Please run preprocess.py first.")
        sys.exit(1)

    # Initialize metrics file
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump([], f)

    # Load dataset
    dataset = load_dataset("json", data_files=dataset_path)
    
    # Split into train and validation sets
    split_dataset = dataset["train"].train_test_split(test_size=0.1, seed=42)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(eval_dataset)}")

    print(f"Loading model and tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # For GPT-2/DistilGPT2, pad token is not set by default
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_name)
    model.config.pad_token_id = model.config.eos_token_id

    # Tokenize datasets
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=96
        )

    print("Tokenizing datasets...")
    tokenized_train = train_dataset.map(tokenize_function, batched=True, remove_columns=["instruction", "response", "text"])
    tokenized_eval = eval_dataset.map(tokenize_function, batched=True, remove_columns=["instruction", "response", "text"])

    # Data collator
    data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

    print("Configuring Trainer...")
    training_args = TrainingArguments(
        output_dir=os.path.join(base_dir, "temp_checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        eval_strategy="steps",
        eval_steps=10,
        logging_steps=2,
        learning_rate=args.lr,
        weight_decay=0.01,
        save_strategy="no", # Avoid writing huge checkpoint files during demo
        use_cpu=not torch.cuda.is_available(),
        report_to="none" # Disable logging to WandB/Tensorboard for speed
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_eval,
        data_collator=data_collator,
        callbacks=[LiveMetricsCallback(metrics_path)]
    )

    print("Starting fine-tuning...")
    trainer.train()

    print(f"Evaluating model...")
    eval_results = trainer.evaluate()
    print(f"Final Evaluation Results: {eval_results}")

    print(f"Saving fine-tuned model to: {output_model_path}")
    model.save_pretrained(output_model_path)
    tokenizer.save_pretrained(output_model_path)
    
    # Write training completion status
    completion_path = os.path.join(base_dir, "status.json")
    with open(completion_path, "w", encoding="utf-8") as f:
        json.dump({"status": "completed", "eval_results": eval_results}, f, indent=2)
        
    print("Fine-tuning completed successfully!")

if __name__ == "__main__":
    main()
