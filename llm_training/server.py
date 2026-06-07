import os
import sys
import json
import time
import subprocess
import threading
import torch
torch.set_num_threads(4)
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS


app = Flask(__name__, static_folder='static', static_url_path='/static')
CORS(app)

# Global variables to track models and training
training_process = None
training_thread = None
loaded_models = {}
base_dir = os.path.dirname(os.path.abspath(__file__))
train_log_path = os.path.join(base_dir, "train.log")
metrics_path = os.path.join(base_dir, "metrics.json")
status_path = os.path.join(base_dir, "status.json")
model_output_dir = os.path.join(base_dir, "trained_mehsana_model")

# Helper to load model into memory
def get_model_and_tokenizer(model_type):
    global loaded_models
    
    if model_type in loaded_models:
        return loaded_models[model_type]
        
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    print(f"Loading {model_type} model into memory...")
    if model_type == "base":
        model_name = "distilgpt2"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
    elif model_type == "fine_tuned":
        model_name = model_output_dir
        if not os.path.exists(model_name):
            raise ValueError("Fine-tuned model has not been trained yet.")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    model.config.pad_token_id = model.config.eos_token_id
    
    loaded_models[model_type] = (model, tokenizer)
    print(f"Loaded {model_type} model successfully.")
    return loaded_models[model_type]

# Running training process
def run_training_subprocess():
    global training_process
    
    # Preprocess dataset first to make sure it's ready
    # Sample only 1500 records by default to keep CPU training reasonable (~5 mins)
    preprocess_script = os.path.join(base_dir, "preprocess.py")
    train_script = os.path.join(base_dir, "train.py")
    
    # Resolve virtualenv python executable
    root_dir = os.path.dirname(base_dir)
    venv_python = os.path.join(root_dir, ".venv", "Scripts", "python.exe")
    if not os.path.exists(venv_python):
        venv_python = sys.executable # Fallback to system python
        
    # Open log file
    with open(train_log_path, "w", encoding="utf-8") as log_file:
        log_file.write("--- STARTING DATA PREPROCESSING ---\n")
        log_file.flush()
        
        # 1. Run preprocessing
        try:
            p_prep = subprocess.run(
                [venv_python, preprocess_script, "--limit_records", "60"],
                stdout=log_file,
                stderr=log_file,
                text=True,
                check=True
            )
            log_file.write("\n--- PREPROCESSING COMPLETED ---\n")
            log_file.write("--- STARTING MODEL TRAINING ---\n")
            log_file.flush()
        except subprocess.CalledProcessError as e:
            log_file.write(f"\nPreprocessing failed: {e}\n")
            log_file.flush()
            with open(status_path, "w") as sf:
                json.dump({"status": "failed", "error": f"Preprocessing failed: {e}"}, sf)
            return

        # 2. Run training (1 epoch is usually good for a fast CPU demo, 2-3 is better if time permits)
        try:
            # We set epochs=1, batch_size=2
            training_process = subprocess.Popen(
                [venv_python, train_script, "--epochs", "1", "--batch_size", "2"],
                stdout=log_file,
                stderr=log_file,
                text=True
            )
            
            # Write initial status
            with open(status_path, "w") as sf:
                json.dump({"status": "running", "pid": training_process.pid}, sf)
                
            # Wait for completion
            training_process.wait()
            
            if training_process.returncode == 0:
                log_file.write("\n--- TRAINING SUCCESSFULLY COMPLETED ---\n")
                log_file.flush()
                # Status is written by train.py on successful completion
            else:
                log_file.write(f"\nTraining exited with code: {training_process.returncode}\n")
                log_file.flush()
                with open(status_path, "w") as sf:
                    json.dump({"status": "failed", "error": f"Training process returned code {training_process.returncode}"}, sf)
                    
        except Exception as ex:
            log_file.write(f"\nException during training process: {ex}\n")
            log_file.flush()
            with open(status_path, "w") as sf:
                json.dump({"status": "failed", "error": str(ex)}, sf)
        finally:
            training_process = None

@app.route('/')
def index():
    return app.send_static_file('index.html')

@app.route('/api/train', methods=['POST'])
def trigger_train():
    global training_process, training_thread
    
    # Check if already running
    if training_process is not None:
        return jsonify({"status": "already_running", "message": "Model training is already in progress."}), 400
        
    # Reset files
    if os.path.exists(train_log_path):
        os.remove(train_log_path)
    if os.path.exists(metrics_path):
        os.remove(metrics_path)
    if os.path.exists(status_path):
        os.remove(status_path)
        
    # Remove cached fine-tuned model if we are re-training
    if "fine_tuned" in loaded_models:
        del loaded_models["fine_tuned"]
        
    # Start thread
    training_thread = threading.Thread(target=run_training_subprocess)
    training_thread.start()
    
    return jsonify({"status": "started", "message": "Preprocessing and fine-tuning pipeline triggered successfully."})

@app.route('/api/train/status', methods=['GET'])
def get_train_status():
    status_data = {"status": "not_started"}
    if os.path.exists(status_path):
        try:
            with open(status_path, "r", encoding="utf-8") as sf:
                status_data = json.load(sf)
        except Exception:
            # Handle race condition when file is being written
            if training_process is not None:
                status_data = {"status": "running"}
                
    # Read metrics history
    metrics_data = []
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path, "r", encoding="utf-8") as mf:
                metrics_data = json.load(mf)
        except Exception:
            pass
            
    # Read last 50 lines of logs
    logs_tail = ""
    if os.path.exists(train_log_path):
        try:
            with open(train_log_path, "r", encoding="utf-8") as lf:
                lines = lf.readlines()
                logs_tail = "".join(lines[-50:])
        except Exception:
            pass
            
    return jsonify({
        "status": status_data.get("status", "not_started"),
        "error": status_data.get("error", None),
        "metrics": metrics_data,
        "logs": logs_tail
    })

@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json or {}
    prompt = data.get("prompt", "")
    model_type = data.get("model_type", "fine_tuned") # "fine_tuned" or "base"
    
    if not prompt:
        return jsonify({"error": "Prompt cannot be empty"}), 400
        
    if model_type == "fine_tuned" and not os.path.exists(model_output_dir):
        return jsonify({
            "error": "not_trained", 
            "response": "The model has not been trained yet. Please visit the Training Dashboard tab and click 'Start Training' to train the model first!"
        })
        
    try:
        model, tokenizer = get_model_and_tokenizer(model_type)
        
        # Format input prompt (exact structure model was trained on)
        formatted_prompt = f"### Instruction:\n{prompt}\n\n### Response:\n"
        
        input_ids = tokenizer.encode(formatted_prompt, return_tensors="pt")
        
        # Generate tokens
        start_time = time.time()
        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=128,
                pad_token_id=tokenizer.eos_token_id,
                no_repeat_ngram_size=2,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                temperature=0.7
            )
        generation_time = time.time() - start_time
        
        # Decode and post-process
        full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
        
        # Extract the Response block
        response_marker = "### Response:\n"
        if response_marker in full_text:
            response = full_text.split(response_marker)[-1].strip()
        else:
            response = full_text.replace(formatted_prompt, "").strip()
            
        # Clean up any residual markers in case model outputs instruction headers
        if "### Instruction" in response:
            response = response.split("### Instruction")[0].strip()
            
        return jsonify({
            "model_type": model_type,
            "response": response,
            "generation_time_sec": round(generation_time, 2)
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e), "response": f"An error occurred during text generation: {e}"}), 500

if __name__ == "__main__":
    # Start web server on port 5000
    app.run(host="0.0.0.0", port=5000, debug=True)
