"""QLoRA fine-tune of Inkling 2 Mini on Kaggle (2x T4), driven by a YAML config.

Ported from the original notebook (itself based on Unsloth's Kaggle notebook,
LGPL-3.0). The training logic is unchanged: 4-bit base, LoRA adapter, loss on
the model's replies only, checkpoints uploaded to a private Hugging Face repo,
automatic resume, and a clean stop before Kaggle's session limit.

    python src/train.py --config configs/smoke.yaml

Environment:
    HF_TOKEN              Hugging Face token with write access
    QUILL_SESSION_START   unix time the Kaggle session started (for max_hours)
"""
import argparse, hashlib, json, math, os, sys, time

SESSION_START = float(os.environ.get("QUILL_SESSION_START", time.time()))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def load_config(path):
    import yaml
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg["learning_rate"] = float(cfg["learning_rate"])   # YAML reads "2e-5" as a string
    return cfg


def code_hash():
    """Hash of the code that shapes training, so resume never mixes code versions."""
    h = hashlib.sha256()
    for name in ("prepare_data.py", "train.py"):
        with open(os.path.join(HERE, name), "rb") as f:
            h.update(f.read())
    return h.hexdigest()[:16]


def resolve_repo(api, repo):
    if not repo or "/" in repo:
        return repo
    return f"{api.whoami()['name']}/{repo}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--work-dir", default="/kaggle/working" if os.path.isdir("/kaggle/working") else "outputs")
    args = p.parse_args()
    cfg = load_config(args.config)
    smoke = bool(cfg.get("smoke"))

    # --- GPUs and Hugging Face access (notebook cells 3) ---
    import torch
    total_gb = sum(torch.cuda.get_device_properties(i).total_memory
                   for i in range(torch.cuda.device_count())) / 2**30
    assert total_gb >= 28, f"Only {total_gb:.1f} GB of GPU memory. Select the GPU T4 x2 accelerator."

    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    has_token = bool(os.environ.get("HF_TOKEN"))
    repo = resolve_repo(api, cfg.get("hf_repo")) if has_token else None
    if not smoke:
        assert repo, "Real runs need HF_TOKEN and hf_repo, otherwise progress can be lost."
    if repo:
        api.create_repo(repo, private=True, exist_ok=True)   # fails now if the token cannot write
        print("Uploads go to", repo, "(private)")
    else:
        print("No HF_TOKEN: nothing will be uploaded.")

    # --- Load the model in 4-bit (cell 4) ---
    from unsloth import FastModel
    model, tokenizer = FastModel.from_pretrained(
        model_name=cfg["base_model"],
        max_seq_length=cfg["max_seq_length"],
        load_in_4bit=True,
        full_finetuning=False,
    )

    # --- LoRA adapter (cell 5) ---
    model = FastModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=cfg.get("finetune_mlp_modules", True),
        r=cfg["lora_r"],
        lora_alpha=cfg.get("lora_alpha", cfg["lora_r"]),
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=cfg["seed"],
    )

    # --- Data (cells 6-7) ---
    from datasets import Dataset
    from prepare_data import build_dataset_texts
    texts, reports, _ = build_dataset_texts(
        cfg["datasets"], tokenizer, cfg["max_seq_length"], cfg["seed"], smoke=smoke)
    dataset = Dataset.from_dict({"text": texts})
    print(f"\nTotal examples: {len(dataset)}\n\nOne formatted example:\n")
    print(dataset[0]["text"])

    # --- Trainer, checkpoints and time limit (cell 8) ---
    from trl import SFTTrainer, SFTConfig
    from transformers import TrainerCallback

    max_steps = cfg.get("max_steps") or math.ceil(len(dataset) / cfg["grad_accum"]) * cfg["epochs"]
    output_dir = os.path.join(args.work_dir, "outputs")

    data_hash = hashlib.sha256()
    for t in dataset["text"]:
        data_hash.update(t.encode("utf-8", "replace") + b"\0")
    run_config = {"data": data_hash.hexdigest(), "code": code_hash(), "base_model": cfg["base_model"],
                  "max_steps": max_steps, "max_seq_length": cfg["max_seq_length"],
                  "grad_accum": cfg["grad_accum"], "lr": cfg["learning_rate"], "lora_r": cfg["lora_r"],
                  "lora_alpha": cfg.get("lora_alpha", cfg["lora_r"]),
                  "finetune_mlp_modules": cfg.get("finetune_mlp_modules", True), "seed": cfg["seed"]}

    class UploadCheckpoint(TrainerCallback):
        def on_save(self, args, state, control, **kwargs):
            folder = f"{args.output_dir}/checkpoint-{state.global_step}"
            with open(f"{folder}/run_config.json", "w") as f:
                json.dump(run_config, f)
            if smoke or not repo:
                return
            try:
                api.upload_folder(repo_id=repo, folder_path=folder, path_in_repo="last-checkpoint",
                                  delete_patterns="*", commit_message=f"step {state.global_step}")
                print(f"Uploaded checkpoint at step {state.global_step}")
            except Exception as e:  # keep training; the next save tries again
                print(f"WARNING: upload failed at step {state.global_step}: {e}")

    class TimeLimit(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if time.time() - SESSION_START > cfg["max_hours"] * 3600:
                print("Time limit reached: saving and stopping.")
                control.should_save = True
                control.should_training_stop = True

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        callbacks=[UploadCheckpoint(), TimeLimit()],
        args=SFTConfig(
            dataset_text_field="text",
            max_length=cfg["max_seq_length"],
            per_device_train_batch_size=1,
            gradient_accumulation_steps=cfg["grad_accum"],
            max_steps=max_steps,
            warmup_steps=min(50, max(1, max_steps // 20)),
            learning_rate=cfg["learning_rate"],
            lr_scheduler_type="linear",
            optim="adamw_8bit",
            weight_decay=0.001,
            logging_steps=1,
            save_strategy="steps",
            save_steps=cfg["save_steps"],
            save_total_limit=2,
            seed=cfg["seed"],
            output_dir=output_dir,
            report_to="none",
        ),
    )
    print(f"{max_steps} steps. Rough time at ~28 s/step: {max_steps * 28 / 3600:.1f} hours")

    # --- Loss on the model's replies only (cell 9) ---
    from unsloth.chat_templates import train_on_responses_only
    trainer = train_on_responses_only(trainer, instruction_part="<|message_user|>",
                                      response_part="<|message_model|>")
    assert all(any(x != -100 for x in row["labels"]) for row in trainer.train_dataset), \
        "Some rows have nothing to learn from."
    text_tokenizer = getattr(tokenizer, "tokenizer", tokenizer)
    space = text_tokenizer(" ", add_special_tokens=False).input_ids[0]
    sample = trainer.train_dataset[0]
    print(tokenizer.decode(sample["input_ids"]))
    print("=" * 30, "(only this part is trained on)")
    print(tokenizer.decode([space if x == -100 else x for x in sample["labels"]]))

    # --- Train, resuming from the last uploaded checkpoint (cell 10) ---
    resume_path = None
    if not smoke and any(f.startswith("last-checkpoint/") for f in api.list_repo_files(repo)):
        local = os.path.join(args.work_dir, "resume")
        snapshot_download(repo, allow_patterns=["last-checkpoint/*"], local_dir=local)
        resume_path = os.path.join(local, "last-checkpoint")
        with open(f"{resume_path}/run_config.json") as f:
            saved = json.load(f)
        changed = [k for k in run_config if saved.get(k) != run_config[k]]
        assert not changed, f"Settings, code or data changed since the checkpoint: {changed}. Use a new hf_repo."
        with open(f"{resume_path}/trainer_state.json") as f:
            done = json.load(f)["global_step"]
        assert done < max_steps, f"This run already finished. The adapter is in {repo}, folder 'final'."
        print(f"Resuming from step {done} of {max_steps}")

    stats = trainer.train(resume_from_checkpoint=resume_path)
    print(f"Stopped at step {trainer.state.global_step} of {max_steps} "
          f"after {stats.metrics['train_runtime'] / 3600:.2f} hours "
          f"({stats.metrics['train_runtime'] / max(1, trainer.state.global_step):.1f} s/step this session)")
    for i in range(torch.cuda.device_count()):
        print(f"cuda:{i} peak memory: {torch.cuda.max_memory_reserved(i) / 2**30:.2f} GB")

    # --- Save the adapter (cell 11) ---
    final_dir = os.path.join(args.work_dir, "quill_lora")
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    with open(os.path.join(final_dir, "quill_run.json"), "w") as f:
        json.dump({"run_name": cfg["run_name"], "run_config": run_config, "datasets": reports,
                   "steps_done": trainer.state.global_step}, f, indent=2)
    if repo:
        folder = "smoke" if smoke else ("final" if trainer.state.global_step >= max_steps else "partial")
        api.upload_folder(repo_id=repo, folder_path=final_dir, path_in_repo=folder)
        print(f"Adapter uploaded to {repo}/{folder}")
    print("Adapter saved to", final_dir)


if __name__ == "__main__":
    main()
