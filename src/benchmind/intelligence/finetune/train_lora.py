"""QLoRA fine-tuning scaffold for Llama 3.1 8B Instruct.

TODO: Full implementation requires:
- GPU environment (SageMaker ml.g5.2xlarge or equivalent)
- Llama 3.1 8B model weights (HuggingFace access)
- bitsandbytes, peft, trl, transformers packages

This module provides the configuration and training loop structure.
Actual training should be run on a GPU instance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from loguru import logger


@dataclass
class LoRAConfig:
    """QLoRA fine-tuning configuration."""

    # Base model
    base_model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct"
    trust_remote_code: bool = True

    # Quantization (4-bit QLoRA)
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True

    # LoRA
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )

    # Training
    num_epochs: int = 3
    per_device_train_batch_size: int = 4
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.03
    max_seq_length: int = 2048
    weight_decay: float = 0.01
    fp16: bool = True

    # Data
    training_data_path: str = "data/processed/tactical_narratives.jsonl"
    output_dir: str = "models/llama-hockey-lora"

    # Logging
    logging_steps: int = 10
    save_steps: int = 100
    eval_steps: int = 100


def train_lora(config: LoRAConfig | None = None) -> None:
    """Run QLoRA fine-tuning on Llama 3.1 8B.

    TODO: Implement the full training pipeline:

    1. Load base model with 4-bit quantization:
       ```python
       from transformers import AutoModelForCausalLM, BitsAndBytesConfig
       bnb_config = BitsAndBytesConfig(
           load_in_4bit=True,
           bnb_4bit_quant_type="nf4",
           bnb_4bit_compute_dtype=torch.float16,
           bnb_4bit_use_double_quant=True,
       )
       model = AutoModelForCausalLM.from_pretrained(
           config.base_model, quantization_config=bnb_config
       )
       ```

    2. Apply LoRA adapters:
       ```python
       from peft import LoraConfig, get_peft_model
       peft_config = LoraConfig(
           r=config.lora_rank,
           lora_alpha=config.lora_alpha,
           target_modules=config.target_modules,
           lora_dropout=config.lora_dropout,
           task_type="CAUSAL_LM",
       )
       model = get_peft_model(model, peft_config)
       ```

    3. Load and format training data (Alpaca format)

    4. Train with SFTTrainer:
       ```python
       from trl import SFTTrainer
       trainer = SFTTrainer(
           model=model,
           train_dataset=dataset,
           args=training_args,
           max_seq_length=config.max_seq_length,
       )
       trainer.train()
       ```

    5. Save LoRA adapters and merge with base model

    6. Log to MLflow

    Args:
        config: Training configuration.
    """
    config = config or LoRAConfig()
    logger.info("QLoRA fine-tuning scaffold — not yet implemented")
    logger.info(f"Configuration: {config}")
    logger.info(
        "To implement: install bitsandbytes, peft, trl, transformers "
        "and run on a GPU instance (e.g., SageMaker ml.g5.2xlarge)"
    )
    raise NotImplementedError(
        "QLoRA fine-tuning requires GPU environment and model weights. "
        "See docstring for implementation guide."
    )


def merge_lora_weights(
    base_model_path: str,
    lora_adapter_path: str,
    output_path: str,
) -> None:
    """Merge LoRA adapters back into the base model.

    TODO: Implement:
    ```python
    from peft import PeftModel
    base_model = AutoModelForCausalLM.from_pretrained(base_model_path)
    model = PeftModel.from_pretrained(base_model, lora_adapter_path)
    merged = model.merge_and_unload()
    merged.save_pretrained(output_path)
    ```
    """
    raise NotImplementedError("LoRA weight merging not yet implemented")
