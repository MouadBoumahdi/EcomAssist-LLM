import json
import sys
import tempfile
import unittest
from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from customer_support_llm.inference.generate import generate_answer  # noqa: E402
from customer_support_llm.training.train_lora import (  # noqa: E402
    LORA_TARGET_MODULES,
    SYSTEM_PROMPT,
    load_training_data,
    make_lora_config,
    to_prompt_completion,
    train_lora,
)

# A short ChatML template, the same format Qwen uses.
CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"
)


def make_tiny_tokenizer():
    """Build a small word tokenizer so the test needs no download."""
    words = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "[UNK]",
        "system",
        "user",
        "assistant",
    ]
    for word in SYSTEM_PROMPT.replace(".", " ").replace(",", " ").split():
        words.append(word)
    words.extend(["where", "is", "my", "order", "track", "it", "here", "refund", "\n"])

    vocabulary = {}
    for word in words:
        if word not in vocabulary:
            vocabulary[word] = len(vocabulary)

    word_model = models.WordLevel(vocab=vocabulary, unk_token="[UNK]")
    tokenizer = Tokenizer(word_model)
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>"],
    )
    fast_tokenizer.chat_template = CHAT_TEMPLATE
    return fast_tokenizer


def make_tiny_model(tokenizer):
    """Build a very small random Qwen2 model with the same layer names."""
    config = Qwen2Config(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
    )
    return Qwen2ForCausalLM(config)


def write_jsonl(file_path, records):
    with file_path.open("w", encoding="utf-8") as output_file:
        for record in records:
            output_file.write(json.dumps(record) + "\n")


class TrainLoraTests(unittest.TestCase):
    def test_prompt_completion_keeps_answer_separate(self) -> None:
        record = {"instruction": "where is my order", "response": "track it here"}

        example = to_prompt_completion(record)

        self.assertEqual(example["prompt"][0]["role"], "system")
        self.assertEqual(example["prompt"][1]["content"], "where is my order")
        self.assertEqual(len(example["completion"]), 1)
        self.assertEqual(example["completion"][0]["role"], "assistant")
        self.assertEqual(example["completion"][0]["content"], "track it here")

    def test_lora_config_targets_attention_and_mlp(self) -> None:
        config = make_lora_config(rank=8, alpha=16)

        self.assertEqual(config.r, 8)
        self.assertEqual(config.lora_alpha, 16)
        self.assertEqual(set(config.target_modules), set(LORA_TARGET_MODULES))

    def test_tiny_training_run_saves_adapter(self) -> None:
        record = {
            "instruction": "where is my order",
            "response": "track it here",
            "category": "ORDER",
            "intent": "track_order",
            "flags": "B",
        }

        with tempfile.TemporaryDirectory() as temporary_dir:
            data_dir = Path(temporary_dir) / "processed"
            data_dir.mkdir()
            write_jsonl(data_dir / "train.jsonl", [record] * 8)
            write_jsonl(data_dir / "validation.jsonl", [record] * 2)

            train_dataset, eval_dataset = load_training_data(
                data_dir, max_train_samples=4
            )
            self.assertEqual(len(train_dataset), 4)
            self.assertEqual(train_dataset.column_names, ["prompt", "completion"])

            tokenizer = make_tiny_tokenizer()
            model = make_tiny_model(tokenizer)
            output_dir = Path(temporary_dir) / "lora"

            trainer, summary = train_lora(
                model,
                tokenizer,
                train_dataset,
                eval_dataset,
                output_dir,
                lora_config=make_lora_config(rank=4, alpha=8),
                max_steps=2,
                batch_size=2,
                gradient_accumulation_steps=1,
                max_length=64,
                eval_steps=1,
                logging_steps=1,
            )

            # The question tokens are hidden (-100): only the answer is learned.
            labels = trainer.train_dataset[0]["labels"]
            self.assertEqual(labels[0], -100)
            self.assertNotEqual(labels[-1], -100)

            self.assertEqual(summary["global_steps"], 2)
            self.assertEqual(summary["optimizer"], "adamw_torch")
            self.assertGreaterEqual(summary["training_minutes"], 0)
            self.assertLess(summary["trainable_parameters"], summary["total_parameters"])
            self.assertTrue((output_dir / "adapter" / "adapter_config.json").exists())
            self.assertTrue((output_dir / "training_summary.json").exists())

            answer = generate_answer(
                trainer.model, tokenizer, "where is my order", max_new_tokens=3
            )
            self.assertIsInstance(answer, str)


if __name__ == "__main__":
    unittest.main()
