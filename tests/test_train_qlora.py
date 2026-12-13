import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from customer_support_llm.training import train_qlora  # noqa: E402


class TrainQloraTests(unittest.TestCase):
    def test_bnb_config_uses_nf4_with_double_quantization(self) -> None:
        config = train_qlora.make_bnb_config(compute_dtype=torch.float16)

        self.assertTrue(config.load_in_4bit)
        self.assertEqual(config.bnb_4bit_quant_type, "nf4")
        self.assertTrue(config.bnb_4bit_use_double_quant)
        self.assertEqual(config.bnb_4bit_compute_dtype, torch.float16)

    def test_train_qlora_uses_paged_8bit_optimizer(self) -> None:
        with mock.patch.object(train_qlora, "train_lora") as fake_train_lora:
            train_qlora.train_qlora("model", "tokenizer", [], [], Path("out"), max_steps=1)

        kwargs = fake_train_lora.call_args.kwargs
        self.assertEqual(kwargs["optim"], "paged_adamw_8bit")
        self.assertEqual(kwargs["max_steps"], 1)

    @unittest.skipIf(torch.cuda.is_available(), "Only checks the CPU message.")
    def test_quantized_model_needs_a_gpu(self) -> None:
        with self.assertRaises(RuntimeError):
            train_qlora.load_quantized_model_and_tokenizer()


if __name__ == "__main__":
    unittest.main()
