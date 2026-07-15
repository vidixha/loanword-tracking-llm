"""Fully offline tiny model for CPU smoke tests.

Builds a randomly initialized 4-layer Llama-architecture model plus a
byte-level BPE tokenizer trained locally on the experiment's own sentences,
saved in standard HF format. This exercises the real production code path —
``AutoTokenizer``/``AutoModelForCausalLM`` loading, fast-tokenizer offset
mappings, multi-subtoken spans, hidden-state extraction, probing, plots —
without any network access or GPU. Probe results on random weights are
meaningless by design; the smoke test asserts pipeline mechanics, not science.
"""

from __future__ import annotations

from pathlib import Path


def build_tiny_model(save_dir: Path, corpus: list[str], vocab_size: int = 2000,
                     hidden_size: int = 64, n_layers: int = 4, seed: int = 0) -> Path:
    """Create and save a tiny random LlamaForCausalLM + BPE tokenizer."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<s>", "</s>", "<pad>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(corpus, trainer=trainer)

    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token="<s>", eos_token="</s>", pad_token="<pad>",
    )
    fast.save_pretrained(save_dir)

    torch.manual_seed(seed)
    config = LlamaConfig(
        vocab_size=fast.vocab_size,
        hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        num_hidden_layers=n_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        bos_token_id=fast.bos_token_id,
        eos_token_id=fast.eos_token_id,
        pad_token_id=fast.pad_token_id,
    )
    model = LlamaForCausalLM(config)
    model.save_pretrained(save_dir)
    return save_dir
