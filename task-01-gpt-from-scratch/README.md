# Task 01: GPT from Scratch

A small **GPT-style language model** (decoder-only Transformer) built from scratch in PyTorch. It works at the character level: given some characters, it predicts the next one, and by repeating this it generates new Shakespeare-like text.

This was built by following Andrej Karpathy's ["Let's build GPT: from scratch, in code, spelled out"](https://www.youtube.com/watch?v=kCc8FmEb1nY) (Neural Networks: Zero to Hero series), with my own notes on what each step does and what I learnt.

## What's in the notebook

1. Loading and exploring the Tiny Shakespeare dataset (~1.1M characters)
2. A character-level tokenizer (encode / decode, vocabulary of 65)
3. Train/validation split and batching
4. A baseline Bigram Language Model
5. The maths trick behind self-attention (loops → matrix multiply → softmax)
6. Self-attention, scaled attention, multi-head attention, feed-forward layers, residual connections and LayerNorm
7. The full GPT model, trained and used to generate text

## How to run

Open [`gpt_from_scratch.ipynb`](./gpt_from_scratch.ipynb) in Jupyter or Google Colab and run the cells in order. The first cell downloads the dataset automatically. A GPU makes the final training step much faster but isn't required.

```bash
pip install -r requirements.txt
```

## Dataset

[Tiny Shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt): a single text file of Shakespeare's plays.
