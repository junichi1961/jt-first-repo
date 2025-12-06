# jt-first-repo

This is my first test repository on GitHub. I am learning how to use GitHub.

## Small language model demo

The repository includes a tiny, dependency-free bigram language model in
`small_llm.py`. Train (on a built-in toy corpus) and generate example output
with:

```bash
python small_llm.py --samples 3 --max_tokens 10
```

You can optionally provide a prompt to guide generation and compute the prompt
perplexity:

```bash
python small_llm.py --prompt "language models" --samples 2 --max_tokens 8
```
