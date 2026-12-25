# Models

Latch gives each job its own model. The default is one local model for everything it does, and nothing leaves your computer.

Facts about other companies' services on this page were read from their documentation on 30 November 2026. Names, prices and limits change often, so check the provider before you rely on them.

## Jobs

| Job | What it does | What to pick |
|---|---|---|
| Main | Answers you and proposes changes. Needs tool calling | The strongest model you are willing to use |
| Fallback | Takes over when the main model is rate limited or unreachable | A different provider, or your local model so that work continues offline |
| Reviewer | Gives a second opinion on a change when you press **Second opinion** | A strong model, ideally not the one that wrote the change |
| Helper | Summarizes earlier turns that no longer fit | Something small and cheap |
| Worker | Takes reading jobs the main model hands it with `ask_worker`, such as finding where something is done | Something cheap that handles tools well, such as your local model under a cloud main model |

Only Main is required.

The worker starts without the conversation, can only list, search and read project files, and answers in at most about 1,500 tokens, naming the files it read. It cannot change anything, run commands or reach the web. A small worker can be wrong, so the main model is told to read a file itself before changing it. With `qwen3.5:4b` as both main and worker, asking for the worker got the right answer in 3 of 3 runs; unasked, the model searched by itself. A cloud worker receives the files it reads. Choose them in **Panel > Model**.

Suggested starting points:

| Situation | Main | Fallback | Reviewer | Helper |
|---|---|---|---|---|
| Nothing leaves your computer | `qwen3.5:4b` | none | none | `qwen3.5:0.8b` |
| Free cloud plus local | `gemini-4-hydrogen` | `qwen3.5:4b` | `gemini-3.8-flash` | `qwen3.5:0.8b` |
| Paid, quality first | `claude-sonnet-5-5` or `gpt-6.1-terra` | another provider | `claude-opus-5-5` or `gpt-6.2-sol` | `claude-haiku-5-5` or `gpt-6-luna` |

These are suggestions, not measurements. Latch's benchmark has only been run with `qwen3.5:4b`. To compare:

```powershell
python evals/run.py --provider gemini --model gemini-3.8-flash
```

A local helper beside a local main model means Ollama holds, or swaps, two models. On 8 GB of video memory this can make replies slower.

## Add a key

Latch has no box for keys, never shows them and never writes them. Use either:

- an environment variable, such as `GEMINI_API_KEY`, set before you start Latch, or
- a line `GEMINI_API_KEY=your-key` in the file `state/.env`, which you create yourself.

`state/` is ignored by git and the model's file tools cannot read `.env` files. The file is read on each request, so no restart is needed. Then choose the provider in **Panel > Model** and agree to send your code to it.

| Provider | Variable |
|---|---|
| Google Gemini | `GEMINI_API_KEY` |
| OpenAI | `OPENAI_API_KEY` |
| Anthropic | `ANTHROPIC_API_KEY` |
| OpenRouter | `OPENROUTER_API_KEY` |
| Groq | `GROQ_API_KEY` |
| Mistral | `MISTRAL_API_KEY` |
| DeepSeek | `DEEPSEEK_API_KEY` |
| NVIDIA NIM | `NVIDIA_API_KEY` |
| Your own server | `LATCH_CUSTOM_KEY` (optional), address in `LATCH_CUSTOM_URL` |

## Google Gemini

Latch uses Google's [OpenAI-compatible endpoint](https://aistudio.google.com/docs/openai), which Google marks as beta for some features.

**Models** ([list](https://aistudio.google.com/docs/models), [prices](https://aistudio.google.com/docs/pricing)):

| Model | Free tier | Paid, per million tokens in / out | Notes |
|---|---|---|---|
| `gemini-4-hydrogen` | yes | $1.50 / $7.50 | Google's suggestion for coding. About 1M tokens in, 65k out |
| `gemini-3.8-flash` | yes | $0.75 / $3.75 until 31 Dec 2026 | |
| `gemini-3.5-flash-lite` | yes | $0.30 / $2.50 | Cheapest of these |
| `gemini-3.6-flash` | yes | see Google | |

The other Gemini 4 models and `gemini-3.1-pro-preview` have no free tier. `gemini-2.5-pro` and `gemini-2.5-flash` are shut down on 1 December 2026.

**Limits** ([documentation](https://aistudio.google.com/docs/rate-limits)):

- Limits count requests per minute, tokens per minute and requests per day.
- They apply to a Google project, not to a single key.
- The daily count resets at midnight Pacific time.
- Google does not publish the numbers per model in its documentation. Yours are shown at <https://aistudio.google.com/rate-limit>.
- Over a limit, the API answers 429 `RESOURCE_EXHAUSTED`.

One agent reply can take up to 25 requests before it pauses, so a free daily allowance goes faster than the number of messages suggests.

**Privacy** ([terms](https://aistudio.google.com/docs/terms)): on the free tier Google may use your prompts and replies to improve its products, and people may read them. On the paid tier it does not. Users in the European Economic Area, Switzerland and the United Kingdom get the paid-tier terms on both.

**Thought signatures** ([documentation](https://aistudio.google.com/docs/thought-signatures)): Gemini 3 and later attach a signature to tool calls and refuse the next request without it. Latch stores it and sends it back. For tool calls that another model made, it sends Google's documented value for skipping the check.

## Other providers

| Provider | Good to know |
|---|---|
| [OpenAI](https://developers.openai.com/api/docs/guides/reasoning) | `gpt-6.1-terra` ($1 / $5), `gpt-6.2-sol` ($2 / $10), `gpt-6-luna` ($0.10 / $0.50), `gpt-6.2-astra` ($8 / $40). Its docs say some of the newest models offer tools only through the Responses API, which Latch does not use |
| [Anthropic](https://platform.claude.com/docs/en/build-with-claude/thinking) | `claude-opus-5-5`, `claude-sonnet-5-5`, `claude-haiku-5-5`, `claude-fable-5-2`. Latch returns reasoning blocks with tool results as the API requires |
| [OpenRouter](https://openrouter.ai/docs/api-reference/limits) | Many models behind one key. `:free` models allow 20 requests a minute and 50 a day (1,000 a day after buying $10 of credit) |
| [Groq](https://console.groq.com/docs/rate-limits) | Fast open models. The free tier allows about 30 requests and 8,000 tokens a minute, so Latch sends it 8k of context unless you choose more |
| [DeepSeek](https://api-docs.deepseek.com/guides/thinking_mode/) | `deepseek-flash`, `deepseek-v4-pro`. Limits are on simultaneous requests |
| [NVIDIA NIM](https://build.nvidia.com) | `nvidia/nemotron-3.5-super-vl-120b-a12b`. The free developer tier allows about 40 requests a minute. Check NVIDIA's terms before sending private code |
| Mistral | Pick from the list the app loads |
| Your own server | LM Studio, llama.cpp, vLLM and similar. `https` is required for another machine |

## Local models

For 8 GB of video memory, from the [Ollama library](https://ollama.com/library/qwen3.5). Sizes are approximate and depend on the version you pull.

| Model | Fit | Use |
|---|---|---|
| `qwen3.5:4b` | fits, even at 64k context (5.2 GB) | The tested default: tools, thinking and images |
| `qwen3.5:2b` | fits | Faster, weaker |
| `qwen3.5:0.8b` | fits | Helper summaries |
| `qwen3.5:9b` | borderline (about 7 GB) | May spill into main memory and slow down |
| `gemma4:e2b` | fits | Small, with tools |
| `gemma4:e4b` | borderline | Tools |

Too large for 8 GB: `devstral-small-2:24b`, `gemma4:26b` and up, `qwen3.5:27b` and up, `qwen3-coder-next`.

## Other kinds of models

Latch does not use these yet.

| Kind | What it would add | Examples |
|---|---|---|
| Embedding | Search code by meaning, not only by exact words | [`qwen3-embedding:0.6b`](https://ollama.com/search?c=embedding), `embeddinggemma`, `nomic-embed-text`, `bge-m3` |
| Reranker | Order search results better | None found in the Ollama library |
| Fill-in-the-middle | Code completion in an editor | `codegemma:2b` |

Embedding search is the most useful next addition. See the [roadmap](../ROADMAP.md).
