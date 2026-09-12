# PhoneLLM Alpha 1 on a 48 GB Apple-silicon Mac

## Recommendation

For a first local Pipecat test, use the community 6-bit MLX checkpoint:
`mstyslavity/phonellm-alpha-1-mlx-6Bit`. It is about 25.67 GB on disk (23.90 GiB), uses the same hybrid Nemotron-H model configuration and chat template as the 8-bit MLX conversion, and its `tokenizer_config.json` declares the `qwen3_coder` tool parser. It has less published validation than the 8-bit conversion, so smoke-test tool calls before relying on it.

If it does not fit comfortably, create a 4-bit MLX conversion from the official BF16 checkpoint. MLX's converter supports affine 4-bit quantization with group size 64 and the Nemotron-H architecture is supported by mlx-lm 0.31.2/0.31.3. A mixed `mixed_4_6` recipe is also available, but should be benchmarked rather than assumed to be better. The conversion needs temporary disk space for the 63.16 GB BF16 source and the output, and may have high transient memory use.

A calibrated Q4_K_M GGUF is the best fallback if llama.cpp is preferred. The published `Null-Byte` Q4_K_M is 24.52 GB (22.83 GiB) and uses an imatrix, but this architecture causes llama.cpp quantizer fallbacks: the file is mostly Q5_0/Q8_0 rather than conventional Q4_K. Use a recent llama.cpp build with `--jinja`; the OpenAI tool-call compatibility is good in principle, but the custom template/parser path is less directly validated here than mlx-lm's path.

## Memory and quality facts

- Official BF16 weights: 63.16 GB / 58.82 GiB; 30B total parameters, about 3.5B active. Active parameters affect compute, not the memory needed to hold all weights.
- 8-bit MLX: 33.56 GB / 31.26 GiB. The conversion author measured about 33.6 GB peak generation memory and says 48 GB Macs may need a higher Metal wired-memory limit. Avoid it for this machine unless there is a reason to prioritize its better validation.
- 6-bit MLX: 25.67 GB / 23.90 GiB. This leaves materially more room for macOS, Pipecat, and the recurrent/attention cache.
- `Null-Byte` Q4_K_M GGUF: 24.52 GB / 22.83 GiB, imatrix-calibrated. `EryriLabs` also publishes Q3/Q4/Q8, but documents that the non-divisible tensor widths trigger higher-precision fallback types. A Q3 file saves space but is not the preferred quality point for tool-driven intake.
- The model card recommends `temperature=0` and `enable_thinking=false`. The shipped chat template defaults thinking on.

## Tool-call compatibility

The model's native generated representation is XML, for example `<tool_call><function=...>...`. This does not require an XML adapter when using `mlx_lm.server`:

1. The model emits XML.
2. mlx-lm detects the tool-call delimiters and invokes its `qwen3_coder` XML parser.
3. The server returns ordinary OpenAI-compatible streaming `tool_calls` with JSON-encoded arguments.
4. Pipecat's `OpenAILLMService` consumes those chunks and dispatches the registered function.

Only direct use of `mlx_lm.generate`/the model object requires parsing XML in application code. The 8-bit and 6-bit repos both carry the same XML chat template; the 6-bit repo's tokenizer config explicitly includes `tool_parser_type: qwen3_coder`.

## This project's integration boundary

`src/intake_bot/bot.py` currently constructs `AzureLLMService`. The minimal main-LLM change is to use Pipecat's `OpenAILLMService` with `base_url=http://127.0.0.1:8080/v1`, an arbitrary local API key, `model="default_model"`, and `temperature=0`. The model server command should set `--chat-template-args '{"enable_thinking": false}'` and `--temp 0`.

The project's separate `Classifier` still constructs `AsyncAzureOpenAI` directly and asks for JSON response format. Switching the conversational Pipecat service does not make that classifier local; leave Azure configured for full-flow tests, or handle that as a separate compatibility change. STT and TTS remain Deepgram services.

## Primary sources

- [Official PhoneLLM model card](https://huggingface.co/pipecat-ai/phonellm-alpha-1)
- [8-bit MLX model card and measurements](https://huggingface.co/blkorka/phonellm-alpha-1-8bit-mlx)
- [6-bit MLX checkpoint](https://huggingface.co/mstyslavity/phonellm-alpha-1-mlx-6Bit)
- [Imatrix Q4_K_M checkpoint](https://huggingface.co/Null-Byte/PhoneLLM-alpha-1-Q4_K_M)
- [mlx-lm v0.31.3 XML parser](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/tool_parsers/qwen3_coder.py) and [server](https://github.com/ml-explore/mlx-lm/blob/v0.31.3/mlx_lm/server.py)
- [Pipecat v1.10 OpenAI service](https://github.com/pipecat-ai/pipecat/blob/v1.10.0/src/pipecat/services/openai/base_llm.py)
- [llama.cpp function-calling documentation](https://github.com/ggml-org/llama.cpp/blob/master/docs/function-calling.md)
