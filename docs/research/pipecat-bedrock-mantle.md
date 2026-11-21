# Pipecat on Amazon Bedrock: native Runtime vs. Mantle

Verified 2026-11-21 against AWS documentation, Pipecat `v1.16.0` source, and the `intake-bot` checkout. This is a documentation and source check, not a live compatibility test.

## Recommendation

**For this bot, keep the existing OpenAI-compatible Chat Completions path.** Use `bedrock-runtime` at `/openai/v1` when the target model supports Chat Completions there (AWS’s current default recommendation). Use `bedrock-mantle` when the target model or capability requires it. In particular, **Bedrock Gemma 4 requires Mantle at `/openai/v1`, not `/v1`**. You do not need Pipecat’s AWS extra for either Chat Completions route. [1–4, 8, 10]

Use **`AWSBedrockLLMService`** as a separate integration if the deployment needs native `ConverseStream` with an AWS workload role. It works with eligible **Runtime** models, **not Mantle**. Pointing an AWS SDK client at a different hostname would not translate Converse into Chat Completions or Responses. [1, 5, 9]

## What works with which endpoint

| Pipecat path | URL and protocol | Authentication and authorization |
| --- | --- | --- |
| `pipecat.services.aws.llm.AWSBedrockLLMService` | `https://bedrock-runtime.<region>.amazonaws.com`; AWS SDK `ConverseStream` (`POST /model/{modelId}/converse-stream`) for pipeline turns, `Converse` for `run_inference()`. Consumes AWS event-stream events. No Mantle support or `base_url` option in this service. | Prefer the SDK credential chain (e.g. an ECS task role) and SigV4. Pipecat checks explicit AWS credentials, then the `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`/`AWS_SESSION_TOKEN` environment variables, then defers to the SDK chain. Set `aws_region` or `AWS_REGION` (default `us-east-1`). IAM needs `bedrock:InvokeModelWithResponseStream` for streaming and `bedrock:InvokeModel` for non-streaming. [5, 6, 9] |
| `OpenAILLMService` and this bot’s subclasses | Pass SDK `base_url` `https://bedrock-runtime.<region>.amazonaws.com/openai/v1` or `https://bedrock-mantle.<region>.api.aws/v1` **or** `/openai/v1` on Mantle, per model card. The SDK appends `/chat/completions`; give it the prefix, not the operation URL. Streams OpenAI Chat Completion SSE chunks. | Pass an **Amazon Bedrock API key** to `api_key`; this path sends it as `Authorization: Bearer …`, not an OpenAI key or AWS secret access key. AWS also supports SigV4 on the endpoint surfaces, but the stock Pipecat OpenAI client and the bot’s factory do not sign requests. IAM: Runtime `bedrock:InvokeModelWithResponseStream` for streaming, `bedrock:InvokeModel` for non-streaming; Mantle `bedrock-mantle:CreateInference`. [1, 2, 6, 10] |
| `OpenAIResponsesHttpLLMService` (not the current bot path) | The same **model-specific** OpenAI SDK base URLs; the SDK appends `/responses`. Pipecat uses `responses.create` over HTTP SSE, which matches AWS’s documented streaming transport. This is a protocol match, not proven end-to-end here. | Same Bearer setup; check [AWS’s Responses-specific permissions][3], including Runtime default-project authorization. The similarly named `OpenAIResponsesLLMService` instead uses a WebSocket (by default `wss://api.openai.com/v1/responses`); setting only `base_url` does not redirect its streaming connection. Do not assume Bedrock supports that WebSocket protocol. [3, 11] |

AWS documents Bedrock API keys for both endpoints, including a `boto3` example for native Runtime Converse. Pipecat’s native adapter does not expose a bearer `api_key` parameter; no bearer-mode claim is made here for its `aiobotocore` dependency. For the OpenAI-SDK route, inject the Bedrock token into the app’s configured `api_key` rather than assuming that the SDK reads `AWS_BEARER_TOKEN_BEDROCK`. AWS recommends short-term keys for production; they are Region-bound and expire after at most 12 hours (or the issuing session, if shorter). The current factory takes a key string at construction, so production needs a plan to refresh it and replace/rebuild the affected client, or a separately designed signing path. Endpoint access and permissions on the associated IAM principal still apply. [1, 6, 9, 10]

Runtime and Mantle are endpoint surfaces, not two different inference engines in AWS’s current documentation. Runtime supplies native Converse, cross-Region inference profiles and Guardrails; Mantle adds capabilities such as background Responses, server-side tools, and custom Projects/Workspaces. Client-side function calling is not a reason by itself to move to Mantle. Endpoint capabilities are not necessarily exposed by every Pipecat adapter: for example, v1.16.0’s native adapter does not populate `guardrailConfig`. Responses defaults to storing conversation state on AWS; Pipecat’s HTTP Responses service sends `store=False` by default. Keep that explicit behavior if evaluating Responses with intake data. [1, 3, 7, 9, 11]

## Model IDs, regions, and streaming caveats

| Model | Verified AWS route and ID |
| --- | --- |
| Gemma 4 26B-A4B / 31B | **Mantle only.** Use `https://bedrock-mantle.<region>.api.aws/openai/v1` with `google.gemma-4-26b-a4b` or `google.gemma-4-31b`. Their cards list Chat Completions, Responses and client-side tool calling, not Converse. `us-east-1` is listed on both cards. [4] |
| GPT OSS 120B | Runtime `openai.gpt-oss-120b-1:0`: Converse and Chat Completions (Chat base URL ends in `/openai/v1`), **not Responses**. Mantle `openai.gpt-oss-120b`: Chat Completions and Responses on `/v1`, **not `/openai/v1`**. AWS’s Mantle Chat streaming example uses this model. [2, 8] |
| Native Pipecat example | The v1.16.0 function-calling example uses the Runtime US inference profile `us.anthropic.claude-sonnet-4-6` with `aws_region="us-west-2"`; this is not a Mantle/OpenAI model alias. `AWSBedrockLLMService` defaults to `us.amazon.nova-lite-v1:0`; set `Settings(model=...)` explicitly for the chosen deployment. [5, 9] |

Check the [model endpoint matrix][4] and each model card’s **Programmatic Access**, region, and feature tables. For native Runtime, validate the inference profile (if required) and the foundation model’s `responseStreamingSupported` before relying on `ConverseStream`. A model supporting one API, region, or non-streaming invocation is not proof of streaming tool support on a different combination. AWS documents `client.models.list()` only on Mantle; on Runtime use AWS `ListFoundationModels`, `ListInferenceProfiles`, and the cards instead. [2, 4, 5, 8]

## Applying this to VLAS intake

The project requires `pipecat-ai>=1.16.0,<2` with selected extras; `uv.lock` and `intake-bot/.venv` resolve **Pipecat 1.16.0** and **OpenAI Python SDK 3.57.0**. No `aws` extra is selected, and `aiobotocore`/`botocore` are not installed in that venv. Pipecat 1.16.0’s `[aws]` extra adds `aiobotocore>=3,<4`; its native Bedrock module cannot import here without that dependency. The already-installed OpenAI path needs no new package. The sibling `pipecat/` source checkout is not the imported package; the examined files in the venv match upstream `v1.16.0`. See [project dependencies](../../pyproject.toml), [lockfile](../../uv.lock) and [tag packaging][9].

**Configuration-only candidate for Mantle Gemma 4** (non-secret values):

```dotenv
CONVERSATIONAL_LLM_PROVIDER=openai-compatible
OPENAI_COMPATIBLE_BASE_URL=https://bedrock-mantle.us-east-1.api.aws/openai/v1
OPENAI_COMPATIBLE_MODEL=google.gemma-4-26b-a4b
OPENAI_COMPATIBLE_DISABLE_THINKING=false
```

Supply the Bedrock API key as `OPENAI_COMPATIBLE_API_KEY` through the deployment’s secret mechanism. Set all three of model, base URL and key explicitly: the factory otherwise falls back to local oMLX defaults. `OPENAI_COMPATIBLE_DISABLE_THINKING=false` omits the oMLX-specific `chat_template_kwargs` payload; **it does not turn off reasoning on Bedrock**. To use Runtime GPT OSS 120B instead, change the base URL to `https://bedrock-runtime.us-east-1.amazonaws.com/openai/v1` and model to `openai.gpt-oss-120b-1:0`, with permissions appropriate to Runtime. See [`_build_conversational_llm` and `_build_openai_compatible_settings`](../../src/intake_bot/bot.py#L4396). The separate [classifier](../../src/intake_bot/services/classifier.py) has its own routing/client and is not switched by these settings.

**Before adopting a model**, run a separately authorized smoke test with synthetic intake data on the desired `CONVERSATIONAL_LLM_MODE` (default `PhoneLLMService`; `all_llm` selects `AllLLMService`). Check:

1. **Actual request and timing.** Pipecat sends `stream=True` and `stream_options={"include_usage": true}`; the bot additionally sets `temperature=0.0`, `top_p=1.0`, and `max_tokens=1024`. Check the selected endpoint/model accepts these fields and returns text and usage as expected; do not assume generic OpenAI compatibility covers every option. Measure time to first usable text, not just first HTTP chunk: `AllLLMService` buffers prose during tool-markup validation. Check interruption/cancellation and that reasoning or tool syntax does not reach TTS. [10]
2. **Native tool round-trip.** Confirm fragmented tool deltas produce the registered intake function, with matching call ID, arguments and tool result accepted on the next turn. Also verify sequential multi-tool behavior. Pipecat 1.16.0’s raw Chat Completions parser has known tool-index assumptions; the [local normalization layer](../../src/intake_bot/pipecat_tool_stream_workaround.py) used by both subclasses does not accept every possible stream shape (e.g. interleaved calls or multiple tools in one delta). Success on a text-only turn, on the deterministic language gate, or via markup recovery does not prove native tool calling.
3. **If moving to native Runtime or Responses instead**, treat that as a new provider implementation: preserve the current flow’s sequential function execution and verify dispatch, follow-up context, diagnostics and error/interrupt handling rather than assuming the OpenAI subclass behavior carries over.

## Primary sources

1. AWS [inference endpoints][1]: API surfaces, IAM, and endpoint-only capabilities.
2. AWS [Chat Completions][2]: both base paths, Mantle path exceptions and streaming example.
3. AWS [Responses API][3]: model/API availability, streaming, state, and authorization.
4. AWS [endpoint model matrix][4], [Gemma 4 26B-A4B](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-google-gemma-4-26b-a4b.html), and [Gemma 4 31B](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-google-gemma-4-31b.html).
5. AWS [ConverseStream API][5] and [inference prerequisites](https://docs.aws.amazon.com/bedrock/latest/userguide/inference-prereq.html).
6. AWS [Bedrock API keys][6] and [SDK credentials provider chain](https://docs.aws.amazon.com/sdkref/latest/guide/standardized-credentials.html).
7. AWS [client-side tool use][7].
8. AWS [GPT OSS 120B model card][8].
9. Pipecat [AWS Bedrock docs][9]; v1.16.0 [native service](https://github.com/pipecat-ai/pipecat/blob/v1.16.0/src/pipecat/services/aws/llm.py), [AWS credential resolver](https://github.com/pipecat-ai/pipecat/blob/v1.16.0/src/pipecat/services/aws/utils.py), [function-calling example](https://github.com/pipecat-ai/pipecat/blob/v1.16.0/examples/function-calling/function-calling-aws.py), and [package extras](https://github.com/pipecat-ai/pipecat/blob/v1.16.0/pyproject.toml).
10. Pipecat [OpenAI Chat Completions docs][10] and v1.16.0 [stream implementation](https://github.com/pipecat-ai/pipecat/blob/v1.16.0/src/pipecat/services/openai/base_llm.py).
11. Pipecat [OpenAI Responses docs][11] and v1.16.0 [HTTP and WebSocket implementations](https://github.com/pipecat-ai/pipecat/blob/v1.16.0/src/pipecat/services/openai/responses/llm.py).

[1]: https://docs.aws.amazon.com/bedrock/latest/userguide/endpoints.html
[2]: https://docs.aws.amazon.com/bedrock/latest/userguide/inference-chat-completions.html
[3]: https://docs.aws.amazon.com/bedrock/latest/userguide/inference-responses-api.html
[4]: https://docs.aws.amazon.com/bedrock/latest/userguide/models-endpoint-availability.html
[5]: https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ConverseStream.html
[6]: https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html
[7]: https://docs.aws.amazon.com/bedrock/latest/userguide/tool-use-client-side.html
[8]: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-openai-gpt-oss-120b.html
[9]: https://docs.pipecat.ai/api-reference/server/services/llm/aws
[10]: https://docs.pipecat.ai/api-reference/server/services/llm/openai
[11]: https://docs.pipecat.ai/api-reference/server/services/llm/openai-responses
