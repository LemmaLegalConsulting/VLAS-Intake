# Local Gemma 4 26B A4B: higher-fidelity quantization options

Research access window: **2026-11-10T17:07:45Z–2026-11-10T17:14:43Z**, UTC from the system clock. Public, unauthenticated HTTP GET research only. No weights downloaded, no inference, no installs, no local runtime configuration/environment/secrets inspection, and no tuning. This is a bounded shortlist, not an exhaustive model census.

## Follow-up: existing 8bit passed the matched suite

After the research snapshot, the user unloaded 6bit, loaded the existing 8bit model, and updated `OMLX_MODEL`. The parent ran the unchanged benchmark with three repetitions and the existing `.env` settings. **8bit passed EN39/39 and ES39/39**, including **3/3 Spanish code-switching income calls** that failed with 6bit. No API errors, truncations, unsuccessful terminations, or attempts over five seconds occurred. This matches Cloudflare's score on this narrow suite, not demonstrated general equivalence or proof that quantization alone caused the original difference.

Raw results: [`logs/local_gemma_8bit_eval_20261110T171448Z.json`](../../logs/local_gemma_8bit_eval_20261110T171448Z.json), with matching JSONL journal. The fixture hashes match the 6bit run; all 78 attempt keys are unique, the journal matches the JSON results, and summaries were independently recomputed. Median completion was EN739.5ms / ES703.6ms, versus 6bit643.5ms /597.6ms. First attempt:4783.3ms, included without warmup/exclusion. Thinking off was requested, not independently proven internally.

**Current recommendation: keep the existing 8bit for local development if memory remains comfortable.** No need to download another variant solely to address the observed regression. Keep hosted acceptance checks and broaden mixed-language coverage before declaring equivalence.

### Memory and macOS safety assessment

Parent inspected the installed oMLX0.7.3 source and local logs. The earlier admission failures explicitly compared the26.22GiB model estimate against dynamic ceilings23.97/24.14GiB. A separate startup warning compared Apple's37.4GiB working set with oMLX's44.16GiB static budget. Raising `iogpu.wired_limit_mb` does not remove a lower dynamic ceiling: oMLX takes the minimum of static, dynamic and effective Metal ceilings. [oMLX memory-enforcer source](https://github.com/jundot/omlx/blob/v0.7.3/omlx/process_memory_enforcer.py)

Read-only `mx.device_info()` confirmed40,200,896,512bytes (37.44GiB) recommended working set on this48GiB M5Pro. Both inspected `iogpu.wired_limit_mb` and `iogpu.wired_lwm_mb` were0, meaning default behavior; the parent made no system or runtime configuration changes. No memory-limit errors were found in the recent evaluation log. Post-run swap usage was2165.44MiB versus0.38MiB before the user's model switch; these snapshots do not isolate model-load effects from inference or other apps, nor prove ongoing swap churn.

Do **not** apply the startup banner's45219MiB wired limit merely to silence it. That permits roughly44.16GiB wired on a48GiB machine, leaving little room if actually consumed, and was not the binding limit in the failed loads. MLX documents the sysctl lever but requires wired memory strictly below physical RAM; it is not a guarantee of safe interactive development. Raising a cap does not create RAM. Preserve the memory guard, leave swap enabled, and monitor Activity Monitor's Memory Pressure, swap growth and responsiveness under the actual STT/LLM/TTS workload. If a future failure specifically identifies the Metal ceiling as binding, assess a bounded temporary change separately; no such change is justified by this successful short run. [MLX allocator documentation](https://github.com/ml-explore/mlx/blob/main/python/src/memory.cpp), [Apple working-set API](https://developer.apple.com/documentation/metal/mtldevice/recommendedmaxworkingsetsize), [Apple memory-pressure guidance](https://support.apple.com/guide/activity-monitor/view-memory-usage-actmntr1004/mac).

The sections below preserve the research snapshot and its pre-evaluation recommendations; statements that no inference was performed describe the research worker's scope, not this parent follow-up.

## Research recommendation (before follow-up)

1. **First test the already-downloaded `mlx-community/gemma-4-26b-a4b-it-8bit`** after unloading the resident 6bit model and closing other memory-heavy applications. It is the cleanest precision comparison: native MLX affine 8bit, **26.0339 GiB** of complete weight files, same declared Google source revision as current 6bit. Its card makes no calibration or task-quality recovery claim. Higher precision is a hypothesis to test, not a demonstrated fix for the Spanish regression.
2. **`mlx-community/gemma-4-text-26b-a4b-it-8bit` is real**, **24.9697 GiB**, but it is primarily a disk/download and automatic-routing convenience if oMLX is already using the full checkpoint in text-only mode. It will **not inherently solve the reported 26.22 GiB admission estimate**: 24.9697 × 1.05 = 26.2182 GiB. Do not download it just to chase a 1 GiB runtime saving that the current text-only loader already obtains.
3. If 8bit cannot be admitted after freeing memory, the native MLX **`TheCluster/Gemma-4-26B-A4B-MLX-mixed-7bit` (22.6650 GiB)** is an interesting higher-budget middle ground, followed by **`nightmedia/gemma-4-26B-A4B-it-qx86-hi-mlx` (21.5261 GiB)**. Both are experimental community conversions, not established quality upgrades over the existing 6bit. The first name is misleading: config explicitly assigns 6/8bit, not supported native 7bit kernels.
4. For another credible publisher without changing format, **`lmstudio-community/gemma-4-26B-A4B-it-MLX-8bit` (26.0339 GiB)** is the straightforward alternative. It does not reduce the memory requirement or establish a better quantization method than mlx-community 8bit. Unsloth also publishes native MLX 8bit and mixed 4bit; its GGUF reputation must not be treated as an MLX-vs-6bit benchmark.
5. For an independent **runner/quantizer comparison**, Unsloth dynamic GGUF and Bartowski imatrix GGUF are credible options, but require a Gemma-compatible GGUF runner such as llama.cpp/LM Studio. They are **not native MLX checkpoints**. First-party Google QAT Q4_0 is worth a separate experiment; it is a different QAT checkpoint, not simply the original instruction model stored with more bits.

### Parent-supplied local context (not independently inspected here)

- Hardware/runtime: 48 GiB M5 Pro, oMLX 0.7.3. User benchmark: 6bit **EN 39/39, ES 36/39**, Cloudflare **39/39**.
- Parent reports actual 8bit load rejection at a **dynamic ceiling of 23.97/24.14 GiB**, below the **26.22 GiB text-only model estimate**. This is distinct from the generic startup warning comparing **37.4 GiB Metal working set** with a **44.16 GiB static budget**. `iogpu.wired_limit_mb=0` is the default; no tuning is needed as the first experiment.
- Parent verified `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja`, `generation_config.json`, and `processor_config.json` are byte-identical between the local 6bit and 8bit; `config.json` matches after removing the two quantization fields. Parent also reports local revisions match the cached HF revisions, and the server's physical footprint is **20.78 GiB**, so 6bit is still resident. RSS and a high `memory_pressure` free percentage do not establish available model capacity.
- Accordingly, this report does **not** infer that a 48 GiB machine admits 8bit under the current runtime guard. Parent owns the final memory/safety recommendations.

## 1. Exact-model native MLX shortlist

**Sizes are sums of actual API-reported weight-file bytes divided by 2^30**, not rounded card GB, parameter-count estimates, repository storage totals, or runtime peak memory. Include every indexed shard/sidecar needed for the checkpoint; exclude tokenizer/config files, optional drafters, and unrelated variants. Sources for each row: model card linked in the ID, plus `config.json`, `model.safetensors.index.json`, and API metadata using the pinned revisions in §5.

| Exact Hugging Face ID | Weight bytes | GiB | Format/method verified in config | Assessment |
|---|---:|---:|---|---|
| [`mlx-community/gemma-4-26b-a4b-it-6bit`](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-6bit) | 21,647,423,449 | 20.1607 | MLX affine 6bit/group64; all 30 routers overridden to 8bit/group64 | Existing baseline; **already mixed precision in routers**, not uniformly 6bit. |
| [`mlx-community/gemma-4-26b-a4b-it-8bit`](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-8bit) | 27,953,641,429 | 26.0339 | MLX affine 8bit/group64; explicit router8 overrides | Preferred controlled precision experiment; includes vision tower. Cards for this and 6bit name Google revision `20da991ab4afab98e8f910c4a2e8f4fbefc404ad` and mlx-vlm source checkout. |
| [`mlx-community/gemma-4-text-26b-a4b-it-8bit`](https://huggingface.co/mlx-community/gemma-4-text-26b-a4b-it-8bit) | 26,811,046,298 | 24.9697 | Same affine8/group64, no vision config or vision tensors | Genuine text-only derivative, minimal card; no independent eval. Source revision not stated in its card. |
| [`lmstudio-community/gemma-4-26B-A4B-it-MLX-8bit`](https://huggingface.co/lmstudio-community/gemma-4-26B-A4B-it-MLX-8bit) | 27,953,641,181 | 26.0339 | MLX affine8/group64, explicit dense/router8 entries | LM Studio team says converted using mlx-vlm. HF `library_name: transformers` does **not** make these ordinary Transformers BF16 weights. No quant-specific fidelity results in card. |
| [`unsloth/gemma-4-26b-a4b-it-MLX-8bit`](https://huggingface.co/unsloth/gemma-4-26b-a4b-it-MLX-8bit) | 27,956,682,477 | 26.0367 | MLX affine8/group64, 326 per-module8 entries; vision included | Native MLX, not GGUF. Card explicitly gives mlx-vlm usage. No demonstrated fidelity advantage over the preceding 8bit conversions. |
| [`mlx-community/gemma-4-26b-a4b-it-mxfp8`](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-mxfp8) | 27,165,324,100 | 25.2997 | Native MLX `mode=mxfp8`, 8bit/group32; router8/group64 overrides | A different numerical format, not “better int8.” Worth investigating only after affine8; no controlled fidelity result in card. |
| [`TheCluster/Gemma-4-26B-A4B-MLX-mixed-7bit`](https://huggingface.co/TheCluster/Gemma-4-26B-A4B-MLX-mixed-7bit) | 24,336,320,353 | 22.6650 | Default affine7/group32, but explicit module assignments are **180×6bit +145×8bit**; embedding lacks scales | Card claims 7.551 bpw, BF16 embeddings, mlx-vlm 0.4.4. Actual per-module map contains **no 7bit entries**. Compatibility plausible via explicit map; must smoke-test because default7 is outside documented MLX bit widths. No calibration/evaluation evidence supplied. |
| [`nightmedia/gemma-4-26B-A4B-it-qx86-hi-mlx`](https://huggingface.co/nightmedia/gemma-4-26B-A4B-it-qx86-hi-mlx) | 23,113,433,054 | 21.5261 | MLX default affine8/group32; **242×6bit/group64 +85×8bit/group32** overrides | Experimental Deckard(qx) mixed quant; some reported evals, but insufficient protocol detail and no direct current6bit comparison. |
| [`unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit`](https://huggingface.co/unsloth/gemma-4-26b-a4b-it-UD-MLX-4bit) | 16,104,634,373 | 14.9986 | Native MLX default affine4/group64; module counts **180×4, 27×5, 4×6, 115×8** | Real mixed/dynamic allocation in native MLX, not just GGUF branding. Lower memory option, **not evidence of higher fidelity than 6bit**. |
| [`mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit) | 18,775,350,983 | 17.4859 | MLX affine4/8 group64; 247 explicit8 entries including embedding, 79 explicit4; separate indexed vision sidecar | Sensitivity-calibrated option with published task results, but card/metadata inconsistencies (§2). Four main shards alone are 16.4190 GiB; vision adds 1.0670 GiB. |
| [`Brooooooklyn/Gemma-4-26B-A4B-IT-UD-Q8_K_XL-mlx`](https://huggingface.co/Brooooooklyn/Gemma-4-26B-A4B-IT-UD-Q8_K_XL-mlx) | 28,332,105,041 | 26.3863 | **SafeTensors for mlx-node**, default affine8/group64; o_proj kept unquantized in index | Card claims Unsloth-style dynamic allocation and imatrix AWQ pre-scaling. Despite GGUF-style `Q8_K_XL` name, this is **not GGUF**. Runner-specific provenance; not a first-choice oMLX replacement. |
| [`mlx-community/gemma-4-26b-a4b-it-bf16`](https://huggingface.co/mlx-community/gemma-4-26b-a4b-it-bf16) | 51,612,010,441 | 48.0674 | Native MLX BF16 | Whole multimodal weights alone exceed 48 GiB before cache/scratch/OS; not a sensible full-resident development default here. |

For orientation, [the exact Google source](https://huggingface.co/google/gemma-4-26B-A4B-it/blob/4d7ae4984b7db7de8f8457170b3f1a419ee76d52/config.json) is `Gemma4ForConditionalGeneration`, `model_type=gemma4`, BF16, 30 layers, 128 experts, top-8 routing, 262,144 maximum positions. Its two original SafeTensor files total **51,612,009,916 bytes = 48.0674 GiB**. “A4B active” does not mean only 4B weights must reside in memory. The official architectural context limit is not a practical memory guarantee on this machine.

### Text-only verification and the memory trap

The full affine8 index contains **1,339 language-model tensors +355 vision-tower tensors +3 vision-embedding tensors**. The text-only index contains **exactly 1,339 language-model tensors**, all under `language_model.*`, with `vision_config` absent. The public HF LFS SHA-256 values for **shards 1–5 match exactly** between the full and text-only repositories; only shard6 differs. This is strong evidence of a stripped checkpoint, not merely a renamed image model. No tensor-by-tensor comparison of the last shard was performed.

- Full checkpoint last shard: **1,951,464,898 bytes**; text-only last shard: **808,869,767 bytes**. Disk saving: **1,142,595,131 bytes =1.0641 GiB**.
- oMLX 0.7.3 explicitly estimates text-only VLM load size by subtracting stripped vision bytes and applies a 1.05 factor. Its mlx-lm Gemma4 loader drops vision/audio tensors. The dedicated text repository's weight sum ×1.05 is **26.2182 GiB**—essentially the same reported **26.22 GiB** estimate. Downloading that repo does not remove the dynamic-ceiling problem when the existing full checkpoint is already force-LM/text-only.
- Automatic routing can improve: oMLX 0.7.3 recognizes absent vision config as text-only despite the retained `Gemma4ForConditionalGeneration` architecture, and prefers its less-overhead LLM engine when there is no merged MTP head. This is separate from a guaranteed weight-memory saving.

Sources: [full API](https://huggingface.co/api/models/mlx-community/gemma-4-26b-a4b-it-8bit?blobs=true), [text API](https://huggingface.co/api/models/mlx-community/gemma-4-text-26b-a4b-it-8bit?blobs=true), [text index](https://huggingface.co/mlx-community/gemma-4-text-26b-a4b-it-8bit/blob/b78a5672015c1b8e0a5b9372fa76a4c18e8e38ac/model.safetensors.index.json), [oMLX discovery/estimation at v0.7.3](https://github.com/jundot/omlx/blob/v0.7.3/omlx/model_discovery.py#L1231-L1252).

## 2. Quantization methodology and strength of evidence

### Standard MLX affine vs microscaling

Apple's [quantize API documentation/source](https://github.com/ml-explore/mlx/blob/main/python/src/ops.cpp) defines groupwise affine quantization using group min/max, a scale `(max-min)/(2^bits-1)`, rounded integer codes packed into uint32, and a stored bias. Documented affine widths are **1,2,3,4,5,6,8**, with group sizes32/64/128. This is weight quantization, not automatically activation or KV-cache quantization. Cards for standard mlx-community 6/8bit do not document data-dependent calibration or model-specific evals.

Native MLX **MXFP8** is E4M3 floating-point weights with one E8M0 shared scale per32 elements and no bias. It is not the same as affine int8, GGUF Q8_0, or compressed-tensors FP8-dynamic. The same nominal bit count does not order quality across numerical formats. MLX has native MXFP4/NVFP4 modes too; lower-bit availability is not a reason to prioritize them for this fidelity-focused task.

### Mixed precision is a static allocation, not automatic quality repair

- **Unsloth UD-MLX4**: config confirms attention8, embeddings6, and multiple dense/expert precisions rather than uniform4. Its card links Dynamic2.0 GGUF benchmarks, but those are **not a controlled benchmark of this MLX artifact against current mlx-community6bit**. Both Unsloth documentation hosts returned HTTP403 during this run, so model-specific calibration corpus and independent MLX results could not be established. Its public [setup script](https://github.com/unslothai/unsloth/blob/main/scripts/install_gemma4_mlx.sh), inspected but not executed, installs stock mlx-vlm and Transformers≥5.5, rather than documenting a special runtime quantizer.
- **TheCluster mixed7**: card says 6/7/8bit and 7.551bpw, but config explicitly specifies only6/8 for quantized modules and the embedding is unquantized. Do not describe it as uniform7, nor assert it needs a true7bit MLX kernel. Default7 is nevertheless a compatibility hazard if any quantized module is missing from the explicit map; no inference validation was done.
- **Nightmedia qx86-hi**: card labels the quant experimental. Reported perplexity is **75.542±1.247**, versus **103.904±1.765 MXFP8** and **123.621±2.121 MXFP4**, with “Brainwaves” benchmark rows. These do not document enough corpus/device/protocol detail to generalize; notably they do not establish superiority over affine6/8 on bilingual intake. Card also contains an older caveat that the author could not easily test until LM Studio supported it.
- **OptiQ4**: card describes KL-divergence sensitivity allocation using 40samples×6 domains (prose/reasoning/code/agent/tool-call/constraint-bearing instructions), assigning sensitive modules8 and robust modules4. It reports MMLU65.0 vs61.1, GSM8K93.8 vs91.7, HumanEval90.2 vs88.4, HashHop41 vs30, but **IFEval73.0 vs74.5 and BFCL91.5 vs92.0**. Therefore its prose claim “beats stock uniform4 on every benchmark” is contradicted by its own table. Its [metadata](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-OptiQ-4bit/blob/54dce57656fdf89f0b09642615800062859280c2/optiq_metadata.json) identifies the actual reference as **`uniform_4bit`**, target5.0bpw, achieved5.0013bpw; do not assert a BF16 calibration reference for this artifact just because the general card says BF16 with fallback. Card disk16.4GB vs14.5GB and “within~5%” also do not match each other or the complete current file set. Index `metadata.total_size=17,629,538,364` omits the separate vision file's bytes despite its entries being indexed: use actual file sums. These are reasons to treat it as experimental, not a drop-in fidelity guarantee.
- **mlx-node Q8_K_XL**: card documents imatrix-derived AWQ pre-scaling fused into preceding layer norms, sensitive paths promoted, router8, and BF16 attention output projections. Card's49.8tok/s is on **M3 Max128GB**, best steady-state turns2–4 in a capitals chat—not M5 Pro48GB, and not accuracy evidence. Default config alone cannot establish complete portability; it does not encode every claimed per-tensor assignment, although index confirms unquantized o_proj. Card recommends `@mlx-node/lm`.

There is no retrieved primary-source test showing any of these quants recovers this project's three Spanish failures. KL, perplexity, generic English benchmarks, and model-family benchmark tables cannot substitute for that evaluation.

## 3. GGUF and other-runner alternatives

These sizes refer to **one chosen language model file**, not every quant in its repository. Optional vision projectors/drafters are listed separately.

| Exact repository and file | Bytes | GiB | Why consider it / limitations |
|---|---:|---:|---|
| [`unsloth/gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF), `gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf` | 27,636,232,928 | 25.7382 | High-budget Unsloth dynamic GGUF, useful alternative quantizer+runner control. Not native MLX and not proven better than affine8. |
| Same repo, `gemma-4-26B-A4B-it-UD-Q6_K_XL.gguf` | 23,295,391,456 | 21.6955 | Dynamic/mixed six-bit-class intermediate; different quant blocks/assignment from MLX6. |
| Same repo, `gemma-4-26B-A4B-it-Q8_0.gguf` | 26,859,861,728 | 25.0152 | Conventional high-bit GGUF control; the repo containing dynamic variants does not make every file a dynamic quant. |
| [`bartowski/google_gemma-4-26B-A4B-it-GGUF`](https://huggingface.co/bartowski/google_gemma-4-26B-A4B-it-GGUF), `google_gemma-4-26B-A4B-it-Q8_0.gguf` | 26,859,861,120 | 25.0152 | Recognizable independent llama.cpp imatrix publisher; card specifies llama.cpp **b8746** and links calibration dataset. |
| Same Bartowski repo, `google_gemma-4-26B-A4B-it-Q6_K_L.gguf` | 23,041,359,488 | 21.4589 | Card says Q8_0 embedding/output weights; strong intermediate candidate, but “near perfect” is uploader prose, not project-specific evidence. |
| [`google/gemma-4-26B-A4B-it-qat-q4_0-gguf`](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf), `gemma-4-26B_q4_0-it.gguf` | 14,439,363,584 | 13.4477 | First-party QAT alternative with lower footprint; **different QAT weights**, not the same BF16 instruction checkpoint with a different packer. |

Unsloth optional `mmproj-BF16.gguf`: **1,194,828,256 bytes (~1.1128 GiB)**. Bartowski BF16 projector: **1,194,828,000 bytes**. Google QAT `gemma-4-26B-it-mmproj.gguf`: **1,194,828,160 bytes**. These are unnecessary for text-only GGUF evaluation. Optional MTP files are not included in the chosen-model totals. The Unsloth card notes **Apr11** chat-template/llama.cpp fixes and **Jun9** MTP support; preserve/pin template and runner choices when comparing.

“Dynamic” GGUF generally refers here to an offline mixed allocation, not a model that continuously varies its stored weight precision as it runs. It does not mean native MLX, activation-dynamic FP8, or automatic memory fitting. Unsloth model card links its Dynamic2.0 methodology; detailed model-specific documentation was inaccessible (HTTP403), so this report does not invent calibration sample counts or GGUF-specific KLD results. Bartowski's card explicitly documents imatrix and [its calibration data](https://gist.github.com/bartowski1182/82ae9b520227f57d79ba04add13d0d0d), but gives no bilingual intake recovery result.

### QAT deserves separate labeling

Google's [QAT card](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-unquantized/blob/main/README.md) explicitly calls these **new versions optimized with quantization-aware training**, intended to preserve similar BF16 quality. The instruction checkpoint and QAT checkpoint are different baselines. Do not recommend a QAT artifact as an exact-weight precision-only comparison.

A native MLX implementation worth noting is [`mlx-community/gemma-4-26B-A4B-it-qat-q4_0-mlx-aligned`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-q4_0-mlx-aligned): **15,786,714,692 bytes =14.7025 GiB**, text-only, affine4/group32. Its card says it recovers the learned QAT lattice scales rather than re-deriving ordinary min/max scales, with BF16 router retained; scripts are published in `conversion/`. Uploader reports relative weight RMSE0.18–0.23% versus7.0–8.6% for default MLX conversion; on1600token mixed EN/zh/code teacher forcing, KL0.090/top1agreement90.3%, versus default group64 KL0.277/82.7%. These are **uploader results against the QAT reference**, not independent results, Spanish results, or a direct comparison with original-model6bit. The card's “intrinsic sensitivity floor” interpretation is a claim, not established by this research.

### Other published QAT-native MLX options

The broader QAT MLX family is real and could be useful for a **separate memory/quality experiment**. These are full multimodal checkpoints, with explicit 8bit/group64 overrides for 120 dense-MLP/router modules. Configs do not demonstrate the special learned-scale recovery of the aligned-QAT artifact above. Ordinary requantization of QAT weights can lose some benefit of the learned lattice; the name alone does not establish fidelity.

| Exact ID (public card) | Weight bytes | GiB | Default quantization | Evidence limit |
|---|---:|---:|---|---|
| [`mlx-community/gemma-4-26B-A4B-it-qat-4bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-4bit) | 15,608,838,574 | 14.5369 | affine4/group64 | Minimal mlx-vlm usage card, no source revision or quant-specific eval. |
| [`mlx-community/gemma-4-26B-A4B-it-qat-5bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-5bit) | 18,695,039,256 | 17.4111 | affine5/group64 | Same provenance/eval limitations; useful intermediate footprint. |
| [`mlx-community/gemma-4-26B-A4B-it-qat-6bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-6bit) | 21,781,239,781 | 20.2854 | affine6/group64 | Near current6bit footprint, but changes checkpoint as well as quantization. |
| [`mlx-community/gemma-4-26B-A4B-it-qat-8bit`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-8bit) | 27,953,641,181 | 26.0339 | affine8/group64 | No inherent admission advantage over original8bit. |
| [`mlx-community/gemma-4-26B-A4B-it-qat-mxfp8`](https://huggingface.co/mlx-community/gemma-4-26B-A4B-it-qat-mxfp8) | 27,182,062,772 | 25.3153 | MXFP8/group32 | Different numerical format; not established as more faithful. |
| [`lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit`](https://huggingface.co/lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit) | 15,608,838,574 | 14.5369 | affine4/group64 | LM Studio says mlx-vlm conversion, card names `google/gemma-4-26B-A4B-it-QAT` rather than a pinned Google commit. Same byte total/config allocation as mlx-communityQAT4 is not proof of byte-identical weights. |

These are source-supported native MLX candidates for mlx-vlm, or text-only loading through mlx-lm/oMLX; none was run here. The aligned-QAT repo provides a more explicit conversion/fidelity story, but its uploader's narrow QAT-reference results still do not establish superiority over original6bit on this task.

### RedHat FP8-dynamic is not an MLX8 substitute

[`RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic`](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic) has **28,641,731,036 bytes =26.6747 GiB** in `model.safetensors`. Its [card](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic/blob/ed35d7abe5d940da41b4ff06eb482feb0be8cb44/README.md) and [config](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic/blob/ed35d7abe5d940da41b4ff06eb482feb0be8cb44/config.json) specify LLM-Compressor, **compressed-tensors `float-quantized`**, static per-channel FP8 weights and **dynamic per-token FP8 activations**, keeping vision/embedding/head/router original precision. Creation is data-free, not calibration-driven mixed-bit MLX. Card release dateApr4 differs from API repository creationApr6; both are preserved rather than conflated.

It is designed/tested for **vLLM GPU deployment**, not a native Apple MLX checkpoint. oMLX0.7.3's pinned mlx-lm explicitly rejects compressed-tensors `float-quantized`, recommending BF16 dequantization before conversion; its generic support for some compressed-tensors formats does not include this one. Card reports reproducible task evals with/without thinking, 3seeds (AIME8), including nonthinking IFEval prompt strict89.96→89.34 and thinking94.39→95.07. Credible FP8 methodology evidence, but not an Apple48GiB solution and not evidence of lower memory than native MLX8.

Exclude `heretic`, `abliterated`, `uncensored`, distill, REAP/pruned, base-without-`it`, and assistant/drafter-only variants from an exact-instruction-model fidelity comparison. Some are plentiful in HF search; they change more than quantization.

## 4. Runner compatibility: what is documented vs inferred

- **oMLX0.7.3 pins** MLX0.32.4, mlx-lm commit **`0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d`**, mlx-vlm commit **`138d7617d39653b39a5cbc379b1b5907a4481d67`** (0.7.11), Transformers≥5.14,<5.21. See [pinned pyproject](https://github.com/jundot/omlx/blob/v0.7.3/pyproject.toml); [release](https://github.com/jundot/omlx/releases/tag/v0.7.3) published **2026-10-31T16:42:55Z**, target `9de79bc39a01c1f3fec1e849903aaf0dd5478d7a`. These are upstream release requirements, not verification of the installed bundle's packages.
- **mlx-lm** supports Gemma4 text loading and explicitly strips vision/audio weights in its [Gemma4 wrapper](https://github.com/ml-explore/mlx-lm/blob/0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d/mlx_lm/models/gemma4.py). [Loader](https://github.com/ml-explore/mlx-lm/blob/0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d/mlx_lm/utils.py#L493-L519) honors per-module quantization settings and infers packing for other quantized modules. Consequently standard affine6/8 and native mixed affine formats have source-based compatibility, not inference validation here. MXFP8 is a supported native mode, but actual Gemma4 execution/fidelity still needs testing. [Compressed-tensors checks](https://github.com/ml-explore/mlx-lm/blob/0d4d3d04f8ab7ce4a51e7209e8615755a48ba94d/mlx_lm/utils.py#L309-L327) explicitly reject unknown/FP8 float-quantized layouts.
- **mlx-vlm** is the documented loader for full mlx-community, LM Studio, and Unsloth multimodal conversions. Its [Gemma4 model](https://github.com/Blaizzy/mlx-vlm/blob/main/mlx_vlm/models/gemma4/gemma4.py) constructs a vision tower. A stripped text-only repository should use mlx-lm/oMLX text routing, not be assumed loadable as a complete VLM just because `architectures` retains the conditional-generation name.
- **GGUF nuance:** oMLX0.7.3 can discover/download GGUF, but [its code](https://github.com/jundot/omlx/blob/v0.7.3/omlx/gguf.py) and [Splash integration docs](https://github.com/jundot/omlx/blob/v0.7.3/docs/Splash.md) say GGUF inference is **external-engine only**, never its native MLX engines. The documented Splash family list is Qwen3.8/Qwen3.6/Qwen3.5 and Flint, **not Gemma4**. Therefore do not promise that placing these Gemma GGUFs into oMLX's directory makes them runnable. Use a known Gemma4-capable llama.cpp/LM Studio runner as a separate comparison; GGUF SafeTensor lookalikes and GGUF-style filenames do not prove native compatibility.
- **mlx-node variant** documents its own TypeScript loader. Compatible packed MLX operations alone do not certify oMLX support for fused AWQ rescaling, missing ancillary tokenizer files, or its complete saved model. Treat it as another-runner/portability experiment unless validated independently.

No installs, runner changes, or smoke tests were performed. Do not run the cards' curl-to-shell installation snippets as part of accepting this report.

## 5. Revision/date and byte-total audit

Dates below are **HF API `lastModified` UTC dates**, not necessarily conversion dates or weight-update dates. SHA pins the complete repository snapshot (cards/templates may change independently of weights). Creation dates of the main conversions: mlx-community6/8/mxfp8Apr2; LMStudio8Apr3; Unsloth8Apr5 andUD4Apr4; TheClusterApr9; NightmediaApr6; text8May19; OptiQApr25; mlx-nodeMay15; aligned-QATJul5. Official original repository was createdMar11,2026; that is not asserted as the public release date.

| Model shorthand (exact IDs above) | HF snapshot SHA | Last modified UTC |
|---|---|---|
| Google original | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` | 2026-07-20T16:42:12Z |
| mlx-community6 | `968a9faa4b69230f3fc316b5755cb937a29c7ddc` | 2026-07-05T23:06:22Z |
| mlx-community8 | `33c6d23798a0af159529890f79329206dbfbd73c` | 2026-07-05T23:07:49Z |
| mlx-community text8 | `b78a5672015c1b8e0a5b9372fa76a4c18e8e38ac` | 2026-05-19T13:18:45Z |
| mlx-community MXFP8 | `98db761c8a17e41aacba0c0317409597fb216aa4` | 2026-07-05T23:15:44Z |
| mlx-community BF16 | `e13fae2a81ec07e3092a3ebb70c80970b640dc3c` | 2026-07-05T23:10:53Z |
| LMStudio8 | `8be9e26804e8153e504a86d4b2fafc4b38aa20fb` | 2026-07-23T18:31:20Z |
| Unsloth MLX8 | `4b2f789bb64eded9c1773765dbd8b3e23c176d40` | 2026-07-17T11:54:33Z |
| Unsloth UD-MLX4 | `ea6005b2a9b3dda91bcb26cb94a6ddf3a2eea4df` | 2026-07-17T11:54:38Z |
| TheCluster mixed7 | `4bd71e0e9eb549db5d03d395945317cfc21de7fc` | 2026-04-09T05:38:42Z |
| Nightmedia qx86 | `428492f50b04471fef8b0aaf2a2ab123ef380351` | 2026-04-13T21:13:32Z |
| OptiQ4 | `54dce57656fdf89f0b09642615800062859280c2` | 2026-10-18T02:25:28Z |
| mlx-node UD8 | `23e31ce799f9991aadfdfe1a7943672ca0b3eebb` | 2026-05-15T16:55:13Z |
| Unsloth GGUF | `c099eb48e663fd284577b04978a94ffccb261841` | 2026-07-17T13:00:49Z |
| Bartowski GGUF | `10f3b41bcf8d3047f4e136e7197ffc2dd1654c9d` | 2026-07-27T04:17:23Z |
| Google QAT GGUF | `d1c082be9cf3c8a514acf63b8761f4b41935842e` | 2026-07-17T21:25:44Z |
| Aligned QAT MLX | `745a97a754ed4b7713163c7d0e9c11da41809e0c` | 2026-07-06T22:14:03Z |
| mlx-community QAT4 | `0e3cbab38ce568cf6e23543010d08d03b731910c` | 2026-06-05T17:45:42Z |
| mlx-community QAT5 | `3dfdc6b52552344da3ddf4ffb32f64ee4827b507` | 2026-06-05T17:48:19Z |
| mlx-community QAT6 | `9c780d2fb8f9d8f350a58b309f65ccb17ab5bdc5` | 2026-06-05T17:51:07Z |
| mlx-community QAT8 | `bedc5c51905d796b192de24567f358b0b1653d2e` | 2026-06-05T17:55:01Z |
| mlx-community QAT MXFP8 | `b8f013b7843a7483d8363c2c1a2627ac78330f72` | 2026-06-05T19:05:09Z |
| LMStudio QAT4 | `aa5e2e50376f54254d503276ca2222ea8569b95e` | 2026-07-23T18:31:23Z |
| RedHat FP8-dynamic | `ed35d7abe5d940da41b4ff06eb482feb0be8cb44` | 2026-08-13T13:09:29Z |

### Principal MLX file sums

All names are `model-000NN-of-0000N.safetensors`, ordered by shard number:

- mlx-community6 (5 shards): `5,285,559,033 + 5,304,321,025 + 5,316,036,354 + 5,365,544,030 + 375,963,007 =21,647,423,449`.
- mlx-community8 (6 shards): `5,180,812,050 + 5,205,340,944 + 5,205,341,183 + 5,205,341,191 + 5,205,341,163 + 1,951,464,898 =27,953,641,429`.
- text8: same first five full8 shards, plus `808,869,767 =26,811,046,298`.
- LMStudio8: `5,180,811,988 + 5,205,340,842 + 5,205,341,077 + 5,205,341,119 + 5,205,341,097 + 1,951,465,058 =27,953,641,181`.
- Unsloth8: same first five mlx-community8 file sizes, last `1,954,505,946 =27,956,682,477` (same sizes alone would not prove same weights).
- TheCluster mixed7: `5,359,301,458 + 5,301,858,858 + 5,340,995,871 + 5,285,999,179 + 3,048,164,987 =24,336,320,353`.
- Nightmedia qx86: `5,202,491,113 + 5,240,605,543 + 5,368,379,054 + 5,117,444,571 + 2,184,512,773 =23,113,433,054`.
- OptiQ4: `5,323,549,893 + 5,343,395,010 + 5,318,344,689 + 1,644,425,325 + optiq_vision.safetensors 1,145,636,066 =18,775,350,983`.

Index `metadata.total_size` is normally tensor payload excluding file headers, not complete download bytes: current6 is21,647,199,388; current8 is27,953,417,372; text8 is26,810,869,820. The OptiQ sidecar discrepancy is larger and is described above. Do not sum all GGUF sibling files: that counts multiple mutually exclusive quant variants and optional projectors/drafters.

### Public-source retrieval recipe

Discovery started with [HF search `gemma-4-26`, downloads descending, limit300](https://huggingface.co/api/models?search=gemma-4-26&limit=300&sort=downloads&direction=-1), then targeted public searches for text/mixed/dynamic and author-scoped lists from mlx-community, lmstudio-community, and unsloth. Search ranking was used for discovery, **not a credibility or quality score**.

For any exact ID in the tables:

- Metadata/file byte sizes/LFS hashes: `https://huggingface.co/api/models/{ID}?blobs=true`.
- Pinned card: `https://huggingface.co/{ID}/blob/{SHA}/README.md`.
- Pinned quantization/architecture: `https://huggingface.co/{ID}/blob/{SHA}/config.json`.
- Pinned tensor/file map: `https://huggingface.co/{ID}/blob/{SHA}/model.safetensors.index.json` (not applicable to GGUF repositories or the single-file RedHat model).

These public metadata/small-text GET endpoints were inspected, not the weight URLs. Early comparisons used `resolve/main`; the recorded API SHAs identify the observed snapshots. Model cards are uploader assertions unless corroborated by configs/indexes/source; this report explicitly calls out where corroboration stops.

## 6. Controlled follow-up, not performed

Keep the exact benchmark cases, conversation history/tool schemas, prompt tokenization, thinking control, temperature/top-p/top-k, max tokens, stop handling, response parser, context length, KV precision, and runner version fixed for the initial6→8 comparison. Parent's identical local template/tokenizer evidence makes that comparison more informative than swapping publisher and runner simultaneously. Compare **per-case Spanish outputs and structured tool arguments**, not just aggregate pass rate. If8 still fails the same cases, investigate backend prompt/rendering/parsing/numerics and the actual cloud model/template rather than assuming more bits must repair it. “Cloudflare39/39” does not establish that the cloud endpoint uses byte-identical Google weights or identical inference settings.

Recommended order: unload6/close applications → retry existing native8 without system tuning → repeat EN/ES suite → only then choose an intermediate mixed quant or a separate GGUF/QAT runner experiment. Memory admission, practical context/concurrency, and any system changes remain for the parent's local safety assessment.
