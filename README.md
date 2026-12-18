# PrepSight AI | Restaurant ingredient planning

**A restaurant is running a half-price lunch tomorrow. How should the kitchen change its order today?**

PrepSight turns promotions, festivals and bookings into an ingredient plan a manager can review before calling a supplier. In the recorded simulation, a lunch promotion and two booking requests mean **3.92 kg more rice that day** and **₹1,845 more in ingredient costs across the week**.

**[Try the live planner](https://huggingface.co/spaces/mivhaanfr/PrepSight-AI)** · **[Watch the 54-second demo](demo/PrepSight-v3.mp4)** · [Download the interactive benchmark](https://huggingface.co/mivhaanfr/PrepSight-AI/resolve/main/v3-report.html?download=true)

[![Watch the captioned demo. The dashboard compares ingredient demand and cost with regular service.](demo/ingredient-plan.png)](demo/PrepSight-v3.mp4)

Built for the **Adaptive Intelligence Challenge** by Adaption and HackCulture.

## Try the lunch promotion

1. Open the live planner, choose a restaurant and select seven days. Clear any sample events.
2. Enter **Half price lunch special** and select **Interpret event**. Check the proposed promotion, date and prep action. Add two booking requests and save.
3. Switch to **Cost**. Compare the plan with regular service, inspect the change for each ingredient and export the CSV. Use fictional notes only. Results depend on the restaurant and dates.

## What changed in v3

The first fine-tuned model predicted ingredient costs directly. A simple historical forecast still beat it. In v3, **PrepSight-2B** interprets the manager’s note and suggests a prep action. The manager confirms the event. [Numerical models](numeric.py) fitted on 12,000 examples estimate demand in kilograms and supplier prices in INR/kg. The [dashboard](v3_engine.js) includes expected waste in the cost estimate.

The v3 application uses the v1 adapter. Get the weights on **[Kaggle (GGUF)](https://www.kaggle.com/models/vaibhavfr/prepsight-2b)** or [Hugging Face (PEFT)](https://huggingface.co/mivhaanfr/PrepSight-AI). See the [hosted app source](https://huggingface.co/spaces/mivhaanfr/PrepSight-AI/tree/main) for model integration.

## Forecast accuracy

On **62 scheduled-event cases**, ingredient cost error fell from **23.06% to 11.55%** versus the historical baseline. The table covers all **800 synthetic forecasts**, including ordinary days. Weighted absolute percentage error (WAPE) divides total absolute error by total actuals. Lower is better.

| Method | Demand WAPE | Supplier price WAPE | Ingredient cost WAPE |
| --- | ---: | ---: | ---: |
| **V3 hybrid** | **13.39%** | **5.27%** | **14.21%** |
| PrepSight-2B v1 direct | 15.56% | 5.70% | 17.72% |
| Historical baseline | 15.52% | 5.82% | 16.54% |

Across 800 frozen synthetic forecasts, v3 reduced cost WAPE by 2.33 percentage points against history (paired 95% interval for the reduction 0.76 to 3.89 points) and 3.51 points against v1 (1.49 to 5.85). We resampled restaurants 10,000 times. On 62 scheduled-event cases, cost WAPE was 11.55% versus 23.06% for history. These figures measure forecasting error. Actual savings have yet to be measured.

All eight distinct structured labels were recognized. Numerical-only predictions matched v3 exactly on these cases. The adapter adds a natural-language interface. In a separate 16-note wording check, 15 classifications matched expectations. “Festival of lights celebration” was mistaken for a promotion. Review suggestions before use. Earlier results informed design, so these intervals are exploratory. Scenarios beyond 30 days reuse the longest horizon.

Inspect the [interactive report](v3-report.html), [subgroup scores](v3-scores.csv), [paired intervals](v3-intervals.csv) and [event note checks](v3-notes.csv).

## V1 direct forecast benchmark

| Model | Demand WAPE | Price WAPE | Cost WAPE |
| --- | ---: | ---: | ---: |
| Qwen3.5-2B base | 2,146.53% | 28.88% | 1,681.97% |
| PrepSight-2B | 15.56% | 5.70% | 17.72% |
| Historical baseline | 15.52% | 5.82% | 16.54% |

Lower is better. WAPE divides total absolute error by total actuals. All 800 predictions were valid with constrained JSON decoding. Extreme numeric errors were retained. The historical forecast uses the four latest matching weekdays, the latest price and trailing waste.

Fine-tuning substantially improved the base model. The historical method had lower demand and cost error. PrepSight AI had slightly lower price error. All three differences from history had restaurant-level 95% bootstrap intervals spanning zero. See `comparison.csv` for subgroup errors and `contrasts.csv` for paired differences in percentage points.

## Training data and token counts

The simulator covers 25 fictional Bengaluru restaurants, 10 ingredients and 274,000 daily records over 2023–2025. No customer identities are used. Adaption Adaptive Data checked the 1,200-pair pilot for duplicates and quality. We kept the original examples because automatic enhancements changed numerical labels.

Both Adaption AutoScientist experiments used Qwen3.5-2B with one epoch of supervised LoRA fine-tuning. The released v1 adapter used rank 16 and alpha 32.

| Experiment | Examples | Prompt tokens | Completion tokens | Total tokens |
| --- | ---: | ---: | ---: | ---: |
| v1 · released adapter | 1,200 | 209,430 | 42,766 | 252,196 |
| v2 · larger experiment | 12,000 | 2,094,703 | 427,831 | 2,522,534 |
| **Across both runs** | **13,200** | **2,304,133** | **470,597** | **2,774,730** |

These are local counts of the original CSV fields using the Qwen3.5-2B tokenizer without special tokens. The larger dataset includes the pilot, so the combined count includes those examples twice. Both runs masked prompts during loss calculation. Chat formatting, data processing and evaluation are excluded. Adaption’s billed usage may differ.

### Test design

The test spans July–December 2025 with 200 cases each at 1, 7, 14 and 30 days. Five unseen restaurants account for 400 cases. Only 62 cases include a scheduled event. On those cases the v1 adapter scored 20.91% demand, 4.84% price and 23.07% cost WAPE. These synthetic results do not establish real-world purchasing accuracy or causal event effects. Validate on local observations before operational use.

## Run the benchmarked adapter

Download `tuned.gguf` from GitHub and the separate [Qwen3.5-2B BF16 base](https://huggingface.co/unsloth/Qwen3.5-2B-GGUF). The adapter requires the base weights. We used llama.cpp b13412.

```sh
llama-server -m Qwen3.5-2B-BF16.gguf --lora tuned.gguf --reasoning off --host 127.0.0.1 --port 18543
python forecast.py
```

The example sends one synthetic request to the local server with greedy decoding and the benchmark JSON schema. Replace the prompt with a new scenario. The original PEFT export on Hugging Face identifies the training provider's base as `togethercomputer/Qwen3.5-2B`. For loading the original adapter, supply the compatible [Qwen base](https://huggingface.co/Qwen/Qwen3.5-2B) explicitly. The reported metrics use the BF16 GGUF conversion.

| Artifact | SHA-256 |
| --- | --- |
| adapter_model.safetensors | `d1528755531d804ad9f13281f769250feb9626d27383dee49979084e8af98c27` |
| tuned.gguf | `0c758b1825b5a6341da721e8b2be60f4fc46afe0d479e2913ef04eeeae2e88b7` |

## Explore the project

Download and open **Dashboard.html** locally to choose a restaurant, change future dates and add events. This offline demo runs the v3 numerical engine with manual event selection. The Space adds PrepSight-2B interpretation. Use **forecast.py** for Qwen inference. Open **benchmark.html** for a breakdown by ingredient, horizon and restaurant group.

## Reproduce the synthetic data and scores

Run these commands in a fresh checkout with Python 3.12. The scripts regenerate synthetic labels locally. The published predictions can then be scored without running a language model.

```sh
python -m pip install -r requirements.txt
python generate.py
python prepare_adaption.py
python score.py
python score.py base_predictions.csv
python score.py tuned_predictions.csv
```

After generating the data and pairs, run `python build_dashboard.py` to rebuild the v3 offline dashboard. Use the Space source for hosted inference. The Qwen training pilot is generated at `Adaption/upload/pilot.csv`. Keep the evaluation files under `Adaption/local_only` separate from training.
