# PrepSight AI

**Predict demand. Plan ingredients. Protect margins.**

PrepSight-2B is a Qwen3.5-2B LoRA adapter for restaurant forecasting.

How much of an ingredient will a restaurant use on a particular day, and what will it cost? PrepSight AI forecasts net demand in kilograms, supplier price in INR/kg and total ingredient cost including waste. Inputs include upcoming events, bookings, capacity, weekday demand and recent quotes.

[Model weights on Hugging Face](https://huggingface.co/mivhaanfr/PrepSight-AI) · [Code, offline dashboard and GGUF adapter on GitHub](https://github.com/vaibhavforeal/PrepSight-AI)

## PrepSight AI v3 · Hybrid event planner

[Try the public Space](https://huggingface.co/spaces/mivhaanfr/PrepSight-AI) · [Download interactive benchmark](https://huggingface.co/mivhaanfr/PrepSight-AI/resolve/main/v3-report.html?download=true) · [Space source](https://huggingface.co/spaces/mivhaanfr/PrepSight-AI/tree/main)

Try **Half price lunch special**, review the proposed promotion and dates, then compare quantities and costs with regular service. Use fictional notes only.

V3 uses the released PrepSight-2B v1 adapter to classify an event and suggest a prep action. Robust regressions fitted on 12,000 original training examples forecast usage and price. The calculator adds expected waste. V3 is an application version. The downloadable adapter remains v1.

| Method | Demand WAPE | Supplier price WAPE | Ingredient cost WAPE |
| --- | ---: | ---: | ---: |
| **V3 hybrid** | **13.39%** | **5.27%** | **14.21%** |
| PrepSight-2B v1 direct | 15.56% | 5.70% | 17.72% |
| Historical baseline | 15.52% | 5.82% | 16.54% |

Across 800 frozen synthetic forecasts, v3 reduced cost WAPE by 2.33 percentage points against history (paired 95% interval for the reduction 0.76 to 3.89 points) and 3.51 points against v1 (1.49 to 5.85). We resampled restaurants 10,000 times. On 62 scheduled-event cases, cost WAPE was 11.55% versus 23.06% for history. These figures measure forecasting error. Actual savings have yet to be measured.

All eight distinct structured labels were recognized. Numerical-only predictions matched v3 exactly on these cases. The adapter adds a natural-language interface. In a separate 16-note wording check, 15 classifications matched expectations. “Festival of lights celebration” was mistaken for a promotion. Review suggestions before use. Earlier results informed design, so these intervals are exploratory. Scenarios beyond 30 days reuse the longest horizon.

Download v3-report.html, v3-scores.csv and v3-intervals.csv for subgroup results. The earlier files and direct adapter evaluation below remain available.

## V1 direct forecast benchmark

| Model | Demand WAPE | Price WAPE | Cost WAPE |
| --- | ---: | ---: | ---: |
| Qwen3.5-2B base | 2,146.53% | 28.88% | 1,681.97% |
| PrepSight-2B | 15.56% | 5.70% | 17.72% |
| Historical baseline | 15.52% | 5.82% | 16.54% |

Lower is better. WAPE divides total absolute error by total actuals. All 800 predictions were valid with constrained JSON decoding. Extreme numeric errors were retained. The historical forecast uses the four latest matching weekdays, the latest price and trailing waste.

Fine-tuning substantially improved the base model. The historical method had lower demand and cost error. PrepSight AI had slightly lower price error. All three differences from history had restaurant-level 95% bootstrap intervals spanning zero. See `comparison.csv` for subgroup errors and `contrasts.csv` for paired differences in percentage points.

## Training and scope

The simulator covers 25 fictional Bengaluru restaurants, 10 ingredients and 274,000 daily rows over 2023–2025. No customer identities are used. Adaption Adaptive Data ran deduplication and checklist verification on 1,200 training pairs. We kept original prompts and completions because automatic enhancements changed numerical labels. AutoScientist trained a Qwen3.5-2B LoRA adapter for one epoch with rank 16 and alpha 32.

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

