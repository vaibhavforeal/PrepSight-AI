"""Query the local llama.cpp server with a synthetic restaurant scenario."""
import json
import urllib.request

prompt = """Forecast Green chilli for one day at a Vegetarian restaurant in Bengaluru. As of 2025-08-15, target 2025-08-16 (Saturday, 1 days ahead). Capacity 190 customers/day. Scheduled events: none. Booking requests known for target: 2. Past 56 days: mean daily use 0.495 kg, waste 4.75% of usage. Last four matching weekdays averaged 0.610 kg. Supplier INR/kg: latest 87.25, 7-day mean 89.38, 56-day mean 97.12. Return only JSON numbers for demand_kg (net), price_inr_per_kg and cost_inr (including waste)."""
fields = ["demand_kg", "price_inr_per_kg", "cost_inr"]
schema = dict(type="object", properties={k: dict(type="number") for k in fields},
              required=fields, additionalProperties=False)
payload = dict(messages=[dict(role="user", content=prompt)], max_tokens=96,
               temperature=0, seed=42, response_format=dict(type="json_schema",
               json_schema=dict(name="forecast", strict=True, schema=schema)))
request = urllib.request.Request("http://127.0.0.1:18543/v1/chat/completions",
    json.dumps(payload).encode(), {"Content-Type": "application/json"})
with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=480) as response:
    print(json.load(response)["choices"][0]["message"]["content"])
