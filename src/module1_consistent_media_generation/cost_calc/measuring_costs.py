from pathlib import Path
import statistics

import costs

MY_METRICS = Path(__file__).parent.parent / "runs" / "punch-kun-dev-batch" / "metrics_batch.json"  # path to your lesson 04 metrics_batch.json
print(MY_METRICS)
MY_T_START = None  # s, Create -> container running; None uses our T_START_S
MY_RATE = 1.5  # USD per hour your run paid; None uses section 0's price for the file's platform
T_START_S = 157.7  # s, Create -> container running; one H100 Job, 2026-11-14
MAIN_GPU = "H100"
PRICES = {
    "H100": {
        "file": "h100.json",
        "platform": "gpu-h100-sxm",
        "region": "eu-north1",
        "regular": 4.50,
        "spot": 2.07,
    }}

# Run cell to calculate the cost per card for your run
mine = costs.read_run(MY_METRICS)
my_steps = mine["steps"]
my_start = T_START_S if MY_T_START is None else MY_T_START
if MY_RATE is None:
    my_rate, rate_from = costs.rate_for(mine, PRICES)  # section 0's price for the file's platform
else:
    my_rate, rate_from = MY_RATE, "MY_RATE"

print(
    f"{mine['n']} cards on {mine['gpu']}, {mine.get('region', '?')}, "
    f"billing {mine.get('billing', '?')}, steps: {', '.join(my_steps)}"
)
costs.print_steps(my_steps)
print(
    f"\nstartup {my_start:.1f} s ({'our measurement' if MY_T_START is None else 'yours'}), "
    f"model loads {costs.model_loads(my_steps):.1f} s, "
    f"median per card {statistics.median(costs.card_times(my_steps)):.1f} s"
)

my_cost = costs.card_cost(my_steps, my_start, my_rate, counts=(1, mine["n"], 1000))
print(
    f"rate {my_rate:.2f} USD/h from {rate_from}: "
    f"F = ${my_cost['fixed_run_usd']:.2f}, c = ${my_cost['marginal_compute_usd']:.4f}"
)
for n, usd in my_cost["projected_compute_usd_per_asset"].items():
    print(f"  N={n:<5} ${usd:.4f} per card, ${usd * int(n):,.2f} for the run")