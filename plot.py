
import json
import plotly.graph_objects as go


# Load benchmark results
with open("results.json", "r", encoding="utf-8") as file:
    results = json.load(file)


cpu = {}
gpu = {}


# Extract execution time
for item in results["benchmarks"]:
    if item.get("run_type") == "aggregate":
        continue

    name = item["name"]
    parts = name.split("/")

    if len(parts) < 2:
        continue

    if not parts[1].isdigit():
        continue

    n = int(parts[1])
    time = item["real_time"]

    # Convert time to milliseconds
    units = {
        "ns": 1e-6,
        "us": 1e-3,
        "ms": 1,
        "s": 1e3
    }

    time *= units[item["time_unit"]]

    if name.startswith("BM_CPU/"):
        cpu[n] = time

    elif name.startswith("BM_GPU/"):
        gpu[n] = time


# Common matrix sizes
sizes = sorted(cpu.keys() & gpu.keys())

if not sizes:
    raise ValueError("No benchmark results found")


cpu_times = [cpu[n] for n in sizes]
gpu_times = [gpu[n] for n in sizes]

speedup = [
    cpu[n] / gpu[n]
    for n in sizes
]


# Real complexity graph
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=sizes,
        y=cpu_times,
        mode="lines+markers",
        name="CPU"
    )
)

fig.add_trace(
    go.Scatter(
        x=sizes,
        y=gpu_times,
        mode="lines+markers",
        name="GPU"
    )
)

fig.update_layout(
    title="Real complexity",
    xaxis_title="N",
    yaxis_title="Time, ms",
    xaxis_type="log",
    yaxis_type="log"
)

fig.write_html("complexity.html")


# Speedup graph
fig = go.Figure()

fig.add_trace(
    go.Scatter(
        x=sizes,
        y=speedup,
        mode="lines+markers",
        name="Speedup"
    )
)

fig.add_hline(
    y=1,
    line_color="black"
)

fig.update_layout(
    title="Speedup",
    xaxis_title="N",
    yaxis_title="CPU / GPU",
    xaxis_type="log",
    yaxis_type="log"
)

fig.write_html("speedup.html")


# Print results
print("Benchmark results:")

for n in sizes:
    print(
        f"N = {n:4d} | "
        f"CPU = {cpu[n]:.6f} ms | "
        f"GPU = {gpu[n]:.6f} ms | "
        f"Speedup = {cpu[n] / gpu[n]:.2f}"
    )

print("\nGraphs created successfully.")
