import os

BASE = "max_mem"

for model in os.listdir(BASE):
    for test in os.listdir(os.path.join(BASE, model)):
        max_mem = 0
        original = 0
        for sub in os.listdir(os.path.join(BASE, model, test)):
            path = os.path.join(BASE, model, test, sub)
            with open(os.path.join(path, "stdout.log"), "r") as f:
                stdout = f.read().split("\n")
            for line in stdout:
                if line.startswith("max memory:"):
                    original = max(original, int(line.strip().split(" ")[-1]))
                    break
            traces = [trace for trace in os.listdir(path) if os.path.isdir(os.path.join(path, trace))]
            for trace in traces:
                # print(os.path.join(path, trace, "event.log"))
                with open(os.path.join(path, trace, "event.log"), "r", encoding="utf-8", errors="ignore") as f:
                    event_log = f.read().split("\n")
                for line in event_log:
                    if line.startswith("[exec] probe-mem"):
                        max_mem = max(max_mem, int(line.split(" ")[2]))
        print(model, test, original, max_mem)
