import matplotlib
matplotlib.use('Agg')
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib

matplotlib.rc('font', **{'size' : 12})

def plot(name: str, data: pd.DataFrame):

    # data for conv
    labels = data["probe"]
    ncu_ratios = data["ncu"] / data["original"]
    neutrino_ratios = data["neutrino"] / data["original"]

    epilogue = data["epilogue"] / data["neutrino"]
    kernel   = data["kernel"] / data["neutrino"]
    prologue = data["prologue"] / data["neutrino"]

    proportions = [
      [0.008547190046981101, 0.772077464754433, 0.21937534519858598],
      [0.015973571121974683, 0.21929421667871976, 0.7647322121993056],
      [0.01659435009449902, 0.22045060782593218, 0.7629550420795688]
    ]

    proportions = np.array(proportions).T
    bottoms = np.array(epilogue * neutrino_ratios)
    middles = np.array(kernel * neutrino_ratios) + bottoms
    aboves  = np.array(prologue * neutrino_ratios) + middles

    x = np.arange(len(labels))  # the label locations
    width = 0.31  # the width of the bars

    fig, ax = plt.subplots(figsize=(6,4))
    bars1 = ax.bar(x - width/2, ncu_ratios, width, label='Nsight Compute', color='#b31805')

    # Create stacked bars for green values
    # bars2_bottom = ax.bar(x + width/2, neutrino_aboves, width, label='Neutrino (Prologue)', color='#00bb00')
    bars2_middle = ax.bar(x + width/2, aboves, width, label="Neutrino (Kernel)", color='#812be1')
    bars2_bottom = ax.bar(x + width/2, bottoms, width,  label='Neutrino (Epilogue)', color='#0053d6')

    ax.set_xticks(x)
    ax.set_xticklabels(labels)

    ncu_labels = [f"{a:.2f}x" for a in ncu_ratios.tolist()]
    neutrino_labels = [f"{a:.2f}x" for a in neutrino_ratios.tolist()]
    ax.bar_label(ax.containers[0], labels=ncu_labels, label_type='edge')
    ax.margins(y=0.1)
    ax.bar_label(ax.containers[1], labels=neutrino_labels, label_type='edge')
    ax.margins(y=0.1)
    ax.set_label(name)

    ax.legend()

    # Show the plot
    ax.set_title(name)
    plt.tight_layout()
    plt.savefig(f'exposed_latency/{name}_repro.png', dpi=150)
    print(name, 'ncu', [round(v,2) for v in ncu_ratios], 'neutrino', [round(v,2) for v in neutrino_ratios])
    # plt.savefig(f"{data["name", 0]}.svg", format="svg")
plot("attn", pd.read_csv("exposed_latency/attn.csv"))
plot("gmm", pd.read_csv("exposed_latency/gmm.csv"))
plot("conv", pd.read_csv("exposed_latency/conv.csv"))
plot("gemm", pd.read_csv("exposed_latency/gemm.csv"))
