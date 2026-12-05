# CSP family and alternative classifiers — DEV only (Subagent D)

- Script: `scripts/10_csp_dev.py`, runtime 708 s.
- Models: `bci/models/{csp,bandpower,mrcp}.py`. Tests: `tests/test_csp.py`.
- Results: `results/D_*`; every row is in `results/D_all_rows.csv`.
- The locked test recordings were never used.

**How to read the tables**
- Each cell shows recording-level AUROC mean±SD / recording-level balanced accuracy at a 0.5 threshold / trial-level AUROC.
- Defaults unless stated: causal 8–30 Hz filter, 2 s windows, 0.25 s step.
- Transfer views: one model is fitted on the training recordings, and metrics are computed over the test recordings.
- Stages a–h compare configurations on the dev data itself. Any choice made from them is mildly optimistic.

## a. CSP / LDA vs sLDA vs regularised CSP (Lotte & Guan 2011)
| config | within_A | within_D | within_BC | pooled | S1_to_S2 | S2_to_S1 | object_to_noobject |
|---|---|---|---|---|---|---|---|
| logvar_slda (baseline) | 0.673±0.151 / 0.54 / 0.69 | 0.843±0.041 / 0.73 / 0.97 | 0.681±0.022 / 0.59 / 0.72 | 0.658±0.148 / 0.54 / 0.69 | 0.542±0.067 / 0.54 / 0.54 | 0.473±0.118 / 0.49 / 0.48 | 0.587±0.097 / 0.53 / 0.61 |
| csp_lda nc=2 | 0.696±0.108 / 0.50 / 0.70 | 0.829±0.078 / 0.71 / 0.94 | 0.762±0.050 / 0.66 / 0.88 | 0.664±0.111 / 0.54 / 0.70 | 0.639±0.028 / 0.53 / 0.70 | 0.664±0.125 / 0.61 / 0.71 | 0.683±0.099 / 0.53 / 0.76 |
| csp_slda nc=2 | 0.694±0.106 / 0.50 / 0.70 | 0.829±0.078 / 0.70 / 0.94 | 0.759±0.054 / 0.66 / 0.88 | 0.664±0.111 / 0.54 / 0.70 | 0.639±0.028 / 0.53 / 0.70 | 0.664±0.125 / 0.61 / 0.71 | 0.683±0.099 / 0.52 / 0.76 |
| csp_lda nc=4 | 0.716±0.123 / 0.51 / 0.72 | 0.841±0.083 / 0.75 / 0.93 | 0.786±0.091 / 0.68 / 0.92 | 0.713±0.124 / 0.59 / 0.76 | 0.799±0.063 / 0.55 / 0.93 | 0.629±0.147 / 0.58 / 0.65 | 0.807±0.074 / 0.52 / 0.95 |
| csp_slda nc=4 | 0.712±0.113 / 0.50 / 0.71 | 0.842±0.083 / 0.75 / 0.93 | 0.786±0.092 / 0.69 / 0.91 | 0.714±0.124 / 0.58 / 0.75 | 0.802±0.065 / 0.55 / 0.93 | 0.629±0.147 / 0.59 / 0.65 | 0.808±0.074 / 0.52 / 0.95 |
| csp_lda nc=6 | 0.726±0.136 / 0.52 / 0.75 | 0.835±0.086 / 0.75 / 0.91 | 0.775±0.077 / 0.68 / 0.90 | 0.708±0.118 / 0.58 / 0.75 | 0.822±0.077 / 0.59 / 0.93 | 0.631±0.136 / 0.59 / 0.65 | 0.816±0.074 / 0.53 / 0.95 |
| csp_slda nc=6 | 0.728±0.131 / 0.52 / 0.73 | 0.836±0.086 / 0.75 / 0.91 | 0.777±0.076 / 0.69 / 0.89 | 0.708±0.119 / 0.58 / 0.75 | 0.822±0.077 / 0.58 / 0.93 | 0.631±0.136 / 0.59 / 0.65 | 0.818±0.072 / 0.53 / 0.96 |
| rcsp lwf nc=4 | 0.712±0.114 / 0.50 / 0.71 | 0.842±0.083 / 0.75 / 0.93 | 0.786±0.092 / 0.69 / 0.91 | 0.714±0.124 / 0.58 / 0.75 | 0.802±0.065 / 0.55 / 0.93 | 0.629±0.147 / 0.59 / 0.65 | 0.808±0.074 / 0.52 / 0.95 |
| rcsp oas nc=4 | 0.712±0.113 / 0.50 / 0.71 | 0.842±0.083 / 0.75 / 0.93 | 0.786±0.092 / 0.69 / 0.91 | 0.714±0.124 / 0.58 / 0.75 | 0.802±0.065 / 0.55 / 0.93 | 0.629±0.147 / 0.59 / 0.65 | 0.808±0.074 / 0.52 / 0.95 |
| rcsp tikhonov=0.01 nc=4 | 0.713±0.135 / 0.51 / 0.76 | 0.837±0.080 / 0.74 / 0.92 | 0.744±0.091 / 0.59 / 0.79 | 0.730±0.114 / 0.58 / 0.78 | 0.655±0.055 / 0.55 / 0.73 | 0.555±0.140 / 0.51 / 0.56 | 0.658±0.124 / 0.54 / 0.72 |
| rcsp tikhonov=0.1 nc=4 | 0.646±0.142 / 0.49 / 0.63 | 0.704±0.138 / 0.56 / 0.77 | 0.614±0.114 / 0.51 / 0.65 | 0.611±0.094 / 0.50 / 0.62 | 0.721±0.076 / 0.50 / 0.84 | 0.570±0.116 / 0.53 / 0.55 | 0.746±0.063 / 0.50 / 0.88 |
| rcsp tikhonov=0.5 nc=4 | 0.647±0.126 / 0.50 / 0.62 | 0.699±0.118 / 0.54 / 0.82 | 0.558±0.136 / 0.53 / 0.62 | 0.563±0.099 / 0.50 / 0.58 | 0.690±0.079 / 0.50 / 0.79 | 0.533±0.106 / 0.51 / 0.52 | 0.697±0.066 / 0.50 / 0.83 |
| rcsp shrink=0.1 nc=4 | 0.671±0.128 / 0.50 / 0.70 | 0.834±0.088 / 0.73 / 0.91 | 0.794±0.122 / 0.68 / 0.89 | 0.730±0.127 / 0.59 / 0.77 | 0.783±0.093 / 0.63 / 0.93 | 0.537±0.159 / 0.54 / 0.58 | 0.798±0.085 / 0.61 / 0.93 |
| rcsp shrink=0.5 nc=4 | 0.653±0.113 / 0.49 / 0.66 | 0.799±0.146 / 0.71 / 0.92 | 0.689±0.080 / 0.58 / 0.76 | 0.703±0.119 / 0.54 / 0.72 | 0.799±0.087 / 0.54 / 0.93 | 0.538±0.147 / 0.53 / 0.54 | 0.808±0.080 / 0.52 / 0.93 |

## b. Bands and FBCSP (Ang 2008/2012)
MIBIF picks the k best features plus their CSP pairs, inside fit. FBCSP-9 was run at a 0.5 s step.

| config | within_A | within_D | within_BC | pooled | S1_to_S2 | S2_to_S1 | object_to_noobject |
|---|---|---|---|---|---|---|---|
| csp_slda band 8-13 | 0.707±0.127 / 0.52 / 0.71 | 0.826±0.058 / 0.73 / 0.93 | 0.762±0.086 / 0.67 / 0.89 | 0.730±0.112 / 0.60 / 0.77 | 0.570±0.047 / 0.52 / 0.62 | 0.621±0.165 / 0.58 / 0.67 | 0.578±0.195 / 0.52 / 0.63 |
| csp_slda band 13-20 | 0.613±0.101 / 0.50 / 0.63 | 0.807±0.106 / 0.72 / 0.94 | 0.684±0.045 / 0.60 / 0.79 | 0.671±0.105 / 0.54 / 0.72 | 0.595±0.049 / 0.53 / 0.62 | 0.586±0.121 / 0.53 / 0.61 | 0.648±0.077 / 0.52 / 0.68 |
| csp_slda band 20-30 | 0.709±0.113 / 0.56 / 0.64 | 0.674±0.089 / 0.57 / 0.67 | 0.600±0.069 / 0.52 / 0.62 | 0.655±0.117 / 0.56 / 0.65 | 0.620±0.102 / 0.52 / 0.69 | 0.514±0.067 / 0.51 / 0.50 | 0.634±0.086 / 0.51 / 0.69 |
| csp_slda band 8-30 | 0.712±0.113 / 0.50 / 0.71 | 0.842±0.083 / 0.75 / 0.93 | 0.786±0.092 / 0.69 / 0.91 | 0.714±0.124 / 0.58 / 0.75 | 0.802±0.065 / 0.55 / 0.93 | 0.629±0.147 / 0.59 / 0.65 | 0.808±0.074 / 0.52 / 0.95 |
| csp_slda band 1-40 | 0.592±0.095 / 0.50 / 0.58 | 0.848±0.097 / 0.76 / 0.92 | 0.781±0.082 / 0.64 / 0.88 | 0.694±0.134 / 0.54 / 0.74 | 0.536±0.084 / 0.49 / 0.53 | 0.495±0.150 / 0.52 / 0.56 | 0.536±0.194 / 0.50 / 0.55 |
| FBCSP 9x4Hz k=4 | 0.725±0.112 / 0.59 / 0.71 | 0.854±0.074 / 0.77 / 0.93 | 0.704±0.061 / 0.64 / 0.81 | 0.740±0.105 / 0.63 / 0.78 | 0.523±0.024 / 0.50 / 0.57 | 0.661±0.149 / 0.61 / 0.70 | 0.676±0.152 / 0.59 / 0.75 |
| FBCSP 9x4Hz k=8 | 0.773±0.127 / 0.64 / 0.77 | 0.854±0.073 / 0.73 / 0.96 | 0.762±0.078 / 0.69 / 0.87 | 0.784±0.110 / 0.69 / 0.84 | 0.625±0.046 / 0.58 / 0.76 | 0.668±0.122 / 0.57 / 0.65 | 0.693±0.141 / 0.63 / 0.82 |
| FBCSP 3 physio k=4 | 0.730±0.096 / 0.56 / 0.72 | 0.835±0.077 / 0.76 / 0.94 | 0.771±0.074 / 0.68 / 0.91 | 0.729±0.123 / 0.62 / 0.77 | 0.543±0.050 / 0.51 / 0.58 | 0.634±0.130 / 0.57 / 0.67 | 0.576±0.192 / 0.52 / 0.63 |
| FBCSP 3 physio k=8 | 0.794±0.117 / 0.59 / 0.80 | 0.839±0.066 / 0.75 / 0.96 | 0.765±0.066 / 0.68 / 0.91 | 0.773±0.124 / 0.68 / 0.84 | 0.533±0.051 / 0.50 / 0.55 | 0.642±0.121 / 0.57 / 0.62 | 0.621±0.169 / 0.55 / 0.72 |

## c. Window length (csp_slda nc=4)
| config | within_A | within_D | within_BC | within_CD | pooled | S1_to_S2 | S2_to_S1 | object_to_noobject |
|---|---|---|---|---|---|---|---|---|
| csp_slda win 0.5 | 0.709±0.101 / 0.58 / 0.76 | 0.772±0.064 / 0.67 / 0.96 | 0.730±0.071 / 0.61 / 0.92 |  | 0.703±0.092 / 0.59 / 0.82 | 0.589±0.031 / 0.52 / 0.76 | 0.582±0.097 / 0.55 / 0.63 | 0.622±0.102 / 0.54 / 0.79 |
| csp_slda win 1.0 | 0.731±0.095 / 0.54 / 0.74 | 0.808±0.066 / 0.71 / 0.96 | 0.773±0.082 / 0.66 / 0.94 |  | 0.726±0.103 / 0.61 / 0.79 | 0.638±0.029 / 0.54 / 0.82 | 0.599±0.110 / 0.57 / 0.62 | 0.638±0.124 / 0.54 / 0.78 |
| csp_slda win 1.5 | 0.718±0.116 / 0.55 / 0.72 | 0.829±0.072 / 0.74 / 0.95 | 0.796±0.091 / 0.69 / 0.93 |  | 0.729±0.106 / 0.59 / 0.76 | 0.769±0.073 / 0.54 / 0.94 | 0.624±0.125 / 0.59 / 0.64 | 0.761±0.079 / 0.52 / 0.94 |
| csp_slda win 2.0 | 0.712±0.113 / 0.50 / 0.71 | 0.842±0.083 / 0.75 / 0.93 | 0.786±0.092 / 0.69 / 0.91 |  | 0.714±0.124 / 0.58 / 0.75 | 0.802±0.065 / 0.55 / 0.93 | 0.629±0.147 / 0.59 / 0.65 | 0.808±0.074 / 0.52 / 0.95 |
| csp_slda win 3.0 |  | 0.865±0.104 / 0.79 / 0.92 | 0.754±0.105 / 0.69 / 0.87 |  | 0.680±0.120 / 0.79 / 0.74 | 0.601±0.062 / 0.55 / 0.69 | 0.683±0.219 / 0.50 / 0.68 | 0.604±0.173 / 0.50 / 0.59 |
| csp_slda win 4.0 |  | 0.883±0.108 / 0.81 / 0.91 | 0.733±0.134 / 0.71 / 0.83 | 0.877±0.097 / 0.77 / 0.91 |  |  |  |  |

![](../figures/csp/window_length.png)

## d. Channels and reference (csp_slda)
`config/channel_quality.yaml` did not exist when this ran, so fixed channel subsets were used. It now exists (`recommended_global_excluded: [C5]`). The '-C5' rows correspond to that recommendation.

| config | within_A | within_D | within_BC | pooled | S1_to_S2 | S2_to_S1 | object_to_noobject |
|---|---|---|---|---|---|---|---|
| ch all8 ref none | 0.712±0.113 / 0.50 / 0.71 | 0.842±0.083 / 0.75 / 0.93 | 0.786±0.092 / 0.69 / 0.91 | 0.714±0.124 / 0.58 / 0.75 | 0.802±0.065 / 0.55 / 0.93 | 0.629±0.147 / 0.59 / 0.65 | 0.808±0.074 / 0.52 / 0.95 |
| ch -FC3 ref none | 0.731±0.162 / 0.52 / 0.73 | 0.840±0.092 / 0.76 / 0.92 | 0.770±0.079 / 0.67 / 0.89 | 0.717±0.117 / 0.59 / 0.76 | 0.818±0.066 / 0.54 / 0.94 | 0.620±0.155 / 0.58 / 0.64 | 0.821±0.057 / 0.53 / 0.96 |
| ch -C5 ref none | 0.706±0.148 / 0.51 / 0.70 | 0.859±0.063 / 0.78 / 0.95 | 0.808±0.108 / 0.70 / 0.92 | 0.760±0.126 / 0.64 / 0.81 | 0.834±0.064 / 0.58 / 0.95 | 0.642±0.154 / 0.60 / 0.67 | 0.841±0.054 / 0.56 / 0.96 |
| ch -C5-FC3 ref none | 0.728±0.161 / 0.53 / 0.72 | 0.852±0.076 / 0.76 / 0.95 | 0.805±0.091 / 0.70 / 0.92 | 0.765±0.134 / 0.63 / 0.82 | 0.837±0.061 / 0.58 / 0.95 | 0.644±0.163 / 0.60 / 0.67 | 0.843±0.052 / 0.56 / 0.96 |
| ch left{FC3,CP3,C3,C5,Cz} ref none | 0.615±0.126 / 0.51 / 0.57 | 0.823±0.067 / 0.73 / 0.91 | 0.705±0.090 / 0.60 / 0.76 | 0.572±0.161 / 0.51 / 0.58 | 0.263±0.065 / 0.32 / 0.15 | 0.508±0.113 / 0.49 / 0.51 | 0.380±0.269 / 0.39 / 0.34 |
| ch left-C5{FC3,CP3,C3,Cz} ref none | 0.597±0.123 / 0.50 / 0.54 | 0.808±0.064 / 0.70 / 0.92 | 0.776±0.025 / 0.59 / 0.78 | 0.629±0.131 / 0.50 / 0.63 | 0.263±0.058 / 0.35 / 0.13 | 0.409±0.122 / 0.42 / 0.40 | 0.359±0.269 / 0.42 / 0.30 |
| ch all8 ref car | 0.676±0.096 / 0.51 / 0.66 | 0.850±0.073 / 0.75 / 0.95 | 0.770±0.105 / 0.66 / 0.85 | 0.704±0.146 / 0.60 / 0.74 | 0.823±0.050 / 0.52 / 0.95 | 0.663±0.143 / 0.61 / 0.69 | 0.796±0.069 / 0.52 / 0.93 |
| ch all8 ref lap_c3 | 0.711±0.112 / 0.50 / 0.71 | 0.843±0.083 / 0.76 / 0.93 | 0.787±0.092 / 0.69 / 0.92 | 0.713±0.124 / 0.58 / 0.76 | 0.804±0.068 / 0.55 / 0.93 | 0.623±0.144 / 0.59 / 0.64 | 0.808±0.077 / 0.52 / 0.95 |
| ch -C5 ref car | 0.671±0.166 / 0.49 / 0.66 | 0.857±0.067 / 0.76 / 0.93 | 0.784±0.114 / 0.66 / 0.85 | 0.709±0.133 / 0.56 / 0.76 | 0.841±0.061 / 0.52 / 0.95 | 0.661±0.153 / 0.62 / 0.72 | 0.835±0.056 / 0.52 / 0.92 |
| ch -C5 ref lap_c3 | 0.707±0.151 / 0.52 / 0.70 | 0.859±0.063 / 0.78 / 0.95 | 0.811±0.110 / 0.70 / 0.92 | 0.762±0.128 / 0.64 / 0.81 | 0.834±0.065 / 0.58 / 0.95 | 0.641±0.154 / 0.60 / 0.67 | 0.841±0.054 / 0.57 / 0.96 |
| ch -C5-FC3 ref car | 0.646±0.142 / 0.51 / 0.69 | 0.853±0.072 / 0.76 / 0.93 | 0.760±0.102 / 0.68 / 0.82 | 0.764±0.113 / 0.62 / 0.79 | 0.838±0.064 / 0.53 / 0.95 | 0.658±0.141 / 0.60 / 0.68 | 0.831±0.058 / 0.53 / 0.92 |
| ch -C5-FC3 ref lap_c3 | 0.729±0.153 / 0.54 / 0.72 | 0.852±0.076 / 0.76 / 0.95 | 0.806±0.092 / 0.70 / 0.92 | 0.767±0.133 / 0.63 / 0.82 | 0.832±0.061 / 0.58 / 0.95 | 0.643±0.163 / 0.61 / 0.66 | 0.842±0.053 / 0.55 / 0.96 |

## e. Band power, PSD, baseline-normalised power, MRCP
**Baseline normalisation**
- Each band-passed channel is divided by its RMS during the label-free calibration period (5–35 s) of its own recording.
- This works online: it uses no labels and nothing is learned across recordings.
- Rows marked post-cal are scored only on windows that start at ≥35 s, so the comparison is like-for-like.

**MRCP**
- Causal 0.3–3 Hz filter; the last 1 s of each window, sampled at 10 Hz.
- The features are not cue-locked when used online, so it is doubtful they work in asynchronous use.

| config | within_A | within_D | within_BC | within_CD | pooled | S1_to_S2 | S2_to_S1 | object_to_noobject |
|---|---|---|---|---|---|---|---|---|
| bp_slda abs FB mu/beta | 0.733±0.165 / 0.59 / 0.73 | 0.824±0.086 / 0.72 / 0.93 | 0.695±0.056 / 0.61 / 0.72 |  | 0.733±0.132 / 0.63 / 0.78 | 0.573±0.032 / 0.55 / 0.63 | 0.546±0.131 / 0.51 / 0.55 | 0.623±0.133 / 0.58 / 0.68 |
| bp_slda abs FB theta-40 | 0.727±0.168 / 0.61 / 0.70 | 0.850±0.070 / 0.76 / 0.97 | 0.686±0.026 / 0.62 / 0.72 |  | 0.744±0.125 / 0.65 / 0.78 | 0.615±0.015 / 0.57 / 0.69 | 0.544±0.121 / 0.50 / 0.56 | 0.658±0.128 / 0.58 / 0.74 |
| bp_slda rel FB theta-40 | 0.649±0.142 / 0.54 / 0.62 | 0.799±0.082 / 0.66 / 0.89 | 0.666±0.051 / 0.60 / 0.72 |  | 0.734±0.113 / 0.61 / 0.77 | 0.688±0.039 / 0.59 / 0.83 | 0.583±0.158 / 0.55 / 0.60 | 0.698±0.114 / 0.59 / 0.82 |
| bp_lr abs FB mu/beta | 0.732±0.168 / 0.60 / 0.73 | 0.821±0.089 / 0.71 / 0.94 | 0.713±0.067 / 0.61 / 0.75 |  | 0.739±0.131 / 0.63 / 0.79 | 0.582±0.033 / 0.55 / 0.63 | 0.556±0.137 / 0.51 / 0.57 | 0.636±0.134 / 0.57 / 0.71 |
| bp_lr abs FB theta-40 | 0.718±0.167 / 0.60 / 0.70 | 0.842±0.073 / 0.73 / 0.97 | 0.706±0.025 / 0.63 / 0.73 |  | 0.748±0.124 / 0.65 / 0.79 | 0.623±0.014 / 0.57 / 0.69 | 0.543±0.112 / 0.49 / 0.57 | 0.671±0.124 / 0.60 / 0.76 |
| bp_lr rel FB theta-40 | 0.654±0.142 / 0.55 / 0.64 | 0.812±0.078 / 0.67 / 0.90 | 0.682±0.057 / 0.61 / 0.73 |  | 0.735±0.110 / 0.62 / 0.78 | 0.683±0.043 / 0.59 / 0.82 | 0.539±0.132 / 0.53 / 0.56 | 0.702±0.109 / 0.61 / 0.81 |
| bp_slda Welch abs | 0.721±0.155 / 0.58 / 0.75 | 0.814±0.057 / 0.71 / 0.96 | 0.661±0.018 / 0.59 / 0.72 |  | 0.717±0.115 / 0.61 / 0.78 | 0.576±0.034 / 0.53 / 0.65 | 0.536±0.093 / 0.50 / 0.53 | 0.616±0.128 / 0.55 / 0.71 |
| bp_slda Welch rel(4-40) | 0.693±0.129 / 0.54 / 0.69 | 0.772±0.067 / 0.65 / 0.92 | 0.635±0.077 / 0.56 / 0.71 |  | 0.695±0.105 / 0.57 / 0.75 | 0.612±0.015 / 0.54 / 0.71 | 0.555±0.139 / 0.53 / 0.57 | 0.640±0.117 / 0.54 / 0.74 |
| psd_svm 1Hz | 0.654±0.132 / 0.50 / 0.65 | 0.739±0.055 / 0.65 / 0.93 | 0.695±0.030 / 0.57 / 0.76 |  | 0.717±0.109 / 0.55 / 0.82 | 0.653±0.025 / 0.53 / 0.84 | 0.591±0.085 / 0.57 / 0.62 | 0.693±0.068 / 0.51 / 0.88 |
| psd_lr 2Hz | 0.725±0.136 / 0.58 / 0.70 | 0.815±0.045 / 0.71 / 0.97 | 0.709±0.032 / 0.59 / 0.74 |  | 0.747±0.120 / 0.65 / 0.83 | 0.723±0.029 / 0.60 / 0.93 | 0.655±0.128 / 0.61 / 0.68 | 0.737±0.050 / 0.58 / 0.92 |
| bp_slda abs (post-cal subset) | 0.710±0.201 / 0.63 / 0.70 | 0.823±0.091 / 0.71 / 0.93 | 0.694±0.031 / 0.59 / 0.71 |  | 0.719±0.182 / 0.63 / 0.76 | 0.564±0.036 / 0.53 / 0.60 | 0.519±0.167 / 0.51 / 0.54 | 0.618±0.142 / 0.56 / 0.64 |
| bp_slda baseline-norm | 0.750±0.167 / 0.66 / 0.72 | 0.832±0.075 / 0.70 / 0.92 | 0.715±0.026 / 0.63 / 0.75 |  | 0.727±0.158 / 0.65 / 0.73 | 0.533±0.039 / 0.52 / 0.56 | 0.537±0.161 / 0.53 / 0.50 | 0.602±0.165 / 0.56 / 0.66 |
| csp_slda 8-30 abs (post-cal) | 0.695±0.171 / 0.51 / 0.70 | 0.831±0.101 / 0.75 / 0.92 | 0.797±0.116 / 0.72 / 0.92 |  | 0.730±0.147 / 0.62 / 0.76 | 0.660±0.038 / 0.57 / 0.73 | 0.600±0.177 / 0.57 / 0.61 | 0.618±0.196 / 0.56 / 0.69 |
| mrcp_slda win2.0 base=first | 0.659±0.067 / 0.53 / 0.72 | 0.496±0.011 / 0.49 / 0.46 | 0.515±0.026 / 0.50 / 0.57 | 0.502±0.010 / 0.49 / 0.49 | 0.589±0.108 / 0.50 / 0.59 | 0.492±0.011 / 0.50 / 0.39 |  |  |
| mrcp_slda win2.0 base=none | 0.695±0.075 / 0.52 / 0.74 | 0.496±0.013 / 0.50 / 0.48 | 0.517±0.031 / 0.50 / 0.58 | 0.498±0.019 / 0.50 / 0.50 | 0.606±0.119 / 0.50 / 0.57 | 0.501±0.004 / 0.49 / 0.43 |  |  |
| mrcp_slda win3.0 base=first |  | 0.509±0.001 / 0.50 / 0.53 | 0.503±0.028 / 0.50 / 0.52 | 0.498±0.024 / 0.49 / 0.46 | 0.498±0.008 / 0.80 / 0.25 | 0.496±0.014 / 0.50 / 0.47 |  |  |

## f. EMG control
| config | within_A | within_D | within_BC | within_CD | pooled | object_to_noobject |
|---|---|---|---|---|---|---|
| csp_slda 8-30 (ref) | 0.712±0.113 / 0.50 / 0.71 | 0.842±0.083 / 0.75 / 0.93 | 0.786±0.092 / 0.69 / 0.91 | 0.827±0.076 / 0.71 / 0.93 | 0.714±0.124 / 0.58 / 0.75 | 0.808±0.074 / 0.52 / 0.95 |
| csp_slda 30-45 | 0.679±0.131 / 0.54 / 0.64 | 0.651±0.124 / 0.56 / 0.63 | 0.647±0.096 / 0.54 / 0.69 | 0.662±0.079 / 0.57 / 0.67 | 0.605±0.129 / 0.56 / 0.61 | 0.660±0.059 / 0.53 / 0.69 |
| bp_slda 30-45 | 0.682±0.124 / 0.53 / 0.63 | 0.650±0.100 / 0.57 / 0.70 | 0.588±0.050 / 0.53 / 0.56 | 0.653±0.098 / 0.57 / 0.67 | 0.613±0.110 / 0.52 / 0.58 | 0.649±0.095 / 0.52 / 0.71 |
| bp_slda 45-100 (no 55-65) | 0.665±0.095 / 0.54 / 0.60 | 0.547±0.059 / 0.53 / 0.63 | 0.519±0.005 / 0.54 / 0.52 | 0.575±0.032 / 0.55 / 0.61 | 0.619±0.082 / 0.51 / 0.58 | 0.563±0.026 / 0.51 / 0.57 |
| fbcsp 45-100 (no 55-65) | 0.607±0.157 / 0.51 / 0.56 | 0.614±0.113 / 0.57 / 0.60 | 0.623±0.068 / 0.52 / 0.61 | 0.650±0.076 / 0.57 / 0.64 | 0.609±0.089 / 0.52 / 0.57 | 0.620±0.047 / 0.52 / 0.59 |
| bp_slda mu/beta (ref) | 0.733±0.165 / 0.59 / 0.73 | 0.824±0.086 / 0.72 / 0.93 | 0.695±0.056 / 0.61 / 0.72 | 0.760±0.128 / 0.66 / 0.82 | 0.733±0.132 / 0.63 / 0.78 | 0.623±0.133 / 0.58 / 0.68 |

**Interpretation**
- In every view, the high-band models decode well below the mu/beta models.
- What high-band signal remains is largest in block A, where the object was in the hand: CSP on 30–45 Hz gives 0.68 and band power on 45–100 Hz gives 0.67.
- Above 45 Hz, decoding is near chance in B/C (0.52) and in D (0.55).
- object_to_noobject transfer stays good: 0.79–0.81 AUROC, trial-level 0.90–0.95.
- The 30–45 Hz band also contains broadband ERD and filter-tail leakage, so its scores are an upper bound on the EMG contribution.
- **Caveat:** Subagent B's EDA found broadband 20–118 Hz power increases during MI, largest at FC4/C4, in every block, with and without the object. Muscle tension can therefore contribute even in C/D. The low >45 Hz decodability in C/D only limits how much it can drive the classifier; it does not rule it out (see k).

## D-best preprocessing per view
Chosen greedily, one factor at a time, keeping a change only if it gained ≥0.01 AUROC over the default.
- within_A: band [8.0, 30.0], win 1.0 s, channels FC4,CP3,FCz,C4,Cz,C5,C3, ref none (via ['csp_slda win 1.0', 'ch -FC3 ref none'])
- within_D: band [8.0, 30.0], win 4.0 s, channels FC4,FC3,CP3,FCz,C4,Cz,C3, ref lap_c3 (via ['csp_slda win 4.0', 'ch -C5 ref lap_c3'])
- within_BC: band [8.0, 30.0], win 1.5 s, channels FC4,FC3,CP3,FCz,C4,Cz,C3, ref lap_c3 (via ['csp_slda win 1.5', 'ch -C5 ref lap_c3'])
- pooled: band [8, 13], win 1.5 s, channels FC4,CP3,FCz,C4,Cz,C3, ref lap_c3 (via ['csp_slda band 8-13', 'csp_slda win 1.5', 'ch -C5-FC3 ref lap_c3'])
- S1_to_S2: band [8.0, 30.0], win 2.0 s, channels FC4,FC3,CP3,FCz,C4,Cz,C3, ref car (via ['ch -C5 ref car'])
- S2_to_S1: band [8.0, 30.0], win 3.0 s, channels FC4,FC3,CP3,FCz,C4,Cz,C5,C3, ref car (via ['csp_slda win 3.0', 'ch all8 ref car'])
- object_to_noobject: band [8.0, 30.0], win 2.0 s, channels FC4,CP3,FCz,C4,Cz,C3, ref none (via ['ch -C5-FC3 ref none'])

## g. Transition exclusion (D-best preprocessing, csp_slda nc=4)
| config | within_D | within_A |
|---|---|---|
| mi_skip=0.0 rest_skip=1.0 | 0.911±0.064 / 0.85 / 0.95 | 0.737±0.102 / 0.63 / 0.78 |
| mi_skip=0.0 rest_skip=2.0 | 0.912±0.066 / 0.85 / 0.94 | 0.731±0.105 / 0.61 / 0.76 |
| mi_skip=0.0 rest_skip=3.0 | 0.911±0.069 / 0.86 / 0.94 | 0.718±0.103 / 0.65 / 0.78 |
| mi_skip=0.5 rest_skip=1.0 | 0.910±0.064 / 0.84 / 0.95 | 0.747±0.107 / 0.60 / 0.78 |
| mi_skip=0.5 rest_skip=2.0 | 0.912±0.068 / 0.85 / 0.94 | 0.742±0.107 / 0.58 / 0.75 |
| mi_skip=0.5 rest_skip=3.0 | 0.910±0.068 / 0.85 / 0.94 | 0.726±0.103 / 0.62 / 0.77 |
| mi_skip=1.0 rest_skip=1.0 | 0.907±0.065 / 0.83 / 0.94 | 0.746±0.106 / 0.56 / 0.76 |
| mi_skip=1.0 rest_skip=2.0 | 0.910±0.069 / 0.83 / 0.93 | 0.728±0.104 / 0.54 / 0.73 |
| mi_skip=1.0 rest_skip=3.0 | 0.907±0.069 / 0.84 / 0.93 | 0.711±0.102 / 0.58 / 0.74 |
| mi_skip=2.0 rest_skip=1.0 | 0.905±0.066 / 0.81 / 0.94 | 0.700±0.115 / 0.50 / 0.66 |
| mi_skip=2.0 rest_skip=2.0 | 0.908±0.069 / 0.81 / 0.93 | 0.694±0.097 / 0.51 / 0.65 |
| mi_skip=2.0 rest_skip=3.0 | 0.908±0.071 / 0.82 / 0.93 | 0.673±0.096 / 0.53 / 0.66 |

![](../figures/csp/transitions.png)

## h. Label lag (report only; never used for selection)
| config | within_D | within_A |
|---|---|---|
| lag=-1.0 | 0.921±0.058 / 0.84 / 0.97 | 0.674±0.105 / 0.57 / 0.73 |
| lag=0.0 | 0.913±0.066 / 0.84 / 0.94 | 0.741±0.113 / 0.57 / 0.78 |
| lag=0.5 | 0.910±0.069 / 0.83 / 0.93 | 0.728±0.104 / 0.54 / 0.73 |
| lag=1.0 | 0.907±0.070 / 0.83 / 0.93 | 0.674±0.106 / 0.52 / 0.67 |
| lag=2.0 | 0.890±0.076 / 0.82 / 0.92 | 0.605±0.115 / 0.50 / 0.65 |
| lag=3.0 | 0.845±0.094 / 0.76 / 0.89 | 0.573±0.118 / 0.49 / 0.60 |

![](../figures/csp/label_lag.png)

## i. Nested LORO D-best (outer-fold estimate)
**These scores are mildly optimistic.** The preprocessing for each view (band, window, channels, reference) was selected from stages a–d on the same dev recordings. Only the CSP hyper-parameters were selected honestly, by the inner LORO.

- Model: rcsp_slda.
- Inner LORO grid: n_components {2,4,6} × tikhonov {0,0.1,0.5}, with scm covariance.
- Transfer views select the hyper-parameters by inner LORO over the training recordings.

| config | within_A | within_D | within_BC | pooled | S1_to_S2 | S2_to_S1 | object_to_noobject |
|---|---|---|---|---|---|---|---|
| nested rcsp_slda | 0.730±0.110 / 0.55 / 0.75 | 0.892±0.076 / 0.81 / 0.91 | 0.783±0.097 / 0.64 / 0.89 | 0.754±0.120 / 0.63 / 0.81 | 0.844±0.059 / 0.52 / 0.95 | 0.757±0.227 / 0.45 / 0.70 | 0.789±0.052 / 0.57 / 0.90 |

Most frequently chosen parameters per view: {"within_A": {"cov": "scm", "n_components": "6", "tikhonov": "0.0"}, "within_D": {"cov": "scm", "n_components": "2", "tikhonov": "0.0"}, "within_BC": {"cov": "scm", "n_components": "6", "tikhonov": "0.0"}, "pooled": {"cov": "scm", "n_components": "6", "tikhonov": "0.0"}, "S1_to_S2": {"cov": "scm", "n_components": "6", "tikhonov": "0.0"}, "S2_to_S1": {"cov": "scm", "n_components": "4", "tikhonov": "0.0"}, "object_to_noobject": {"cov": "scm", "n_components": "6", "tikhonov": "0.0"}}. Tikhonov regularisation was never selected.

### Causal vs zero-phase (report only; zero-phase is not deployable)
| config | within_A | within_D | pooled |
|---|---|---|---|
| causal | 0.730±0.110 / 0.55 / 0.75 | 0.886±0.073 / 0.80 / 0.91 | 0.755±0.121 / 0.63 / 0.81 |
| zero-phase | 0.733±0.109 / 0.57 / 0.75 | 0.886±0.080 / 0.81 / 0.91 | 0.749±0.126 / 0.63 / 0.80 |

The two are equivalent: differences are ≤0.006 AUROC.

## j. Block permutation tests
- 200 permutations, with labels permuted at segment level within each recording.
- The whole pipeline is refitted for each permutation, at a 0.5 s step.

- within_D: observed 0.887, null mean 0.496, null 95th percentile 0.606, **p = 0.005** (the smallest p attainable is 1/201).
- pooled: observed 0.756, null mean 0.499, null 95th percentile 0.545, **p = 0.005** (the smallest p attainable is 1/201).

![](../figures/csp/perm_within_D.png) ![](../figures/csp/perm_pooled.png)

These tests show the scores are above chance. They do not show the signal is cortical (see f and k).

## k. CSP patterns (Haufe 2014)
D-best was fitted with nc=6 on all D dev recordings and on all A dev recordings. Filter plots (`filters_block*.png`) are not interpretable as sources.

![](../figures/csp/patterns_blockD.png)
![](../figures/csp/patterns_blockD_all8.png)
![](../figures/csp/patterns_blockA.png)
![](../figures/csp/patterns_blockA_all8.png)

Energy share per channel (a²/Σa²):
```
{
 "D": [
  {
   "lambda": 0.589,
   "peak": "FC4",
   "FC4": 0.787,
   "FC3": 0.001,
   "CP3": 0.029,
   "FCz": 0.003,
   "C4": 0.16,
   "Cz": 0.019,
   "C3": 0.002
  },
  {
   "lambda": 0.579,
   "peak": "FC3",
   "FC4": 0.132,
   "FC3": 0.385,
   "CP3": 0.12,
   "FCz": 0.123,
   "C4": 0.1,
   "Cz": 0.138,
   "C3": 0.001
  },
  {
   "lambda": 0.544,
   "peak": "FCz",
   "FC4": 0.176,
   "FC3": 0.161,
   "CP3": 0.092,
   "FCz": 0.269,
   "C4": 0.148,
   "Cz": 0.149,
   "C3": 0.004
  },
  {
   "lambda": 0.485,
   "peak": "Cz",
   "FC4": 0.151,
   "FC3": 0.071,
   "CP3": 0.105,
   "FCz": 0.166,
   "C4": 0.161,
   "Cz": 0.34,
   "C3": 0.006
  },
  {
   "lambda": 0.358,
   "peak": "CP3",
   "FC4": 0.074,
   "FC3": 0.039,
   "CP3": 0.726,
   "FCz": 0.012,
   "C4": 0.11,
   "Cz": 0.011,
   "C3": 0.028
  },
  {
   "lambda": 0.335,
   "peak": "C4",
   "FC4": 0.031,
   "FC3": 0.001,
   "CP3": 0.379,
   "FCz": 0.0,
   "C4": 0.479,
   "Cz": 0.11,
   "C3": 0.0
  }
 ],
 "D_all8": [
  {
   "lambda": 0.582,
   "peak": "C5",
   "FC4": 0.374,
   "FC3": 0.025,
   "CP3": 0.037,
   "FCz": 0.014,
   "C4": 0.101,
   "Cz": 0.032,
   "C5": 0.377,
   "C3": 0.04
  },
  {
   "lambda": 0.575,
   "peak": "FC3",
   "FC4": 0.076,
   "FC3": 0.288,
   "CP3": 0.089,
   "FCz": 0.097,
   "C4": 0.069,
   "Cz": 0.105,
   "C5": 0.147,
   "C3": 0.128
  },
  {
   "lambda": 0.539,
   "peak": "FCz",
   "FC4": 0.131,
   "FC3": 0.131,
   "CP3": 0.079,
   "FCz": 0.216,
   "C4": 0.116,
   "Cz": 0.121,
   "C5": 0.04,
   "C3": 0.166
  },
  {
   "lambda": 0.477,
   "peak": "Cz",
   "FC4": 0.135,
   "FC3": 0.063,
   "CP3": 0.099,
   "FCz": 0.153,
   "C4": 0.145,
   "Cz": 0.309,
   "C5": 0.006,
   "C3": 0.091
  },
  {
   "lambda": 0.346,
   "peak": "CP3",
   "FC4": 0.063,
   "FC3": 0.029,
   "CP3": 0.507,
   "FCz": 0.011,
   "C4": 0.106,
   "Cz": 0.006,
   "C5": 0.064,
   "C3": 0.215
  },
  {
   "lambda": 0.324,
   "peak": "C4",
   "FC4": 0.026,
   "FC3": 0.001,
   "CP3": 0.353,
   "FCz": 0.0,
   "C4": 0.415,
   "Cz": 0.097,
   "C5": 0.011,
   "C3": 0.097
  }
 ],
 "A": [
  {
   "lambda": 0.578,
   "peak": "C5",
   "FC4": 0.169,
   "CP3": 0.183,
   "FCz": 0.067,
   "C4": 0.11,
   "Cz": 0.101,
   "C5": 0.296,
   "C3": 0.074
  },
  {
   "lambda": 0.554,
   "peak": "FC4",
   "FC4": 0.374,
   "CP3": 0.029,
   "FCz": 0.137,
   "C4": 0.191,
   "Cz": 0.042,
   "C5": 0.222,
   "C3": 0.005
  },
  {
   "lambda": 0.548,
   "peak": "CP3",
   "FC4": 0.092,
   "CP3": 0.211,
   "FCz": 0.207,
   "C4": 0.138,
   "Cz": 0.112,
   "C5": 0.137,
   "C3": 0.103
  },
  {
   "lambda": 0.443,
   "peak": "C5",
   "FC4": 0.065,
   "CP3": 0.043,
   "FCz": 0.127,
   "C4": 0.04,
   "Cz": 0.289,
   "C5": 0.432,
   "C3": 0.005
  },
  {
   "lambda": 0.415,
   "peak": "C5",
   "FC4": 0.005,
   "CP3": 0.051,
   "FCz": 0.012,
   "C4": 0.079,
   "Cz": 0.1,
   "C5": 0.472,
   "C3": 0.283
  },
  {
   "lambda": 0.388,
   "peak": "C4",
   "FC4": 0.066,
   "CP3": 0.001,
   "FCz": 0.001,
   "C4": 0.536,
   "Cz": 0.001,
   "C5": 0.204,
   "C3": 0.191
  }
 ],
 "A_all8": [
  {
   "lambda": 0.581,
   "peak": "C5",
   "FC4": 0.165,
   "FC3": 0.028,
   "CP3": 0.168,
   "FCz": 0.06,
   "C4": 0.106,
   "Cz": 0.092,
   "C5": 0.307,
   "C3": 0.072
  },
  {
   "lambda": 0.554,
   "peak": "FC4",
   "FC4": 0.356,
   "FC3": 0.003,
   "CP3": 0.109,
   "FCz": 0.094,
   "C4": 0.155,
   "Cz": 0.018,
   "C5": 0.264,
   "C3": 0.0
  },
  {
   "lambda": 0.55,
   "peak": "FCz",
   "FC4": 0.112,
   "FC3": 0.132,
   "CP3": 0.143,
   "FCz": 0.184,
   "C4": 0.136,
   "Cz": 0.099,
   "C5": 0.113,
   "C3": 0.082
  },
  {
   "lambda": 0.437,
   "peak": "Cz",
   "FC4": 0.068,
   "FC3": 0.014,
   "CP3": 0.08,
   "FCz": 0.151,
   "C4": 0.075,
   "Cz": 0.399,
   "C5": 0.201,
   "C3": 0.012
  },
  {
   "lambda": 0.41,
   "peak": "C5",
   "FC4": 0.001,
   "FC3": 0.058,
   "CP3": 0.032,
   "FCz": 0.003,
   "C4": 0.064,
   "Cz": 0.05,
   "C5": 0.54,
   "C3": 0.252
  },
  {
   "lambda": 0.387,
   "peak": "C4",
   "FC4": 0.055,
   "FC3": 0.088,
   "CP3": 0.001,
   "FCz": 0.0,
   "C4": 0.41,
   "Cz": 0.0,
   "C5": 0.246,
   "C3": 0.198
  }
 ]
}
```

**Interpretation (with the orchestrator's review)**

All eigenvalues lie close to 0.5 (0.33–0.59), so the variance contrast between the classes is weak.

**1. Block D (8–30 Hz, lap_c3, without C5)**
- The top MI>rest component (λ 0.59) is concentrated on FC4/C4: FC4 holds 79 % of the energy and C4 16 %.
- Subagent B found broadband 20–118 Hz power increases during MI, largest at FC4/C4, in every block, with and without the object. So this component may reflect muscle tension rather than cortical activity.
- The rest>MI (ERD) components (λ 0.34–0.36) are broad and central:
  - CP3 holds 73 % in one; C4/CP3 dominate another.
  - With all 8 channels, CP3 holds 51 % and C3 22 %.
  - Cz loads on the components near λ 0.5.
- This ERD picture is physiologically plausible for right-hand MI.
- Under lap_c3, C3 carries little weight because it is then a low-amplitude Laplacian derivation.
- **Recommendation:** re-test with 8–20 Hz. B found consistent mu/low-beta ERD in 3/3 D recordings, whereas 20–30 Hz shows MI-related increases.

**2. Block A (FC3 removed, C5 kept)**
- The patterns load heavily on C5, which is the peak in 4 of 6 patterns. C5 is bad in 13/18 recordings according to `config/channel_quality.yaml`.
- They also load on C3, which is bridged to C5 in trial_1–4.
- C4 dominates the strongest ERD-side component.
- These patterns are **not physiologically credible**. Block A decoding (0.73) should be treated as likely artefact- or EMG-influenced. This fits the A-specific high-band decodability in f.

**3.** All D-best preprocessing was selected on the dev data, so every nested score is mildly optimistic.

## Recommendations
- **Phase 5 models:**
  - Exclude C5 globally, following channel_quality.yaml.
  - Re-run D-best at 8–20 Hz, and compare a lap_c3 vs CAR reference.
  - Use nc 2–6 with no Tikhonov regularisation; it was never selected.
  - Keep filter-bank bp_slda as the secondary model.
- **Interpretation:** treat block A and pooled results as artefact-suspect.
- **Online:**
  - Adapt the threshold or bias per session, using calibration-period baseline normalisation or re-centering. Balanced accuracy collapses in the transfer views (S1_to_S2 0.52, S2_to_S1 0.45) while AUROC holds.
  - Use 2–4 s windows for C/D.

## Caveats
- **Labels:** they are planned spoken cues, uncertain by ±2–4 s.
- **Sample size:** there are only 3 D dev and 3 B/C dev recordings, so the SDs are large.
- **Windows:** they overlap, so the trial-level AUROC is the more independent unit.
- **psd_svm calibration:** it uses window-level internal folds of the training data. Ranking is unaffected.
- **Baseline normalisation:** it is applied outside the estimator, as a label-free per-recording scaling (documented in bandpower.py).
- **Orchestrator module issues:**
  - ev.dataset caches only a single key.
  - permutation_test runs serially and does not return the null distribution, so the script parallelises it with the harness functions.
  - Balanced accuracy at a fixed 0.5 threshold is misleading in the transfer views.
