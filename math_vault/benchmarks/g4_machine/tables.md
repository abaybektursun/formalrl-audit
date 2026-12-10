rows: 21, all records identical to G8 (all 3 machine modes): True

### N = 100,000, C = 32768 (single-threaded machine, best of reps, ms; ns/record in brackets)

| distribution | D | T | G8 heap | G8 slices | G8 adaptive (default) | G4 | G4 speedup vs G8 default | vs best G8 variant | auto: choice, ms | auto speedup vs G8 default |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform_1_C | 31198 | 41186 | 0.675 (16.4) | 0.905 (22.0) | 0.688 (16.7) | 0.740 (18.0) | 0.93x | 0.91x | g8, 0.698 | 0.99x |
| uniform_1_C2 | 16351 | 41586 | 0.619 (14.9) | 0.759 (18.3) | 0.631 (15.2) | 0.519 (12.5) | 1.22x | 1.19x | g4, 0.511 | 1.23x |
| uniform_C4_C2 | 8193 | 18873 | 0.209 (11.1) | 0.218 (11.5) | 0.216 (11.4) | 0.139 (7.3) | 1.55x | 1.51x | g4, 0.142 | 1.52x |
| few50 | 50 | 82 | 0.001 (14.6) | 0.001 (14.6) | 0.001 (14.6) | 0.001 (14.6) | 1.00x | 1.00x | g8, 0.001 | 1.00x |
| zipf | 16664 | 25511 | 0.500 (19.6) | 0.576 (22.6) | 0.510 (20.0) | 0.426 (16.7) | 1.20x | 1.17x | g4, 0.425 | 1.20x |
| adv_dense | 8745 | 69741 | 1.896 (27.2) | 1.299 (18.6) | 1.277 (18.3) | 0.779 (11.2) | 1.64x | 1.64x | g4, 0.775 | 1.65x |
| adv_chain | 15 | 197 | 0.003 (14.7) | 0.001 (7.1) | 0.002 (9.1) | 0.002 (8.6) | 1.06x | 0.82x | g8, 0.002 | 0.95x |

### N = 1,000,000, C = 32768 (single-threaded machine, best of reps, ms; ns/record in brackets)

| distribution | D | T | G8 heap | G8 slices | G8 adaptive (default) | G4 | G4 speedup vs G8 default | vs best G8 variant | auto: choice, ms | auto speedup vs G8 default |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform_1_C | 32768 | 47477 | 0.737 (15.5) | 1.083 (22.8) | 0.756 (15.9) | 0.815 (17.2) | 0.93x | 0.90x | g8, 0.767 | 0.99x |
| uniform_1_C2 | 16384 | 61674 | 0.739 (12.0) | 0.870 (14.1) | 0.760 (12.3) | 0.648 (10.5) | 1.17x | 1.14x | g4, 0.647 | 1.17x |
| uniform_C4_C2 | 8193 | 19344 | 0.210 (10.8) | 0.214 (11.1) | 0.214 (11.1) | 0.138 (7.2) | 1.55x | 1.52x | g4, 0.143 | 1.50x |
| few50 | 50 | 102 | 0.001 (13.7) | 0.001 (13.7) | 0.001 (13.7) | 0.001 (12.7) | 1.08x | 1.08x | g8, 0.001 | 1.00x |
| zipf | 32307 | 86578 | 1.036 (12.0) | 1.200 (13.9) | 1.062 (12.3) | 0.932 (10.8) | 1.14x | 1.11x | g4, 0.933 | 1.14x |
| adv_dense | 16392 | 131025 | 2.481 (18.9) | 1.834 (14.0) | 1.654 (12.6) | 1.080 (8.2) | 1.53x | 1.53x | g4, 1.083 | 1.53x |
| adv_chain | 15 | 197 | 0.002 (9.1) | 0.002 (7.6) | 0.002 (9.1) | 0.002 (8.1) | 1.12x | 0.94x | g8, 0.002 | 1.00x |

### N = 5,000,000, C = 32768 (single-threaded machine, best of reps, ms; ns/record in brackets)

| distribution | D | T | G8 heap | G8 slices | G8 adaptive (default) | G4 | G4 speedup vs G8 default | vs best G8 variant | auto: choice, ms | auto speedup vs G8 default |
|---|---|---|---|---|---|---|---|---|---|---|
| uniform_1_C | 32768 | 48365 | 0.783 (16.2) | 1.157 (23.9) | 0.801 (16.6) | 0.866 (17.9) | 0.93x | 0.90x | g8, 0.819 | 0.98x |
| uniform_1_C2 | 16384 | 65567 | 0.761 (11.6) | 0.950 (14.5) | 0.773 (11.8) | 0.663 (10.1) | 1.17x | 1.15x | g4, 0.678 | 1.14x |
| uniform_C4_C2 | 8193 | 19387 | 0.213 (11.0) | 0.222 (11.5) | 0.217 (11.2) | 0.141 (7.3) | 1.54x | 1.51x | g4, 0.145 | 1.49x |
| few50 | 50 | 73 | 0.001 (13.7) | 0.002 (21.9) | 0.001 (15.1) | 0.001 (15.1) | 1.00x | 0.91x | g8, 0.001 | 1.10x |
| zipf | 32768 | 97239 | 1.046 (10.8) | 1.211 (12.5) | 1.063 (10.9) | 0.944 (9.7) | 1.13x | 1.11x | g4, 0.953 | 1.11x |
| adv_dense | 16398 | 131048 | 2.472 (18.9) | 1.725 (13.2) | 1.597 (12.2) | 1.099 (8.4) | 1.45x | 1.45x | g4, 1.091 | 1.46x |
| adv_chain | 15 | 197 | 0.002 (9.1) | 0.001 (7.1) | 0.002 (9.1) | 0.002 (8.1) | 1.12x | 0.88x | g8, 0.002 | 1.00x |

### Guard check: chosen machine vs the faster of G4 / G8 default (same measurements)

rows where the chosen machine is > 1.05x the faster one: 4
* N=100,000 adv_chain: chose g8 1.8 us vs best 1.7 us (1.06x)  [sub-10 us row]
* N=1,000,000 few50: chose g8 1.4 us vs best 1.3 us (1.08x)  [sub-10 us row]
* N=1,000,000 adv_chain: chose g8 1.8 us vs best 1.6 us (1.12x)  [sub-10 us row]
* N=5,000,000 adv_chain: chose g8 1.8 us vs best 1.6 us (1.12x)  [sub-10 us row]

### Projected end-to-end G8 pack() with the guarded (auto) machine (dense path, measured G8 totals)

projected = G8 total - (G8 in-pack machine time) * (1 - auto/G8-adaptive standalone ratio); the machine is on the
critical path of pack_dense (thread 0 runs it while the others trail it), so its saving carries over 1:1.

| N | distribution | threads | G8 total ms | G8 machine in pack ms | projected total ms | gain |
|---|---|---|---|---|---|---|
| 100,000 | uniform_1_C | 2 | 1.241 | 0.782 | 1.253 | 0.99x |
| 100,000 | uniform_1_C2 | 2 | 1.222 | 0.686 | 1.091 | 1.12x |
| 100,000 | uniform_C4_C2 | 2 | 0.485 | 0.250 | 0.399 | 1.21x |
| 100,000 | zipf | 2 | 1.048 | 0.620 | 0.945 | 1.11x |
| 100,000 | adv_dense | 2 | 1.859 | 1.376 | 1.318 | 1.41x |
| 1,000,000 | uniform_1_C | 2 | 2.541 | 0.848 | 2.553 | 1.00x |
| 1,000,000 | uniform_1_C2 | 2 | 2.583 | 0.819 | 2.461 | 1.05x |
| 1,000,000 | uniform_C4_C2 | 2 | 1.329 | 0.252 | 1.245 | 1.07x |
| 1,000,000 | zipf | 2 | 3.435 | 1.154 | 3.296 | 1.04x |
| 1,000,000 | adv_dense | 2 | 3.386 | 1.753 | 2.781 | 1.22x |
| 5,000,000 | uniform_1_C | 2 | 9.149 | 0.955 | 9.170 | 1.00x |
| 5,000,000 | uniform_1_C2 | 2 | 6.932 | 0.842 | 6.829 | 1.02x |
| 5,000,000 | uniform_C4_C2 | 2 | 5.153 | 0.279 | 5.061 | 1.02x |
| 5,000,000 | zipf | 2 | 8.584 | 1.143 | 8.467 | 1.01x |
| 5,000,000 | adv_dense | 2 | 7.239 | 1.668 | 6.711 | 1.08x |

load1 during rows: 2.6 .. 2.7

### Small N (machine only, microseconds, best of 31; G8's pack() small path always runs the G8 machine)

| N | distribution | D | T | G8 default | G4 | auto (choice) |
|---|---|---|---|---|---|---|
| 1024 | uniform_1_C | 998 | 1008 | 14.2 | 12.1 | 15.1 (g8) |
| 1024 | uniform_1_C2 | 994 | 1011 | 17.0 | 11.7 | 12.1 (g4) |
| 1024 | uniform_C4_C2 | 949 | 988 | 14.0 | 8.4 | 8.1 (g4) |
| 1024 | few50 | 50 | 111 | 1.4 | 1.2 | 1.3 (g8) |
| 1024 | zipf | 607 | 693 | 11.6 | 7.3 | 7.4 (g4) |
| 1024 | adv_dense | 142 | 997 | 9.9 | 9.1 | 9.0 (g4) |
| 1024 | adv_chain | 8 | 49 | 0.5 | 0.9 | 0.5 (g8) |
| 4096 | uniform_1_C | 3840 | 3964 | 53.1 | 85.3 | 55.5 (g8) |
| 4096 | uniform_1_C2 | 3640 | 3867 | 85.6 | 58.2 | 59.6 (g4) |
| 4096 | uniform_C4_C2 | 3163 | 3635 | 57.9 | 28.6 | 30.4 (g4) |
| 4096 | few50 | 50 | 77 | 1.1 | 1.1 | 1.1 (g8) |
| 4096 | zipf | 1805 | 2157 | 42.9 | 23.7 | 24.6 (g4) |
| 4096 | adv_dense | 514 | 4010 | 52.5 | 39.9 | 38.0 (g4) |
| 4096 | adv_chain | 10 | 81 | 0.9 | 1.5 | 0.9 (g8) |
| 32768 | uniform_1_C | 20575 | 24276 | 411.0 | 480.7 | 428.2 (g8) |
| 32768 | uniform_1_C2 | 14158 | 22886 | 480.9 | 386.4 | 395.2 (g4) |
| 32768 | uniform_C4_C2 | 8017 | 15862 | 220.9 | 140.0 | 141.1 (g4) |
| 32768 | few50 | 50 | 73 | 1.1 | 1.3 | 1.1 (g8) |
| 32768 | zipf | 8554 | 11458 | 247.0 | 193.0 | 193.3 (g4) |
| 32768 | adv_dense | 3658 | 29128 | 527.2 | 358.5 | 350.1 (g4) |
| 32768 | adv_chain | 13 | 144 | 1.4 | 1.0 | 1.4 (g8) |

small-N rows identical: True
