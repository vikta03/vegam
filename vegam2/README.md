# VEGAM 2.0
A chess engine on the graphics card, by Sserwanja Remmy Victor (Uganda): my second transformer, trained from scratch on 801 million positions, with the tree search of Leela Chess Zero.

> This is part of my engine library. The ready build is made for my own laptop (RTX 3050, Linux). VEGAM 1, its [book](../book/README.md) and its release stay as they are.

## What is new
| | VEGAM 1 (TF3-Q) | VEGAM 2 |
|---|---|---|
| Size | 9.8 million numbers, 8 blocks, 384 wide | 10.0 million numbers, 8 blocks, 384 wide |
| Training | 244 million positions, seen three times | 801 million positions, seen once |
| Training method | AdamW | Muon, with a learning rate picked by a short test |
| Sight | has to work out who attacks what | **told which piece sees which square**, directly and through one blocker |
| Score output | reads the average of the board | reads all 64 squares |
| Extra output | expected game length | **how far its own score may be off** |

On the same held-out positions VEGAM 2 finds the best move 58.2% of the time (VEGAM 1: 56.3%), and its combined error is 0.817 (0.870). In real searches on the RTX 3050 it looks at about 7,000 positions a second, 1.19 times as many as VEGAM 1, thanks to two graphics-card steps written for this network (`native/vegam_attention.cu`).

**Its playing strength against VEGAM 1 has not been measured yet.** Better predictions and more speed are good signs, not a result.

Its sense of its own error ranks positions well (0.83 rank agreement with the real error), but the search does not use it yet: counting uncertain scores less (`UncertaintyBase`, off by default) did not find better moves in a test on 1,541 positions.

## Play
1. Unpack `vegam-2.0-linux-rtx30.tar.gz` from the [v2.0.0 release](https://github.com/vikta03/vegam/releases/tag/v2.0.0).
2. Add the libraries (ONNX Runtime 1.30, TensorRT 10.16.1, CUDA 13; about 1.5 GB, from Microsoft and NVIDIA, not included here): `python3 tools/install_runtime.py --destination PATH/vegam-2.0 --gpu` from the main folder of this repository.
3. Add `vegam-2.0` to a chess program as a UCI engine. The settings in `vegam.config` are the tested ones.

`model.trt.engine` fits NVIDIA cards of the 30 series. On other cards, or without `libvegam.so`, the engine runs the same network from `model.onnx` more slowly.

## What is in this folder
- `engine/`: the nine files that differ from VEGAM 1's engine in [`../engine`](../engine). `build.sh` puts both together and compiles.
- `native/`: the two graphics-card steps and the program that prepares a network for the card.
- `export/`: from a trained network to the prepared one (`export.sh`), the speed experiments behind it (`variants.py`), and timing plus accuracy (`bench8.py`).
- `training/`: download (`vfetch.py`), filter and mix (`vprep.cpp`), network (`vmodel.py`), trainer (`vgtrain.py`).
- `tools/`: speed in real searches, "do two builds search alike?", and the release checks.

```bash
g++ -O3 -march=native -std=c++20 training/vprep.cpp -o vprep -lz -pthread
python3 training/vfetch.py SPOOL &          # Lc0 training archives in random order
./vprep SPOOL DATA --val-every 12 &         # filtered, mixed 520-byte records
python3 training/vgtrain.py --data DATA --out NETS --name vegam2 --total 801e6 --lr 1.5e-4 --mlr .005
```

Known problem: the trainer's memory use grows by about 6.5 GB an hour. It continues from its last save after a restart.

## Credits
The search, rules and time management come from **[Leela Chess Zero](https://github.com/LeelaChessZero/lc0)** (GPL-3.0-or-later), and so do the training games. The network, its training, its connection to the engine and the card steps are VEGAM work. Licences as in the [main folder](../LICENSE.md).
