# AES-256 encryption with 13,412 fewer gates at AND depth 42

The full encryption circuit accepts a raw 256-bit key and a 128-bit block. It uses 57,316 gates, including the key schedule. The [NIST reference at the same AND depth](https://github.com/usnistgov/Circuits/blob/12030e3187853d670158608d986568416b425307/data/slp/aes/aes-encipher/aes256-encipher-a12972-ad42-g70728-gd264-xx57756-1111.circ.txt) uses 70,728. Each XOR, XNOR, AND and explicit NOT counts as one gate.

| Circuit | Reference gates | Numaro gates | AND depth, reference → Numaro |
|---|---:|---:|---:|
| AES-256 encryption | 70,728 | 57,316 | 42 → 42 |
| AES-256 decryption | 55,804 | 46,636 | 95 → 95 |
| SHA-256 compression with arbitrary chaining state | 118,287 | 112,675 | 1,607 → 1,597 |

## Reproduce

[Download the original archive](expanded-circuits.zip?raw=true). Use Python 3.10 or later and OpenSSL libcrypto with AES_encrypt and AES_decrypt available. Run with assertions enabled.

```sh
unzip expanded-circuits.zip
cd expanded-circuits
python3 verify_expanded.py
```

The archive includes all 34 candidate circuits, the pinned reference files, an inventory of SHA-256 digests, and the verifiers. Open `EXPANDED-RESULTS.md` inside the extracted folder for every comparison and links to the corresponding circuit files.

Archive SHA-256: `e8aa6cfdefea86a0fd5fcc83c410486d2b7d9290518a49b01328930e7087f5cc`.

To redraw the article figure, install matplotlib and run `python3 plot_and_layers.py expanded-circuits and-layers.png` from the directory containing the extracted folder.
