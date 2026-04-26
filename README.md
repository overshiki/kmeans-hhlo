# kmeans-hhlo

A tiny project demonstrating the usability of the [HHLO](https://hackage.haskell.org/package/hhlo) backend.

K-Means clustering on HHLO — a self-contained demo that runs Lloyd's algorithm as a compiled XLA program via PJRT.

## What it does

This project implements K-Means clustering (K=3, N=3000, D=2) using [HHLO](https://hackage.haskell.org/package/hhlo), a Haskell frontend for StableHLO. Unlike the hasktorch example it is modeled after, the **entire iterative loop compiles to a single graph** and executes on-device without host round-trips per iteration.

- **Pairwise distance** via broadcasting
- **Cluster assignment** with a hardcoded 3-way argmin
- **Center update** via one-hot mask + matrix multiplication (static-shape friendly)
- **Lloyd iteration** inside a `stablehlo.while` loop
- **Visualization** with hvega → `kmeans.html`

## Quick start

```bash
# 1. Download PJRT plugin
./scripts/pjrt_script.sh

# 2. Build
cabal build

# 3. Run
cabal run kmeans-hhlo

# 4. Open the result
open kmeans.html        # macOS
xdg-open kmeans.html    # Linux
```

To use a custom PJRT plugin:
```bash
export KMEANS_HHLO_PJRT_PLUGIN=/path/to/libpjrt_cpu.so
cabal run kmeans-hhlo
```

## Result

Running the executable produces `kmeans.html`, an interactive scatter plot showing 3000 2-D points colored by their assigned cluster. Example output:

```
Wrote kmeans.html
```

The compiled StableHLO module is printed to MLIR text internally; the loop body (distance → argmin → center update → convergence check) runs entirely inside PJRT as one compiled executable.

The result screen-shot looks like this:

![screen-shot](./png/result-screen-shot.png)

## Architecture

```
Host Haskell
  ├── Generate 3×1000 2-D blobs (Box-Muller Gaussian via System.Random)
  ├── Build StableHLO module via HHLO EDSL
  ├── Compile → PJRT executable
  ├── Upload data + initial centers
  ├── Execute (single device call)
  ├── Download final centers
  └── Plot with hvega
```

Synthetic data is generated with the **Box-Muller transform** to produce standard-normal Gaussian clusters, then shifted by +3 and +6 along the x-axis.

## License

MIT
