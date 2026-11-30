# Turing Pattern Parameter Predictor

A project that generates Gray–Scott reaction-diffusion patterns and trains a CNN to estimate the simulation parameters from a pattern image.

## Background and Motivation

In reaction-diffusion experiments, the patterns produced depend strongly on the starting parameters. Finding suitable parameter combinations can require exploring many possibilities through repeated simulations, which can be time-consuming.

This project explores whether a machine-learning model can make this search more directed. We first generate synthetic patterns using known Gray–Scott parameters, then train a CNN to estimate those parameters from a pattern image. The predicted parameters can serve as a starting point for further simulation and experimentation.

## Gray–Scott Model

The simulation models the interaction and diffusion of two chemical concentrations, `U` and `V`:

\[
\frac{\partial U}{\partial t}=D_u\nabla^2 U-UV^2+F(1-U)
\]

\[
\frac{\partial V}{\partial t}=D_v\nabla^2 V+UV^2-(F+k)V
\]

**Terms (briefly):**
- `U`, `V`: concentrations of the two chemical species.
- `Du`, `Dv`: diffusion coefficients, controlling how quickly each species spreads through space.
- `∇²U`, `∇²V`: Laplacian terms describing how concentration differs from neighboring locations; they drive diffusion.
- `UV²`: reaction term; in this model, it consumes `U` and produces `V`.
- `F`: feed rate, replenishing `U` toward its baseline concentration.
- `k`: removal/kill rate of `V`.

Different parameter combinations can produce different spatial patterns, such as spots and other Turing-like structures.

## 1. Data Generation

`generate.py` calls `pattern_generator.py` to simulate the Gray–Scott system.

- Grid/image size: `128 × 128`.
- Simulation steps: `10,000` per pattern.
- Time step (`dt`): `1.0`; grid spacing (`dx`): `1.0`.
- Parameter values are selected from predefined ranges using `numpy.linspace` grids:
  - `Du`: 0.10–0.25
  - `Dv`: 0.05–0.20
  - `F`: 0.02–0.09
  - `k`: 0.03–0.07
- Parameter combinations are filtered so `Du > Dv` and `k > F`.
- Each simulation begins with `U = 1` and `V = 0`, with 2–5 randomly placed square seed patches (`U = 0.50`, `V = 0.25`) and small random noise added to both fields.
- The simulation uses a discrete Laplacian calculated with `numpy.roll`, so the grid has wrap-around (periodic) boundaries. Concentrations are clipped to `[0, 1]` after each update.
- The final `V` concentration is saved as a PNG if its maximum value meets the visibility threshold (`0.05`). The saved image is normalized by its maximum and rendered with the `inferno` colormap.

Generated images are stored in `patterns/`. Their parameter labels and simulation metadata are stored in `metadata.csv`. The script aims to save up to 10,000 images; low-visibility results are skipped.

## 2. Data Processing

`dataset/turing_dataset.py` loads the images and their labels from `metadata.csv`.

- Rows where `image_saved` is not `1` are excluded.
- Images are opened and converted to grayscale.
- `ToTensor()` converts each image to a PyTorch tensor.
- Each image is paired with its four target parameters: `Du`, `Dv`, `F`, and `k`.
- A `DataLoader` groups samples into batches of 32 and shuffles the samples during training.

## 3. CNN Architecture

The CNN receives a grayscale `128 × 128` pattern and predicts four continuous values: `Du`, `Dv`, `F`, and `k`.

| Layer | Configuration |
|---|---|
| Convolution 1 | 1 input channel → 16 filters, kernel 5×5, stride 1, padding 2 |
| ReLU + Max Pooling | 2×2 max pooling |
| Convolution 2 | 16 → 32 filters, kernel 3×3, stride 1, padding 1 |
| ReLU + Max Pooling | 2×2 max pooling |
| Convolution 3 | 32 → 64 filters, kernel 3×3, stride 1, padding 1 |
| ReLU + Adaptive Average Pooling | Output spatial size 1×1 |
| Flatten + Fully Connected | 64 → 32, ReLU |
| Output layer | 32 → 4 (`Du`, `Dv`, `F`, `k`) |

## 4. Model Training

Training is implemented in `models/train_model.py`.

- Loss function: Mean Squared Error (MSE), comparing predicted parameters with the known simulation parameters.
- Optimizer: Adam.
- Learning rate: `0.001`.
- Batch size: `32`.
- Epochs: `20`.

For each batch, the model performs a forward pass, computes MSE, backpropagates the loss to calculate gradients, and updates the weights using Adam. The average training loss is printed after each epoch. The trained weights are saved to `results/turing_cnn.pth`.



