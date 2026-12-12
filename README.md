# OrderTrace

Say a motor is running at 1,200 rpm. A vibration that repeats twice per revolution shows up at 40 Hz. Now run the same motor at 2,100 rpm and that peak moves to 70 Hz. So how do you tell a classifier that it's looking at the same thing?

I tried dividing each frequency by the shaft frequency. In both cases the answer is 2, which is what we call the second order. Then I tried a slightly unfair test. I kept the vibration data exactly the same and gave the model an RPM reading that was 8% too high.

![Simulated spectra at two speeds and macro-F1 under three test conditions](benchmark.png)

## Run the experiment

Use Python 3.12 in a fresh virtual environment. The checked-in neural network runs with NumPy alone. Install all dependencies to train, evaluate and plot.

```sh
python -m pip install -r requirements.txt
python predict.py --demo misalignment-like --rpm 2100
python -m unittest -v
python train.py
python plot.py
```

For a single constant-speed recording, use `python predict.py --csv sample.csv --rpm 1450`. Supply exactly 4,096 finite values in a single column without a header, sampled at 2,048 Hz. The loader checks the column shape. A constant recording used to get a nominal score near 1.0 even with a disconnected sensor simulated by all zeros. Inference now rejects any flat recording before computing a spectrum. This check cannot detect every type of sensor failure. Amplitudes must match the synthetic scale. The parser accepts 600–3,000 rpm, while the benchmark covers a narrower range.

## Results

Macro-F1 gives each of four simulated classes equal weight. The experiment uses 2,880 training windows from 24 simulated rigs at 900–1,650 rpm. Each test condition uses 480 windows at 1,800–2,400 rpm from six unseen rigs. The speed-bias case reuses the first test set with incorrect speed metadata.

| Features and classifier | Higher speed | Heavy noise | RPM bias +8% |
|---|---:|---:|---:|
| Fixed Hz, logistic regression | 0.3853 | 0.3693 | 0.3853 |
| Order, logistic regression | **0.9382** | **0.8963** | 0.3394 |
| Order, three-hidden-layer MLP | 0.9090 | 0.8857 | **0.4834** |

The biggest improvement came from representing the physics. Linear classification won two conditions. An 8% speed error displaced peaks from their training bands. The frequency-only baseline ignores the tachometer, so its predictions stayed identical. Inspect [the confusion matrices](report.json) for class-specific errors. Rows are true labels and columns are predictions, ordered as nominal, imbalance-like, misalignment-like and looseness-like.

## Design

1. [signals.py](signals.py) generates harmonic mixtures with rig-specific gain and tilt, random phase, a 50 Hz background and white noise. Training includes ±3.5% RPM jitter and noise standard deviations from 0.12 to 0.90.
2. Subtract the mean, apply a Hann window and take the real FFT. Extract log-scaled peaks from 48 bands in Hz or shaft orders. This approximation assumes nearly constant speed within each window.
3. [train.py](train.py) standardizes features using training statistics and fits logistic regression and a ReLU network with 48, 24 and 12 hidden units, Adam and early stopping. The early-stopping split is internal to the training rigs.
4. [predict.py](predict.py) reads plain JSON weights and evaluates the network with NumPy. Tests replay the higher-speed confusion matrix from the exported parameters.

## Limits and next experiment

The labels describe invented spectral signatures. Real faults can overlap and depend on sensor mounting, load and machine geometry. Scores are uncalibrated and these results establish no field performance. Before drawing conclusions about machinery, collect independent labeled recordings, split by physical machine, and evaluate tachometer uncertainty and variable-speed runs. Retraining can vary slightly with numerical libraries.
