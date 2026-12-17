# Follow-up baseline protocol frozen before scoring

Use the original four frozen spatial folds and the final-day depth at training wells. All three covariate models use DEM elevation and the terrain wetness proxy from the input assembly. The same two variables keep the comparison focused on model class. Compute the proxy using the benchmark Gaussian-smoothed DEM and Sobel slope, then log(60 / max(slope, 0.001)) clipped to [0, 20].

- Recompute the constant comparator from the mean of final-day training depths.
- Ridge uses unpenalised intercept and training-only feature standardisation. Minimise mean squared error plus alpha times squared slope norm. Select alpha from 0.01, 0.1, 1, 10, 100 by leave-one-well-out within each outer training set. Repeat scaling in every inner split. Break ties towards stronger regularisation.
- Regression kriging uses the same selected ridge trend. Ordinary kriging uses its training residuals, an exponential correlation with e-folding distance 5 km, and nugget fraction 0.2. No variogram parameters are estimated. Check system condition numbers and maximum absolute weights and report every fold.
- The static MLP has two tanh hidden units and a linear scalar head. Standardise features and targets at training wells. Fit by full-batch gradient descent for 1,000 steps at 0.03, minimising mean squared error plus 0.1 times squared weight norm, with unpenalised biases. Use seeds 42–46 and fixed normal weight initialisation with SD 0.2.
- Report all models. Evaluate the same 15 held-out wells with the same paired station bootstrap and permutation implementation as the benchmark. Repeat deterministic vectors over seeds solely to use the common metric interface. The draws preserve station pairing across seeds.
