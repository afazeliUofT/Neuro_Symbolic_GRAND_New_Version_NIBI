# v15.4 modifications

The v15.2 training run showed best validation loss at epoch 1 and then rising validation loss. The most important causes were:
1. a training-history bug: `val_weight_acc` and `val_weight_loss` shared the same accumulator key;
2. the generated dataset was heavily AWGN-dominated after filtering despite the requested CDL-C proposal distribution;
3. the exact weight-class auxiliary loss was not used by inference and dominated the validation curve;
4. reranker/candidate supervision was too easy and over-weighted.

v15.4 addresses these by:
- stratified profile/SNR generation;
- a fixed train-history metric implementation;
- lower LR, stronger dropout/weight decay, lower rerank weight;
- zero exact-weight contribution to the optimized loss;
- keeping all v15.2 evaluation improvements: packed GRAND tests, adaptive 100-frame-error/60000-frame cap, and partial-point resume.
