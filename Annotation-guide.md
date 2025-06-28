# What is annotation?

Annotation is setting the minimum noise level $\sigma_{tn}$ at which samples can be used for training. Intuitively, high quality samples are desirable to use at all noise levels, and thus have $\sigma_{tn}=0$, while lower quality samples will have $\sigma_{tn} > 0$. Ambient-o tests two ways of determining this value (1) fixed annotations and (2) classifier annotations.

# Fixed annotations

Fixed annotations simply assign a constant value depending on a discrete label of quality. If the latter are obtainable from the dataset, then fixed annotations can be computed using a dictionary. We show in pseudo-code the easiest case with binary qualities 'high' (0) and 'low' (1):

```
# For each sample
sample = dataset[i]
quality_label = sample['quality_label]
sigma_tn = args.fixed_annotation if quality_label != 0 else 0
```
where `fixed_annotation` is a hyper-parameter. Fixed annotations will be highly case-dependent, and thus require search to find a good value, but are simple to implement.

# Classifier annotations

A more complex but principled and effective approach is classifier annotations. Similarly to classifier guidance, we first train a noise-dependent classifier to distinguish between high-quality and low-quality samples. Then, we annotate each sample with the minimum noise level such that the classifier is almost confused i.e. has a prediction close to 0.50. In pseudo-code, assuming low-quality data has `quality_label` 1, high-quality data has `quality_label` 0, and we pick a threshold of 0.55:

We train the classifier

```
# Classifier training
for sample in dataset:
    x = sample['x']
    quality_label = sample['quality_label']
    sigma_t ~ noise distribution
    x_t = x + randn_like(x) * sigma_t
    pred = net(x_t, t)
    loss = cross_entropy(pred, quality_label)
```

And then annotate, storing the annotations $\sigma_{tn}$ in a dictionary, with the image path as a key.
```
# Classifier annotation
annotations = {}
test_levels ~ noise distribution(4096) # sample lots of sigma values
test_levels = sort(test_levels, ascending=True) # sort from small to large
for sample in dataset:
    x = sample['x']
    quality_label = sample['quality_label']
    path = sample['path']
    if quality_label == 0: # High-quality sample
        sigma_tn = 0
    else:
        noise = rand_like(x)
        pred = net(x + noise * test_levels)
        min_idx = (pred < 0.55).argmin()
        sigma_tn = test_levels[min_idx]
    annotations[path] = sigma_tn
```
For research purposes, it may be useful to store the entire prediction trajectory `pred` in addition to `sigma_tn`, as we do in the paper code.
