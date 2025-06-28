# What is this?

A very fun finding in the paper is that images of cats to generate dogs! In general, out-of-distribution images may be used to train generative models, due to the property of *locality* of natural images.

# What is locality?

Locality is defined as the property that the required context (i.e. pixel window) for optimal denoising shrinks and approaches zero as the noise level decreases. Natural images have this property, which means that diffusion models only look at a small context window when denoising at low noise levels.

# How do we use this to train with out-of-distribution images?

Have you ever accidentally zoomed in so much in a picture that you can no longer tell what you were looking at? This is exactly how it works. Out-of-distribution and in-distribution images become indistinguishable given a sufficient zoom level. Thus, at noise levels such that the required context is below this critical zoom level, out-of-distribution images are just as good as in-distribution images.

# How can use this for my code?

Starting from a standard diffusion implementation, you need only do two things:

## 1. Annotate your data

For each out-of-distribution image, find the minimum zoom level i.e. largest patch size such that it is indistinguishable from the in-distribution data. Then, annotate the image with the maximum noise level $\sigma_{\text{max}}$ such that the required context is less than or equal to the found patch size. The patch size can be found by training a patch classifier and measuring the largest size where confidence is below a certain threshold, while the noise level can be found by looking at Figure 16 of our paper.

## 2. Change your sampler

Since out-of-distribution images can only be used for a subset of diffusion times, the standard approach of first sampling images and then diffusion times no longer works, as we may get inadmissible pairs. Instead, we need to change the order: first sample a noise level $\sigma_t$, and then sample an image with $\sigma_{\text{max}} > \sigma_t$. This can be done inside the sampler using rejection sampling. A pseudo-code implementation is given below:

```
# Infinite sampler for ambient-o, respecting sigma_tn
index = 0
while True:
    sigma_t ~ noise distribution
    while dataset[i]['sigma_tn'] < sigma_max:
        index = (index + 1) % len(dataset)
    yield index
```