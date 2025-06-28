Welcome to the ambient-omni wiki!

# What is ambient-omni?

Ambient-omni is a simple, principled framework to train high-quality diffusion models using all available images. Typically, diffusion models are trained on curated highly filtered data pools. We show that there is immense value in the lower-quality images
that are often discarded, and how to use it for your own models.

# How does ambient-omni do this?

The first key idea is that corrupted or low-quality images become indistinguishable from high-quality images after a minimum noise level $\sigma_{tn}$. The second key idea is that, unlike the standard diffusion loss which requires target images with zero noise, the ambient diffusion loss is able to utilise images with arbitrary additive gaussian noise. Combining these two facts, ambient-o is able to extract signal from corrupted data without impacting generation quality, by first adding enough noise to mask the corruption and then training on the noised image.


# How can I use this for my codebase?

Starting from a standard diffusion implementation, you need only do four things:

## 1. Annotate your data

For every sample in your dataset, you will need a minimum noise level $\sigma_{tn}$ at which it is indistinguishable from the high-quality subset. You can either use a **fixed value** or annotate using a **classifier**. A fixed value is faster and easier to implement, though requires hyper-parameter search and yields weaker results than the classifier. You should then be able to access $sigma_{tn}$ in the training loop. In pseudo-code this should work as follows:

```
# Accessing annotations during the training loop
for sample in dataloader:
    x = sample['x'] # image
    sigma_tn = sample['sigma_tn'] # annotation
```

## 2. Change the order of your sampler

The principle of ambient-o is that low-quality images can only be used for a subset of diffusion times. This means that the standard way of first sampling images and then diffusion times no longer works, as we may get inadmissible pairs. Instead, we need to change the order: first sample a noise level $\sigma_t$, and then sample an image with $\sigma_{tn} < \sigma_t$. This can be done inside the sampler using rejection sampling. A pseudo-code implementation is given below, while an example implementation can be found [here](https://github.com/giannisdaras/ambient-omni/wiki/Example-implementation#sampler).

```
# Infinite sampler for ambient-o, respecting sigma_tn
index = 0
while True:
    sigma_t ~ noise distribution
    while dataset[i]['sigma_tn'] > sigma_t:
        index = (index + 1) % len(dataset)
    yield index
```

## 3. Adding noise once

In order for ambient-o to work, the corrupted images must be noised to $\sigma_{tn}$ **once**. This is necessary in order for the global minimiser to be high-quality. If a different noise was used every time, the model would learn to generate the low quality data. In practice, this can be done by either storing a fixed noise in the dataset, or generating the noise with a fixed per-image seed such as the dataset index.

```
# Adding noise once
for sample in dataloader:
    x = sample['x'] # image
    sigma_tn = sample['sigma_tn'] # annotation
    noise_tn = sample['noise_tn'] or randn_like(x, seed=sample['index']) * sigma_tn
    x_tn = x + noise_tn
```

## 4. Changing the diffusion loss to the ambient loss

To utilise the noisy image $x_{t_n}$ we must change the diffusion loss to be able to use it. This involves two steps: first, starting from our clean $x$ prediction using a neural network, we use Tweedie's formula to obtain a prediction of $x_{t_n}$. Second, compute the loss wrt our known $x_{t_n}$, multiplying by an additional factor to balance the loss scale across noise levels. A pseudo-code implementation is given below, while an example implementation can be found [here](https://github.com/giannisdaras/ambient-omni/wiki/Example-implementation#loss).

```
# Changing the loss
def ambient_loss(net, x_tn, sigma_tn, sigma_t):
    # Add noise to level sigma_t
    noise_tn_to_t = randn_like(x_tn) * (sigma_t^2 - sigma_tn^2)^(1/2)
    x_t = x_tn + noise_tn_to_t

    # Predict x
    x_hat = net(x_t)

    # Predict x_tn using Tweedie's and x_hat
    x_tn_hat = (1 - sigma_tn^2 / sigma_t^2) * x_hat + (sigma_tn^2 / sigma_t^2) * x_t
    
    # Compute ambient weight factor (loss scale balancing across times)
    ambient_factor = sigma_t^4 / (sigma_t^2 - sigma_tn^2)^2

    # Compute loss
    loss = diffusion_weight * ambient_factor * (x_tn_hat - x_tn)^2
```


