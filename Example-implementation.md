# Sampler

The following shows an example of an ambient distributed sampler. The annotations are stored in a separate data structure than the image data to avoid excessive io overhead due to rejection sampling.

```
class AmbientSampler(DistributedSampler):

    def __init__(
        self,
        dataset: Dataset,
        num_replicas: Optional[int] = None,
        rank: Optional[int] = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
        buffer: float = 0.05,
    ) -> None:
        # super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle, seed=seed, drop_last=drop_last)
        super().__init__(dataset, num_replicas=1, rank=0, shuffle=shuffle, seed=seed, drop_last=drop_last)

        self.edm_config = self.dataset.edm_config
        self.dataset.sampled_sigma_t = {} # Store sampled sigmas for later access
        self.buffer = buffer

        print(f"Dataset length: {len(self.dataset)}, num samples: {self.num_samples}, buffer: {self.buffer}, shuffle: {self.shuffle}")

    def __iter__(self):
        if self.shuffle:
            # deterministically shuffle based on epoch and seed
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()  # type: ignore[arg-type]
        else:
            indices = list(range(len(self.dataset)))  # type: ignore[arg-type]

        if not self.drop_last:
            # add extra samples to make it evenly divisible
            padding_size = self.total_size - len(indices)
            if padding_size <= len(indices):
                indices += indices[:padding_size]
            else:
                indices += (indices * math.ceil(padding_size / len(indices)))[
                    :padding_size
                ]
        else:
            # remove tail of data to make it evenly divisible.
            indices = indices[: self.total_size]
        
        rnd_normal = torch.randn((1,))
        sigma_t = (rnd_normal * self.edm_config.P_std + self.edm_config.P_mean).exp()
        
        sampled_samples = 0
        while sampled_samples < self.num_samples:
            for index in indices:
                annotations_sample = self.dataset.annotations_dataset.__getitem__(index)
                if (sigma_t > annotations_sample['sigma_tn'] * self.buffer):
                    self.dataset.sampled_sigma_t[index] = sigma_t
                    yield index
                    sampled_samples += 1
                    
                    rnd_normal = torch.randn((1,))
                    sigma_t = (rnd_normal * self.edm_config.P_std + self.edm_config.P_mean).exp()
        self.dataset.sampled_sigma_t = {}
```

# Loss

The following shows an example implementation of the ambient loss in the EDM framework.

```
class AmbientEDMLoss:
    def __init__(self, P_mean=-1.2, P_std=1.2, sigma_data=0.5, *args, **kwargs):
        self.P_mean = P_mean
        self.P_std = P_std
        self.sigma_data = sigma_data

    def __call__(self, net, x_tn, sigma_tn, sigma_t, y=None, *args, **kwargs):
        try:
            net._set_static_graph()
        except:
            pass

        sigma_tn = sigma_tn[:, None, None, None]
        sigma_t = sigma_t[:, None, None, None]

        # add additional noise to reach the level sigma
        noise_tn_to_t = torch.randn_like(x_tn) * torch.sqrt(sigma_t ** 2 - sigma_tn ** 2)
        x_t = x_tn + noise_tn_to_t

        x_hat = net(x_t, sigma_t, y)        
        x_tn_hat = (1 - sigma_tn ** 2 / sigma_t ** 2) * x_hat + (sigma_tn ** 2 / sigma_t ** 2) * x_t

        edm_weight = (self.sigma_data ** 2 + sigma_t ** 2) / (sigma_t ** 2 * self.sigma_data ** 2)
        ambient_factor = sigma_t ** 4 / ((sigma_t ** 2 - sigma_tn ** 2) ** 2)
        ambient_weight = edm_weight * ambient_factor

        loss = ambient_weight * ((x_tn_pred - x_tn) ** 2)
        return loss
```