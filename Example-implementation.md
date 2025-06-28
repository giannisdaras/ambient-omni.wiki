# Distributed sampler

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