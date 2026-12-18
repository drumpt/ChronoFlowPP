import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler
from utils.io_utils import instantiate_from_config


def build_dataloader(config, args=None):
    batch_size = config['dataloader']['batch_size']
    shuffle = config['dataloader']['shuffle']
    pin_memory = config['dataloader'].get('pin_memory', True)
    num_workers = config['dataloader'].get('num_workers', 4)
    config['dataloader']['train_dataset']['params']['output_dir'] = args.save_dir
    dataset = instantiate_from_config(config['dataloader']['train_dataset'])

    use_balanced = config['dataloader'].get('use_class_balanced_sampler', False)
    sampler = None
    if use_balanced:
        labels = np.asarray(getattr(dataset, 'labels', None))
        if labels is None or labels.ndim != 1:
            raise ValueError("use_class_balanced_sampler requires dataset.labels (1D)")
        _, counts = np.unique(labels, return_counts=True)
        cls_weight = {int(c): 1.0 / float(n) for c, n in zip(_, counts)}
        weights = np.array([cls_weight[int(y)] for y in labels], dtype=np.float64)
        sampler = WeightedRandomSampler(weights=torch.as_tensor(weights),
                                        num_samples=len(dataset),
                                        replacement=True)
        shuffle = False

    dataloader = torch.utils.data.DataLoader(dataset,
                                             batch_size=batch_size,
                                             shuffle=shuffle,
                                             num_workers=num_workers,
                                             pin_memory=pin_memory,
                                             persistent_workers=num_workers > 0,
                                             sampler=sampler,
                                             drop_last=False)

    dataload_info = {
        'dataloader': dataloader,
        'dataset': dataset
    }

    return dataload_info


def build_dataloader_cond(config, args=None):
    batch_size = config['dataloader']['sample_size']
    pin_memory = config['dataloader'].get('pin_memory', True)
    num_workers = config['dataloader'].get('num_workers', 4)
    config['dataloader']['test_dataset']['params']['output_dir'] = args.save_dir
    config['dataloader']['test_dataset']['params'].pop('missing_ratio', None)
    config['dataloader']['test_dataset']['params'].pop('predict_length', None)

    if args.mode == 'infill':
        if args.missing_ratio is not None and args.missing_ratio > 0:
            config['dataloader']['test_dataset']['params']['missing_ratio'] = args.missing_ratio
    elif args.mode == 'predict':
        if args.pred_len is not None and args.pred_len > 0:
            config['dataloader']['test_dataset']['params']['predict_length'] = args.pred_len

    test_dataset = instantiate_from_config(config['dataloader']['test_dataset'])

    dataloader = torch.utils.data.DataLoader(test_dataset,
                                             batch_size=batch_size,
                                             shuffle=False,
                                             num_workers=num_workers,
                                             pin_memory=pin_memory,
                                             persistent_workers=num_workers > 0,
                                             sampler=None,
                                             drop_last=False)

    dataload_info = {
        'dataloader': dataloader,
        'dataset': test_dataset
    }

    return dataload_info


if __name__ == '__main__':
    pass
