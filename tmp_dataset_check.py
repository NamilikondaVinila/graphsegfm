from datasets.cell_dataset import CellDataset

for dataset_name in ['monuseg', 'tnbc']:
    config = {
        'experiment': {'seed': 42},
        'data': {
            'dataset_name': dataset_name,
            'data_dir': 'datasets',
            'image_size': [128, 128],
            'batch_size': 2,
            'num_workers': 0,
            'val_split': 0.2,
        },
        'preprocessing': {
            'normalize': True,
            'normalize_type': 'min_max',
            'clahe': True,
            'clahe_clip_limit': 2.0,
            'clahe_grid_size': [8, 8],
        },
        'training': {
            'epochs': 1,
            'lr': 0.001,
            'checkpoint_dir': 'outputs/checkpoints',
            'log_dir': 'outputs/logs',
            'val_interval': 1,
            'save_interval': 1,
        },
    }
    ds = CellDataset(config, split='train', mock_mode=False)
    print(dataset_name, 'train len', len(ds), 'mock', ds.mock_mode)
    sample = ds[0]
    print('  image', sample['image'].shape, 'mask', sample['mask'].shape)
    ds_val = CellDataset(config, split='val', mock_mode=False)
    print(dataset_name, 'val len', len(ds_val), 'mock', ds_val.mock_mode)
