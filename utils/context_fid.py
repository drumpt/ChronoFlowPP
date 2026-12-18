import scipy
import numpy as np
import torch

from models.ts2vec.ts2vec import TS2Vec


def calculate_fid(act1, act2):
    # calculate mean and covariance statistics
    mu1, sigma1 = act1.mean(axis=0), np.cov(act1, rowvar=False)
    mu2, sigma2 = act2.mean(axis=0), np.cov(act2, rowvar=False)
    # calculate sum squared difference between means
    ssdiff = np.sum((mu1 - mu2)**2.0)
    # calculate sqrt of product between cov
    covmean = scipy.linalg.sqrtm(sigma1.dot(sigma2))
    # check and correct imaginary numbers from sqrt
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    # calculate score
    fid = ssdiff + np.trace(sigma1 + sigma2 - 2.0 * covmean)
    return fid


def Context_FID(
    ori_data,
    generated_data,
    device=0,
    n_iters=None,
    max_train_length=3000,
    n_epochs=None,
):
    # TS2Vec expects a device string/torch.device; don't hard-code "cuda:0".
    if isinstance(device, str):
        device_str = device
    elif isinstance(device, torch.device):
        device_str = str(device)
    else:
        # Assume CUDA index (int-like)
        device_str = f"cuda:{device}" if torch.cuda.is_available() else "cpu"

    model = TS2Vec(
        input_dims=ori_data.shape[-1],
        device=device_str,
        batch_size=8,
        lr=0.001,
        output_dims=320,
        max_train_length=max_train_length,
    )
    model.fit(ori_data, n_epochs=n_epochs, n_iters=n_iters, verbose=False)
    ori_represenation = model.encode(ori_data, encoding_window='full_series')
    gen_represenation = model.encode(generated_data, encoding_window='full_series')
    results = calculate_fid(ori_represenation, gen_represenation)
    return results