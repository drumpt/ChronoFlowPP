"""Native optimizer schedules for the imported irregular baselines."""
import math
import copy
from pathlib import Path
import torch


def training_contract(config, dataset):
    """Reject automatic continuation with a different model, data or policy."""
    data_cfg = copy.deepcopy(config["dataloader"].get("train_dataset", {}))
    data_cfg.get("params", {}).pop("output_dir", None)
    root = getattr(dataset, "root", None) or data_cfg.get("params", {}).get("data_root")
    files = []
    if root is not None:
        for path in sorted(Path(root).glob("*train*.npy")):
            stat = path.stat()
            files.append((path.name, stat.st_size, stat.st_mtime_ns))
    return dict(model=config.get("model"), dataset=data_cfg, data_files=files,
                policy=config["solver"]["training_policy"],
                batch_size=config["dataloader"]["batch_size"],
                accumulation=config["solver"]["gradient_accumulate_every"])


class TrainingPolicy:
    def __init__(self, model, cfg, patients, horizon=None):
        self.spec = dict(cfg['solver']['training_policy'])
        # Schedule horizon = the training budget in optimizer steps. The
        # trainer passes it (derived from max_epochs or max_steps); an explicit
        # training_policy.horizon in the config still wins.
        if horizon is None:
            horizon = cfg['solver'].get('max_steps')
        if horizon is None:
            raise ValueError("TrainingPolicy needs a horizon (pass it, or set solver.max_steps)")
        self.spec.setdefault('horizon', int(horizon))
        self.patients = patients
        self.effective = cfg['dataloader']['batch_size'] * cfg['solver']['gradient_accumulate_every']
        self.peak = float(self.spec['lr'])
        kind = self.spec['optimizer']
        cls = {'adam': torch.optim.Adam, 'adamax': torch.optim.Adamax, 'adamw': torch.optim.AdamW}[kind]
        self.optimizer = cls(model.parameters(), lr=self.peak,
                             betas=tuple(self.spec.get('betas', [.9, .999])),
                             weight_decay=self.spec.get('weight_decay', 0.))

    def before_step(self, step):
        spec = self.spec
        schedule = spec['schedule']
        if schedule == 'warmup_cosine':
            warm = int(spec['warmup_updates'])
            if step < warm:
                ratio = .05 + .95 * (step + 1) / warm
            else:
                progress = min(1., (step - warm) / max(1, spec['horizon'] - warm))
                ratio = .0125 + .9875 * .5 * (1 + math.cos(math.pi * progress))
        elif schedule == 'native_exponential':
            ratio = max(.1, .999 ** (step + 1 + spec.get('initial_schedule_updates', 0)))
        elif schedule == 'constant':
            ratio = 1.
        elif schedule == 'one_cycle':
            # PyTorch OneCycleLR defaults, stretched over the fixed update
            # budget instead of the upstream's 1000-epoch budget. Also cycle
            # Adam beta1, as the original OneCycleLR does.
            end = .1 * spec['horizon'] - 1
            if step <= end:
                fraction = step / max(1, end)
                start_lr, end_lr, start_beta, end_beta = .1, 1., .95, .85
            else:
                fraction = (step-end) / max(1, spec['horizon']-1-end)
                start_lr, end_lr, start_beta, end_beta = 1., 1e-5, .85, .95
            fraction = min(1., max(0., fraction))
            weight = (1+math.cos(math.pi*fraction))/2
            ratio = end_lr + (start_lr-end_lr)*weight
            for group in self.optimizer.param_groups:
                group['betas'] = (end_beta+(start_beta-end_beta)*weight, group['betas'][1])
        else:
            raise ValueError(schedule)
        for group in self.optimizer.param_groups:
            group['lr'] = self.peak * ratio
        epoch = ((step + 1) * self.effective + spec.get('initial_seen_samples', 0)) // self.patients
        kl = 0. if epoch <= 10 else 1. - .99 ** (epoch - 10)
        return {'kl_coef': kl} if spec.get('kl_warmup') else {}
