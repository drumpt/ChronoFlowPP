from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from utils.native_training import TrainingPolicy
from utils.irregular_trainer import IrregularTrainer
from utils.solver import Trainer


def config(weights="raw"):
    return {
        "model": {"target": "test.LinearLoss"},
        "solver": {"max_steps": 2, "gradient_accumulate_every": 1,
                   "checkpoint": {"interval_steps": 10},
                   "training_policy": {"optimizer": "adam", "lr": .001,
                       "betas": [.9, .999], "schedule": "constant",
                       "weights": weights, "clip_grad_norm": None}},
        "dataloader": {"batch_size": 2},
    }


class LinearLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.))

    def forward(self, x, **kwargs):
        return (x * self.weight).square().mean()


def trainer(tmp_path, cfg):
    dataset = TensorDataset(torch.ones(4, 1), torch.ones(4, 1, dtype=torch.bool))
    dataset.return_mask = True
    args = SimpleNamespace(save_dir=str(tmp_path), name="policy")
    return IrregularTrainer(cfg, args, LinearLoss(),
                   {"dataset": dataset, "dataloader": DataLoader(dataset, batch_size=2)})


@pytest.mark.parametrize("weights", ["raw", "ema"])
def test_final_checkpoint_resume_and_policy_guard(tmp_path, weights):
    cfg = config(weights)
    first = trainer(tmp_path, cfg)
    first.train()
    assert (tmp_path / "checkpoints/checkpoint-last.pt").exists()
    second = trainer(tmp_path, deepcopy(cfg))
    second.load("last")
    assert second.step == 2
    torch.testing.assert_close(first.model.weight, second.model.weight)
    assert (second.ema is not None) == (weights == "ema")
    torch.testing.assert_close(first.opt.state[first.model.weight]["exp_avg"],
                               second.opt.state[second.model.weight]["exp_avg"])
    changed = deepcopy(cfg)
    changed["solver"]["training_policy"]["lr"] *= 2
    with pytest.raises(ValueError, match="training policy differs"):
        trainer(tmp_path, changed).load("last")


def test_native_kl_warmup_uses_effective_patient_exposure():
    cfg = config()
    cfg["solver"]["gradient_accumulate_every"] = 4
    cfg["solver"]["training_policy"].update(
        optimizer="adamax", schedule="native_exponential", kl_warmup=True)
    policy = TrainingPolicy(LinearLoss(), cfg, patients=8)
    assert policy.before_step(9)["kl_coef"] == 0
    assert policy.before_step(10)["kl_coef"] == pytest.approx(.01)
    assert policy.optimizer.param_groups[0]["lr"] == pytest.approx(.001 * .999 ** 11)


def test_flextpp_cycle_matches_pytorch_schedule():
    cfg = config()
    spec = cfg["solver"]["training_policy"]
    spec.update(optimizer="adamw", schedule="one_cycle", horizon=100, lr=.01)
    policy = TrainingPolicy(LinearLoss(), cfg, patients=20)
    reference = torch.optim.AdamW(LinearLoss().parameters(), lr=.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        reference, max_lr=.01, total_steps=100, pct_start=.1,
        div_factor=10, final_div_factor=10000)
    for step in range(100):
        policy.before_step(step)
        assert policy.optimizer.param_groups[0]["lr"] == pytest.approx(reference.param_groups[0]["lr"])
        assert policy.optimizer.param_groups[0]["betas"][0] == pytest.approx(reference.param_groups[0]["betas"][0])
        reference.step()
        schedule.step()


def canonical_config():
    cfg = config()
    cfg["solver"].pop("training_policy")
    cfg["solver"].update(
        base_lr=.001, gradient_accumulate_every=2,
        ema={"decay": .995, "update_interval": 10},
        scheduler={"target": "utils.lr_sch.ReduceLROnPlateauWithWarmup",
                   "params": {"factor": .5, "patience": 500, "min_lr": 1e-5,
                              "threshold": .1, "threshold_mode": "rel",
                              "warmup_lr": .001, "warmup": 100, "verbose": False}})
    cfg["solver"]["checkpoint"]["interval_steps"] = 1
    cfg["dataloader"].update(batch_size=3, shuffle=True, num_workers=0,
                            pin_memory=False, train_dataset={"target": "recording.Dataset", "params": {}})
    return cfg


class RecordingLoss(LinearLoss):
    def __init__(self):
        super().__init__()
        self.batches = []

    def forward(self, x, obs_mask=None, **kwargs):
        self.batches.append((x.detach().cpu().clone(), obs_mask.detach().cpu().clone()))
        return super().forward(x, **kwargs)


@pytest.mark.parametrize("native", [False, True])
def test_supplied_main_loader_batches_and_accumulation_are_preserved(tmp_path, monkeypatch, native):
    from data.build_dataloader import build_dataloader
    import data.build_dataloader as build_module

    data = TensorDataset(torch.arange(7).float()[:, None], torch.ones(7, 1, dtype=torch.bool))
    data.return_mask = True
    data.obs_mask = data.tensors[1].numpy()   # solver only pops a mask when the dataset actually has one
    monkeypatch.setattr(build_module, "instantiate_from_config", lambda cfg: data)
    reference_cfg = canonical_config()
    imported_cfg = deepcopy(reference_cfg)
    if native:
        imported_cfg["solver"]["training_policy"] = deepcopy(config()["solver"]["training_policy"])
    models, trainers = [], []
    for i, (cls, cfg) in enumerate(((Trainer, reference_cfg), (IrregularTrainer, imported_cfg))):
        args = SimpleNamespace(save_dir=str(tmp_path / str(i)), name="preserve_batches")
        loader_info = build_dataloader(cfg, args)
        model = RecordingLoss()
        instance = cls(cfg, args, model, loader_info)
        assert instance.dataloader is loader_info["dataloader"]
        assert instance.dataloader.batch_size == 3
        assert instance.dataloader.drop_last is False
        torch.manual_seed(54)
        instance.train()
        models.append(model)
        trainers.append(instance)
    assert [len(x) for x, _ in models[0].batches] == [3, 3, 1, 3]
    for first, second in zip(models[0].batches, models[1].batches):
        torch.testing.assert_close(first[0], second[0], rtol=0, atol=0)
        assert torch.equal(first[1], second[1])
    if not native:
        assert trainers[1].native_policy is False
        torch.testing.assert_close(models[0].weight, models[1].weight, rtol=0, atol=0)
        assert trainers[0].opt.param_groups[0]["lr"] == trainers[1].opt.param_groups[0]["lr"]
        for name, value in trainers[0].ema.state_dict().items():
            torch.testing.assert_close(value, trainers[1].ema.state_dict()[name], rtol=0, atol=0)
