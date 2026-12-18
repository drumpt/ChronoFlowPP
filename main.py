import os
import inspect
import time
import torch
import argparse
import numpy as np

from data.build_dataloader import build_dataloader, build_dataloader_cond
from utils.solver import Trainer
from utils.baseline_trainer import BaselineTrainer
from utils.visualize import visualize_dataset_sample
from utils.evaluate import evaluate
from utils.logger import Logger
from utils.io_utils import load_yaml_config, seed_everything, merge_opts_to_config, instantiate_from_config
from utils.mlflow_utils import MLFLOW_AVAILABLE, end_active_mlflow_run, setup_or_resume_mlflow


def parse_args():
    parser = argparse.ArgumentParser(description='PyTorch Training Script')
    parser.add_argument('--name', type=str, default=None)

    parser.add_argument('--config_file', type=str, default=None, help='path of config file')
    parser.add_argument('--output', type=str, default='output', help='directory to save the results')
    parser.add_argument('--tensorboard', action='store_true', help='use tensorboard for logging')

    # args for random
    parser.add_argument('--cudnn_deterministic', action='store_true', default=False, help='set cudnn.deterministic True')
    parser.add_argument('--seed', type=int, default=12345, help='seed for initializing training.')
    parser.add_argument('--gpu', type=int, default=None, help='GPU id to use. If given, only the specific gpu will be used, and ddp will be disabled')

    # args for training
    parser.add_argument('--train', action='store_true', default=False, help='Train or Test.')
    parser.add_argument('--mode', type=str, default='sampling', help='Infilling or Forecasting.')
    parser.add_argument('--milestone', type=str, default='last')
    parser.add_argument('--missing_ratio', type=float, default=0., help='Ratio of Missing Values.')
    parser.add_argument('--pred_len', type=int, default=0, help='Length of Predictions.')

    # args for evaluation
    parser.add_argument('--sample', action='store_true', default=False, help='Sample or not.')
    parser.add_argument('--evaluate', action='store_true', default=False, help='Evaluate generated samples.')
    parser.add_argument('--fake_data_path', type=str, default=None, help='Path to generated npy file. If not provided, will use default path in samples directory.')
    parser.add_argument('--dataset_name', type=str, default='eicu', help='Dataset name for evaluation (eicu, Sines, Stocks, ETTh, MuJoCo, Energy, fMRI).')
    parser.add_argument('--max_eval_samples', type=int, default=5000, help='Maximum number of samples to use per metric.')
    parser.add_argument('--csv_tag', type=str, default='', help='Tag inserted into evaluation CSV filenames (e.g. "_1hour" → eicu_metrics_summary_1hour_seed0.csv). Empty string keeps default naming.')
    parser.add_argument('--set_metrics', action='store_true', default=True, help='Run canonical set-based metrics during evaluation.')
    parser.add_argument('--set_metric_max_events', type=int, default=None, help='Maximum events per sample after canonical eventization. Default: the model\'s own max_events (config model.params.max_events), so the real event set is capped exactly like the generated one; falls back to 512 if the model has none.')
    parser.add_argument('--set_metric_change_quantile', type=float, default=0.10, help='Feature-wise quantile used to derive change thresholds for canonical eventization.')
    parser.add_argument('--set_metric_change_eps', type=float, default=1e-6, help='Minimum absolute change threshold used in canonical eventization.')
    parser.add_argument('--set_metric_min_support', type=int, default=32, help='Minimum co-observed support for Set-Correlational score.')
    parser.add_argument('--set_metric_batch_size', type=int, default=64, help='Batch size used by set metrics.')
    parser.add_argument('--set_metric_encoder_dim', type=int, default=128, help='Hidden size used by set-metric encoders.')
    parser.add_argument('--set_metric_classifier_steps', type=int, default=300, help='Training steps for SDS/PFS classifiers.')
    parser.add_argument('--set_metric_classifier_epochs', type=int, default=None, help='If set, overrides --set_metric_classifier_steps with epochs * steps_per_epoch (computed from actual augmented train size at eval time).')
    parser.add_argument('--set_metric_epochs', type=int, default=100, help='Epochs over the full training split for EVERY learned evaluation metric (SDS/PFS classifiers, CPS predictor, Set-FID encoder, Discriminative, Predictive, Context-FID/TS2Vec). Replaces the old per-metric step counts.')
    parser.add_argument('--set_metric_patience_epochs', type=int, default=None, help='If set, switches early stopping to once-per-epoch val checks with patience counted in epochs (overrides the legacy step-based patience).')
    parser.add_argument('--set_metric_predictor_steps', type=int, default=300, help='Training steps for CPS predictor.')
    parser.add_argument('--set_metric_contrastive_steps', type=int, default=300, help='Training steps for SFID encoder.')
    parser.add_argument('--set_metric_max_train_samples', type=int, default=4096, help='Maximum train samples used to fit set metrics.')
    parser.add_argument('--set_metric_set_corr_kernel_bandwidth', type=float, default=0.05, help='Gaussian time-kernel bandwidth for set-native Set-Correlational metric.')
    parser.add_argument('--set_metric_coob_time_bin_size', type=int, default=1, help='Time bucket size used by CoOb set metric.')

    # args for baseline aug_evaluate
    parser.add_argument('--aug_evaluate', action='store_true', default=False, help='Run downstream augmentation evaluation.')
    parser.add_argument("--aug_evaluate_tstr", action="store_true",
                    help="Paper-faithful TSTR eval: train fresh TimesNet on synth samples, test on real.")
    parser.add_argument('--aug_method', type=str, default='append', help='Augmentation method: none | append | oversample | synthetic_only | minority_only | soft_distill.')
    parser.add_argument('--aug_fake_data_path', type=str, default=None, help='Path to generated set_norm samples.')
    parser.add_argument('--aug_labels_path', type=str, default=None, help='Path to generated labels.')
    parser.add_argument('--aug_soft_labels_path', type=str, default=None, help='(soft_distill only) Path to ensemble soft labels (n,2) .npy.')
    parser.add_argument('--aug_aleatoric_path', type=str, default=None, help='(soft_distill only) Path to per-sample aleatoric uncertainty (n,) .npy.')
    parser.add_argument('--aug_soft_alpha', type=float, default=0.0, help='(soft_distill only) Hard-label fraction on fake; 0=pure soft, 1=pure hard.')
    parser.add_argument('--aug_final_n_models', type=int, default=1, help='Final classifier ensemble size; 1=single model, >1=train K models and average probs on test.')
    parser.add_argument('--aug_distill_lambda', type=float, default=0.0, help='(soft_distill only) Hinton-style auxiliary KL weight; 0=pure replace, >0=hard CE + lambda*KL(soft).')
    parser.add_argument('--aug_distill_temperature', type=float, default=2.0, help='(soft_distill only) Temperature T for KL distillation; only used when --aug_distill_lambda>0.')
    parser.add_argument('--aug_weight_mode', type=str, default='aleatoric', help='(soft_distill only) Per-fake-sample loss weight: aleatoric | epistemic | both.')
    parser.add_argument('--aug_pretrained_ensemble_dir', type=str, default=None, help='(full_distill only) Path to pretrained teacher ensemble checkpoints dir.')
    parser.add_argument('--aug_use_ema', action='store_true', default=False, help='Use exponential moving average of weights during training; load EMA weights at end (single-model deployment with weight-space ensembling).')
    parser.add_argument('--aug_ema_decay', type=float, default=0.999, help='EMA decay rate (0.99~0.9999); higher = slower update.')
    parser.add_argument('--aug_latent_mixup_lambda', type=float, default=0.0, help='Auxiliary loss weight for latent-space real_pos x synth_pos mixup; 0=off.')
    parser.add_argument('--aug_latent_mixup_alpha', type=float, default=0.4, help='Beta(α,α) for mixup ratio; lower = more peaked at extremes.')
    parser.add_argument('--aug_latent_mixup_pair_mode', type=str, default='pos_pos', choices=['pos_pos', 'any_any', 'same_class'], help="Latent mixup pairing: 'pos_pos' (real_pos x synth_pos, hard=1), 'any_any' (random real x random synth, soft target), or 'same_class' (per-pair Bernoulli(0.5) class choice; real_c x synth_c, hard=c).")
    parser.add_argument('--aug_class_balanced_sampler', action='store_true', default=False, help='Use inverse-class-frequency batch sampling for downstream classifier training.')
    parser.add_argument('--aug_curriculum_synth_decay', action='store_true', default=False, help='Linearly decay synth sample weight from 1 to 0 over first half of training.')

    # args for sampler & FKS guidance
    parser.add_argument('--sampler_type', type=str, default='deterministic', help='Sampler type: deterministic | edm_stochastic | ldm_ancestral')
    parser.add_argument('--stochastic_scale', type=float, default=0.0, help='Scale of stochastic noise injection')
    parser.add_argument('--fks_ensemble_dir', type=str, default=None, help='Directory containing deep ensemble for FKS guidance')
    parser.add_argument('--fks_lmbda', type=float, default=10.0, help='Lambda parameter for FKS guidance weights')
    parser.add_argument('--fks_num_particles', type=int, default=1, help='Number of particles for FKS resampling')
    parser.add_argument('--fks_resample_freq', type=int, default=1, help='Frequency of FKS resampling steps')

    # args for SyntheticData aug_evaluate (He et al., ICLR 2023 adaptation)
    parser.add_argument('--synthetic_data_evaluate', action='store_true', default=False,
                        help='Run SyntheticData augmentation evaluation (soft label + optional ts2ts).')
    parser.add_argument('--synthetic_data_mode', type=str, default='fsl', choices=['zsl', 'fsl'],
                        help='SyntheticData mode: zsl (syn only) | fsl (real few-shot + syn).')
    parser.add_argument('--use_ts2ts', action='store_true', default=False,
                        help='Generate ts2ts variants from real training data via SDEdit on the generative model.')
    parser.add_argument('--ts2ts_t_start', type=float, default=0.8,
                        help='SDEdit noise level for ts2ts (0=pure noise, 1=pure real). '
                             'Maps to 1 - refer_img_iters/steps in the original paper.')
    parser.add_argument('--ts2ts_n_variants', type=int, default=5,
                        help='Number of ts2ts synthetic variants per real training sample.')
    parser.add_argument('--ts2ts_steps', type=int, default=20,
                        help='ValueFlow ODE steps for ts2ts generation.')
    parser.add_argument('--syn_sl', type=float, default=0.5,
                        help='Soft label weight for SyntheticData training (0=hard CE, 1=KL only).')
    parser.add_argument('--syn_sl_T', type=float, default=2.0,
                        help='KD temperature for SyntheticData soft labels.')
    parser.add_argument('--syn_loss_weight_real', type=float, default=1.0,
                        help='FSL real-batch loss scale for SyntheticData.')
    parser.add_argument('--syn_loss_weight_syn', type=float, default=1.0,
                        help='FSL synthetic-batch loss scale for SyntheticData.')

    # args for BSGAL (gradient-based active selection of synthetic data)
    parser.add_argument('--bsgal', action='store_true', default=False, help='Run BSGAL active selection training.')
    parser.add_argument('--bsgal_fake_data_path', type=str, default=None, help='Path to pre-generated synthetic 1min grid (.npy).')
    parser.add_argument('--bsgal_labels_path', type=str, default=None, help='Path to synthetic labels (.npy).')
    parser.add_argument('--bsgal_epochs', type=int, default=50, help='Number of BSGAL training epochs (ignored if --bsgal_total_steps is set).')
    parser.add_argument('--bsgal_total_steps', type=int, default=300, help='Total training steps (overrides --bsgal_epochs). Use to match baseline step count.')
    parser.add_argument('--bsgal_batch_size', type=int, default=64, help='Batch size for BSGAL (semantics depend on --bsgal_batch_mode).')
    parser.add_argument('--bsgal_lr', type=float, default=1e-3, help='Learning rate for BSGAL downstream classifier.')
    parser.add_argument('--bsgal_weight_decay', type=float, default=1e-4, help='Weight decay for BSGAL downstream classifier.')
    parser.add_argument('--bsgal_syn_batch_size', type=int, default=32, help='Synthetic data batch size (used only in over_batch mode).')
    parser.add_argument('--bsgal_batch_mode', type=str, default='over_batch',
                        choices=['over_batch', 'under_batch', 'same_ratio'],
                        help='Batch composition mode: '
                             'over_batch = real(bs) + syn(syn_bs), accept total=bs+syn_bs; '
                             'under_batch = real(bs-syn_bs) + syn(syn_bs), accept total=bs; '
                             'same_ratio = real+syn=bs, split auto by pool ratio.')
    parser.add_argument('--bsgal_grad_momentum', type=float, default=0.1, help='Momentum for BSGAL gradient cache EMA.')
    parser.add_argument('--bsgal_grad_norm', type=bool, default=True, help='L2-normalize gradients for cosine sim.')
    parser.add_argument('--bsgal_val_grad_interval', type=int, default=1, help='Steps between validation gradient cache updates.')

    # args for modify config
    parser.add_argument('--opts', help='Modify config options using the command-line', default=None, nargs=argparse.REMAINDER)
    parser.add_argument('--vis', action='store_true', default=False, help='Visualize or not.')
    parser.add_argument('--num_vis_samples', type=int, default=100, help='Number of samples to visualize.')

    args = parser.parse_args()
    args.save_dir = os.path.join(args.output, f'{args.name}')

    return args


def _flatten_params(obj, prefix=""):
    """Flatten nested dict into (key, value) pairs. Keys become 'a.b.c'."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else k
            yield from _flatten_params(v, key)
    else:
        yield prefix, obj


def log_all_parameters(logger, config, args):
    """Log all config and args to file and console (key: value, run.py style)."""
    frame = inspect.currentframe().f_back
    caller_file = os.path.basename(frame.f_code.co_filename)
    caller_line = frame.f_lineno
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    logger.log_info(f"{ts} --- Parameters ({caller_file}:{caller_line}) ---")
    for key, val in _flatten_params(config):
        logger.log_info(f"{key:42}: {val}")
    for key, val in sorted(vars(args).items()):
        logger.log_info(f"args.{key:38}: {val}")
    logger.log_info("---")


def _resolve_generated(sample_dir, name, seed, stem):
    """Sample files are written with a _seed tag; fall back to the untagged name."""
    tagged = os.path.join(sample_dir, f"generated_{name}_seed{int(seed)}{stem}.npy")
    return tagged if os.path.exists(tagged) else os.path.join(
        sample_dir, f"generated_{name}{stem}.npy")


def main():
    args = parse_args()
    # Important: CUDA determinism settings (e.g. CUBLAS_WORKSPACE_CONFIG)
    # must be applied before CUDA initializes.
    # if args.evaluate:
    #     seed_everything(args.seed)
    use_cuda = args.gpu is not None and args.gpu >= 0 and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.set_device(args.gpu)
    config = load_yaml_config(args.config_file)
    config = merge_opts_to_config(config, args.opts)

    # Cap the *real* event set at the same length as the generated one. The
    # generated set is bounded by the model's max_events and is never
    # truncated at evaluation time (utils/evaluate._set_array_to_metric_dict),
    # while the real set is truncated to this value -- a fixed 512 here let
    # the set classifiers separate real from fake on event count alone on
    # MIMIC-III (p99 = 806 events) and MIMIC-IV (p99 = 732).
    if args.set_metric_max_events is None:
        args.set_metric_max_events = int(
            config.get('model', {}).get('params', {}).get('max_events', 512)
        )

    # If --name was not given on the CLI, fall back to baseline.name in config.
    if args.name is None:
        args.name = config.get('baseline', {}).get('name')
    if args.name is None:
        raise ValueError("Experiment name is required: pass --name or set baseline.name in the config.")
    args.save_dir = os.path.join(args.output, args.name)

    # If the baseline config specifies a pretrained_name, symlink its checkpoint
    # directory so the Trainer can load the pretrained model from the new exp dir.
    pretrained_name = config.get('baseline', {}).get('pretrained_name')
    if pretrained_name:
        ckpt_link = os.path.join(args.save_dir, 'checkpoints')
        pretrained_ckpt = os.path.abspath(
            os.path.join(args.output, pretrained_name, 'checkpoints')
        )
        if not os.path.exists(ckpt_link) and os.path.isdir(pretrained_ckpt):
            os.makedirs(args.save_dir, exist_ok=True)
            os.symlink(pretrained_ckpt, ckpt_link)

    os.environ.setdefault("FLOWMATCHING_MLFLOW_SAVE_DIR", args.save_dir)
    os.environ.setdefault("FLOWMATCHING_MLFLOW_RUN_NAME", args.name or "flowmatching")
    if config.get("mlflow", {}).get("tracking_uri"):
        os.environ.setdefault(
            "FLOWMATCHING_MLFLOW_TRACKING_URI",
            str(config["mlflow"]["tracking_uri"]),
        )
    if config.get("mlflow", {}).get("experiment_name"):
        os.environ.setdefault(
            "FLOWMATCHING_MLFLOW_EXPERIMENT_NAME",
            str(config["mlflow"]["experiment_name"]),
        )
    mode_parts = []
    if args.train:
        mode_parts.append("train")
    if args.sample:
        mode_parts.append("sample")
    if args.evaluate:
        mode_parts.append("evaluate")
    os.environ["FLOWMATCHING_MLFLOW_MODE"] = "+".join(mode_parts) if mode_parts else "idle"

    logger = Logger(args)
    logger.save_config(config)
    log_all_parameters(logger, config, args)

    # MLflow login disabled.
    # if MLFLOW_AVAILABLE:
    #     setup_or_resume_mlflow(
    #         run_name=args.name or "flowmatching",
    #         tags={
    #             "entrypoint": "main.py",
    #             "config_file": args.config_file,
    #             "dataset_name": args.dataset_name,
    #         },
    #         params={
    #             "seed": args.seed,
    #             "gpu": args.gpu,
    #             "save_dir": args.save_dir,
    #             "config_file": args.config_file,
    #         },
    #     )

    try:
        # Seed BEFORE any RNG-consuming construction (dataset sampler, model
        # parameter init via kaiming_uniform_ etc.). Calling seed_everything
        # later only re-seeds for the train/sample loop and leaves model init
        # at the mercy of torch's import-time entropy seed, which differs across
        # processes and can drift across PyTorch / driver versions.
        seed_everything(args.seed)

        dataloader_info = build_dataloader(config, args)
        device = torch.device(f"cuda:{args.gpu}" if use_cuda else "cpu")
        model = instantiate_from_config(config['model']).to(device)

        model_type = config.get('model', {}).get('type', 'ours')
        if model_type == 'baseline':
            trainer = BaselineTrainer(config=config, args=args, model=model, dataloader=dataloader_info, logger=logger)
        elif model_type == 'irregular' and 'training_policy' in config['solver']:
            # Only the imported baselines with a native optimizer policy use the
            # irregular trainer; our own models always go through main's Trainer,
            # sampler and evaluation so every model is scored the same way.
            from utils.irregular_trainer import IrregularTrainer
            trainer = IrregularTrainer(config=config, args=args, model=model, dataloader=dataloader_info, logger=logger)
        else:
            trainer = Trainer(config=config, args=args, model=model, dataloader=dataloader_info, logger=logger)

        generator_loaded = False

        def _pretrained_generator_model():
            nonlocal generator_loaded
            if not hasattr(trainer, "load"):
                return model
            if not generator_loaded:
                trainer.load(args.milestone)
                generator_loaded = True
            ema = getattr(trainer, "ema", None)
            return getattr(ema, "ema_model", model)

        if args.train:
            seed_everything(args.seed)
            trainer.train()
        if args.sample:
            seed_everything(args.seed)
            trainer.sample(milestone=args.milestone)
        native_irregular = model_type == 'irregular' and 'training_policy' in config['solver']
        if args.evaluate and native_irregular:
            seed_everything(args.seed)
            trainer.evaluate()
        if args.evaluate and not native_irregular:
            # Evaluation metrics often include small training loops and random sampling.
            # Use deterministic settings to make results as reproducible as possible.
            seed_everything(args.seed)
            if args.fake_data_path is not None:
                fake_data_path = args.fake_data_path
            else:
                suffix = config.get('evaluation', {}).get('fake_file', 'default')
                seed_tag = f"_seed{int(args.seed)}"
                # Try seed-tagged path first; fall back to legacy seed-less name.
                def _resolve_sample(stem):
                    sample_dir = os.path.join(args.save_dir, 'samples')
                    candidate = os.path.join(sample_dir, f'generated_{args.name}{seed_tag}{stem}.npy')
                    legacy = os.path.join(sample_dir, f'generated_{args.name}{stem}.npy')
                    return candidate if os.path.exists(candidate) else legacy
                if suffix == '1min':
                    fake_data_path = _resolve_sample('_1min')
                elif suffix == '1hour':
                    fake_data_path = _resolve_sample('_1hour')
                else:
                    fake_data_path = _resolve_sample('')
            evaluate(
                config=config,
                fake_data_path=fake_data_path,
                save_dir=args.save_dir,
                dataset_name=args.dataset_name,
                max_eval_samples=args.max_eval_samples,
                visualize=args.vis,
                num_vis_samples=args.num_vis_samples,
                gpu=args.gpu if args.gpu is not None else 0,
                seed=args.seed,
                set_metrics=args.set_metrics,
                csv_tag=args.csv_tag,
                metric_epochs=args.set_metric_epochs,
                set_metric_options={
                    "max_events": args.set_metric_max_events,
                    "change_quantile": args.set_metric_change_quantile,
                    "change_eps": args.set_metric_change_eps,
                    "min_support": args.set_metric_min_support,
                    "batch_size": args.set_metric_batch_size,
                    "encoder_dim": args.set_metric_encoder_dim,
                    "classifier_steps": args.set_metric_classifier_steps,
                    "classifier_epochs": args.set_metric_classifier_epochs,
                    "predictor_steps": args.set_metric_predictor_steps,
                    "contrastive_steps": args.set_metric_contrastive_steps,
                    "max_train_samples": args.set_metric_max_train_samples,
                    "set_corr_kernel_bandwidth": args.set_metric_set_corr_kernel_bandwidth,
                    "coob_time_bin_size": args.set_metric_coob_time_bin_size,
                },
            )
        if args.aug_evaluate:
            from aug_methods.eval import aug_evaluate
            seed_everything(args.seed)
            aug_evaluate(
                config=config,
                args=args,
                save_dir=args.save_dir,
                aug_method=args.aug_method,
                fake_data_path=args.aug_fake_data_path,
                labels_path=args.aug_labels_path,
                soft_labels_path=args.aug_soft_labels_path,
                aleatoric_path=args.aug_aleatoric_path,
                soft_alpha=args.aug_soft_alpha,
                final_n_models=args.aug_final_n_models,
                distill_lambda=args.aug_distill_lambda,
                distill_temperature=args.aug_distill_temperature,
                weight_mode=args.aug_weight_mode,
                pretrained_ensemble_dir=args.aug_pretrained_ensemble_dir,
                use_ema=args.aug_use_ema,
                ema_decay=args.aug_ema_decay,
                latent_mixup_lambda=args.aug_latent_mixup_lambda,
                latent_mixup_alpha=args.aug_latent_mixup_alpha,
                latent_mixup_pair_mode=args.aug_latent_mixup_pair_mode,
                curriculum_synth_decay=args.aug_curriculum_synth_decay,
                seed=args.seed,
                gpu=args.gpu if args.gpu is not None else 0,
                set_metric_options={
                    "max_events": args.set_metric_max_events,
                    "change_quantile": args.set_metric_change_quantile,
                    "change_eps": args.set_metric_change_eps,
                    "batch_size": args.set_metric_batch_size,
                    "encoder_dim": args.set_metric_encoder_dim,
                    "classifier_steps": args.set_metric_classifier_steps,
                    "classifier_epochs": args.set_metric_classifier_epochs,
                    "patience_epochs": args.set_metric_patience_epochs,
                    "class_balanced_sampler": args.aug_class_balanced_sampler,
                    "set_corr_kernel_bandwidth": args.set_metric_set_corr_kernel_bandwidth,
                    "coob_time_bin_size": args.set_metric_coob_time_bin_size,
                },
            )
        if args.aug_evaluate_tstr:
            from aug_methods.eval_tstr import aug_evaluate_tstr
            sample_dir = os.path.join(args.save_dir, "samples")
            fake_grid = np.load(_resolve_generated(sample_dir, args.name, args.seed, "_1min"))
            fake_labels = np.load(_resolve_generated(sample_dir, args.name, args.seed, "_labels"))
            # Re-use the same train/test datasets the main pipeline configures
            train_ds = instantiate_from_config({
                "target": config["dataloader"]["train_dataset"]["target"],
                "params": {**config["dataloader"]["train_dataset"]["params"], "output_dir": args.save_dir},
            })
            test_ds = instantiate_from_config({
                "target": config["dataloader"]["test_dataset"]["target"],
                "params": {**config["dataloader"]["test_dataset"]["params"], "output_dir": args.save_dir},
            })
            out_csv = os.path.join(args.save_dir, "aug_eval_tstr_results.csv")
            row = aug_evaluate_tstr(
                fake_grid=fake_grid,
                fake_labels=fake_labels,
                train_ds=train_ds,
                test_ds=test_ds,
                output_csv=out_csv,
                device=f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu",
            )
            print(f"[aug_eval_tstr] RESULT  auroc={row['auroc']:.4f} auprc={row['auprc']:.4f}")
            return
        if args.synthetic_data_evaluate:
            from aug_methods.SyntheticData.pipeline import aug_evaluate_synthetic_data
            seed_everything(args.seed)
            aug_evaluate_synthetic_data(
                config=config,
                args=args,
                save_dir=args.save_dir,
                mode=args.synthetic_data_mode,
                generative_model=_pretrained_generator_model() if args.use_ts2ts else None,
                use_ts2ts=args.use_ts2ts,
                t_start=args.ts2ts_t_start,
                n_variants=args.ts2ts_n_variants,
                ts2ts_steps=args.ts2ts_steps,
                fake_data_path=args.aug_fake_data_path,
                labels_path=args.aug_labels_path,
                sl=args.syn_sl,
                sl_T=args.syn_sl_T,
                loss_weight_real=args.syn_loss_weight_real,
                loss_weight_syn=args.syn_loss_weight_syn,
                seed=args.seed,
                gpu=args.gpu if args.gpu is not None else 0,
                set_metric_options={
                    "max_events": args.set_metric_max_events,
                    "change_quantile": args.set_metric_change_quantile,
                    "change_eps": args.set_metric_change_eps,
                    "batch_size": args.set_metric_batch_size,
                    "encoder_dim": args.set_metric_encoder_dim,
                    "classifier_steps": args.set_metric_classifier_steps,
                },
            )
        if args.bsgal:
            from utils.bsgal_trainer import run_bsgal
            seed_everything(args.seed)
            sample_dir = os.path.join(args.save_dir, "samples")
            fake_path = args.bsgal_fake_data_path or _resolve_generated(
                sample_dir, args.name, args.seed, "_1min")
            labels_path = args.bsgal_labels_path or _resolve_generated(
                sample_dir, args.name, args.seed, "_labels")
            run_bsgal(
                config=config,
                args=args,
                save_dir=args.save_dir,
                fake_data_path=fake_path,
                labels_path=labels_path,
                seed=args.seed,
                gpu=args.gpu if args.gpu is not None else 0,
            )
            return
        # Config-driven baseline dispatch.
        # When --config_file points to a config/baselines/*.yaml file, the
        # 'baseline' section drives the evaluation instead of CLI flags.
        baseline_cfg = config.get('baseline', {})
        baseline_type = baseline_cfg.get('type')
        if baseline_type:
            # Apply config values to args so evaluation functions see them.
            for key, val in baseline_cfg.items():
                if key != 'type' and hasattr(args, key):
                    setattr(args, key, val)
            seed_everything(args.seed)

            if baseline_type == 'syntheticdata':
                from aug_methods.SyntheticData.pipeline import aug_evaluate_synthetic_data
                sd_fake_path   = args.aug_fake_data_path
                sd_labels_path = args.aug_labels_path
                if sd_fake_path is None:
                    _sd_sample_dir = os.path.join(args.save_dir, "samples")
                    _sd_seed_tag   = f"_seed{int(args.seed)}"
                    def _resolve_sd(stem):
                        tagged = os.path.join(_sd_sample_dir, f"generated_{args.name}{_sd_seed_tag}{stem}.npy")
                        legacy = os.path.join(_sd_sample_dir, f"generated_{args.name}{stem}.npy")
                        return tagged if os.path.exists(tagged) else legacy
                    sd_fake_path   = _resolve_sd("_set_norm")
                    sd_labels_path = _resolve_sd("_labels")
                    if not os.path.exists(sd_fake_path) and not args.use_ts2ts:
                        seed_everything(args.seed)
                        trainer.sample(milestone=args.milestone)
                        sd_fake_path   = _resolve_sd("_set_norm")
                        sd_labels_path = _resolve_sd("_labels")
                aug_evaluate_synthetic_data(
                    config=config,
                    args=args,
                    save_dir=args.save_dir,
                    mode=args.synthetic_data_mode,
                    generative_model=_pretrained_generator_model() if args.use_ts2ts else None,
                    use_ts2ts=args.use_ts2ts,
                    t_start=args.ts2ts_t_start,
                    n_variants=args.ts2ts_n_variants,
                    ts2ts_steps=args.ts2ts_steps,
                    fake_data_path=sd_fake_path,
                    labels_path=sd_labels_path,
                    sl=args.syn_sl,
                    sl_T=args.syn_sl_T,
                    loss_weight_real=args.syn_loss_weight_real,
                    loss_weight_syn=args.syn_loss_weight_syn,
                    seed=args.seed,
                    gpu=args.gpu if args.gpu is not None else 0,
                    set_metric_options={
                        "max_events": args.set_metric_max_events,
                        "change_quantile": args.set_metric_change_quantile,
                        "change_eps": args.set_metric_change_eps,
                        "batch_size": args.set_metric_batch_size,
                        "encoder_dim": args.set_metric_encoder_dim,
                        "classifier_steps": args.set_metric_classifier_steps,
                    },
                )

            elif baseline_type == 'bsgal':
                from utils.bsgal_trainer import run_bsgal
                sample_dir = os.path.join(args.save_dir, "samples")
                seed_tag = f"_seed{int(args.seed)}"

                def _resolve(stem):
                    tagged = os.path.join(sample_dir, f"generated_{args.name}{seed_tag}{stem}.npy")
                    legacy = os.path.join(sample_dir, f"generated_{args.name}{stem}.npy")
                    return tagged if os.path.exists(tagged) else legacy

                fake_path = _resolve("_1min")
                labels_path = _resolve("_labels")
                if not os.path.exists(fake_path):
                    seed_everything(args.seed)
                    trainer.sample(milestone=args.milestone)
                    fake_path = _resolve("_1min")
                    labels_path = _resolve("_labels")
                run_bsgal(
                    config=config,
                    args=args,
                    save_dir=args.save_dir,
                    fake_data_path=fake_path,
                    labels_path=labels_path,
                    seed=args.seed,
                    gpu=args.gpu if args.gpu is not None else 0,
                )

    finally:
        if logger is not None:
            logger.close()
        # end_active_mlflow_run()  # MLflow disabled


if __name__ == '__main__':
    main()
