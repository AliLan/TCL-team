import os
import sys
import time
from datetime import date
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from taa.dataset.DAD import create_dad_loader
from taa.dataset.DAD_hdf5 import create_dad_loader_hdf5
import numpy as np
from tqdm import tqdm
from typing import Dict, Any
from taa.util.logger import ExpLogger
from taa.util.metrics import TAAMetrics
from taa.util.visualization import visualize_patch_attention
from taa.model.taa_yolov10 import YOLOv10TAADetectionModel, TAATemporal, AdaLEA
from taa.configs.config import Config
import cv2

def _finite_risk(predictions: Dict[str, Any]) -> bool:
    return all(torch.isfinite(score).all() for score in predictions['risk_score'])


def _finite_grads(optimizer: optim.Optimizer) -> bool:
    for group in optimizer.param_groups:
        for param in group['params']:
            if param.grad is not None and not torch.isfinite(param.grad).all():
                return False
    return True


def train_epoch(
    model: nn.Module,
    train_loader: Any,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int,
    logger: ExpLogger,
) -> Dict[str, Any]:
    """한 epoch 학습 (전체 프레임 입력)"""
    model.train()
    if hasattr(criterion, 'reset_epoch_stats'):
        criterion.reset_epoch_stats()
    total_losses = {'ce_loss': 0., 'temporal_loss': 0., 'attn_loss': 0., 'total_loss': 0.}
    risk_nonfinite = 0
    grad_nonfinite = 0
    skipped = 0
    seen = 0
    sa_entropy_sum, sa_entropy_n = 0.0, 0

    progress = tqdm(train_loader, desc=f'Epoch {epoch}', mininterval=30)

    for batch_idx, batch in enumerate(progress):
        frames = batch['frames'].to(device)  # (B, T, C, H, W)
        predictions = model(frames)

        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(device)

        losses = criterion(predictions, batch)
        seen += 1
        sa = getattr(model, 'obj_self_attn', None)
        if sa is not None and sa.last_entropy is not None:
            sa_entropy_sum += sa.last_entropy
            sa_entropy_n += 1
        risk_ok = _finite_risk(predictions)
        loss_ok = all(torch.isfinite(value) for value in losses.values())
        if not risk_ok:
            risk_nonfinite += 1
        if not (risk_ok and loss_ok):
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            print(f"nonfinite train batch {batch_idx}", flush=True)
            continue

        optimizer.zero_grad()
        losses['total_loss'].backward()
        if not _finite_grads(optimizer):
            grad_nonfinite += 1
            skipped += 1
            optimizer.zero_grad(set_to_none=True)
            print(f"nonfinite grad batch {batch_idx}", flush=True)
            continue
        optimizer.step()

        for k, v in losses.items():
            total_losses[k] += v.item()

        finished = batch_idx + 1 - skipped
        current_avg_losses = {
            k: v / finished for k, v in total_losses.items()
        } if finished else total_losses
        progress.set_postfix({
            **{f"batch_{k}": f"{v.item():.4f}" for k, v in losses.items()},
            **{f"avg_{k}": f"{v:.4f}" for k, v in current_avg_losses.items()}
        })

        lr = optimizer.param_groups[0]['lr']
        logger.log_train_step(epoch, batch_idx, {k: v.item() for k, v in losses.items()}, lr)

    finished = max(seen - skipped, 1)
    for k in total_losses:
        total_losses[k] /= finished

    logger.log_epoch_end(epoch)
    stats = dict(getattr(criterion, 'epoch_stats', {}))
    stats.update({
        'risk_nonfinite': risk_nonfinite,
        'grad_nonfinite': grad_nonfinite,
        'skipped': skipped,
        'steps': seen,
    })
    if sa_entropy_n:
        # Track B: mean entropy of the object self-attention (last frame of each step);
        # log(N) would mean uniform attention.
        stats['obj_self_attn_entropy'] = round(sa_entropy_sum / sa_entropy_n, 4)
    return total_losses, stats

@torch.no_grad()
def validate(
    model: nn.Module,
    val_loader: Any,
    criterion: nn.Module,
    metrics_calculator: TAAMetrics,
    device: torch.device,
    epoch: int,
) -> Dict[str, float]:
    """검증 수행 (전체 프레임 입력)"""
    model.eval()
    if hasattr(criterion, 'reset_epoch_stats'):
        criterion.reset_epoch_stats()
    total_losses = {'ce_loss': 0., 'temporal_loss': 0., 'attn_loss': 0., 'total_loss': 0.}
    risk_nonfinite = 0
    seen = 0

    all_preds = []
    all_targets = []

    val_loader = tqdm(val_loader, desc='Validation', mininterval=30)

    for batch_idx, batch in enumerate(val_loader):
        # 데이터 준비
        frames = batch['frames'].to(device)  # (B, T, C, H, W)
        is_positive = batch['is_positive'].to(device)  # (B,)

        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(device)

        # Forward pass with per-batch diagnostics so a CUDA failure names the sample.
        try:
            with torch.no_grad():
                predictions = model(frames)
        except RuntimeError as fwd_e:
            try:
                fmin = float(frames.min().cpu())
                fmax = float(frames.max().cpu())
            except Exception:
                fmin = fmax = float('nan')
            try:
                mem_alloc = torch.cuda.memory_allocated(device) / (1024 ** 3)
                mem_peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            except Exception:
                mem_alloc = mem_peak = float('nan')
            print(
                f"val forward failed at batch {batch_idx} "
                f"videos {batch.get('video_ids', [f'idx_{batch_idx}'])} "
                f"frames {tuple(frames.shape)} {frames.dtype} {frames.device} "
                f"min {fmin} max {fmax} mem_alloc {mem_alloc:.2f}GB mem_peak {mem_peak:.2f}GB "
                f"error: {fwd_e}",
                flush=True,
            )
            raise
        if batch_idx == 0 or batch_idx % 100 == 0:
            try:
                mem_gb = (
                    torch.cuda.memory_allocated(device) / (1024 ** 3)
                    if device.type == 'cuda' else 0.0
                )
                print(
                    f"val batch {batch_idx} videos {batch.get('video_ids', [f'idx_{batch_idx}'])} "
                    f"frames {tuple(frames.shape)} {frames.dtype} {frames.device} "
                    f"is_positive {is_positive.cpu().tolist()} mem {mem_gb:.2f}GB",
                    flush=True,
                )
            except Exception as diag_e:
                print(f"val batch {batch_idx} diag failed: {diag_e}", flush=True)
        losses = criterion(predictions, batch)
        seen += 1
        if not _finite_risk(predictions) or not all(torch.isfinite(value) for value in losses.values()):
            risk_nonfinite += 1
            print("nonfinite val batch", flush=True)

        # Loss 기록
        for k, v in losses.items():
            total_losses[k] += v.item()

        # (B, T) positive-class probability
        risk_scores = predictions['risk_score']  # List[T] of (B, 2)
        anomaly_probs = torch.stack(risk_scores, dim=1)
        anomaly_probs = torch.softmax(anomaly_probs, dim=2)[:, :, 1]

        all_preds.append(anomaly_probs.cpu())
        all_targets.append(is_positive.cpu())

    all_preds = torch.cat(all_preds, dim=0)  # (N, T)
    all_targets = torch.cat(all_targets, dim=0)  # (N,)
    T = all_preds.size(1)
    all_preds = all_preds.reshape(-1)
    all_targets = all_targets.unsqueeze(1).repeat(1, T).reshape(-1)

    # 메트릭 계산
    metrics = metrics_calculator.calculate_metrics(
        predictions=all_preds,
        targets=all_targets,
    )

    for k in total_losses:
        total_losses[k] /= max(seen, 1)
    stats = dict(getattr(criterion, 'epoch_stats', {}))
    stats['risk_nonfinite'] = risk_nonfinite
    stats['steps'] = seen
    return total_losses, metrics, stats

def _append_epoch_log(path: str, line: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'a', encoding='utf-8') as handle:
        handle.write(line + '\n')


def _build_checkpoint(model, optimizer, scheduler, epoch, best_val_ap, criterion,
                      train_losses=None, val_done=False):
    return {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
        'best_val_ap': best_val_ap,
        'last_mtta': criterion.last_mtta if isinstance(criterion, AdaLEA) else 0.0,
        'train_losses': dict(train_losses) if train_losses is not None else {},
        'val_done': val_done,
    }


def _load_model_state_tolerant(model, state_dict):
    # The frozen YOLO detector is fused in-place by ultralytics predict(), so
    # a saved detector.* layout (fused conv bias) differs from a fresh model
    # (conv+bn). Loading overlapping fused conv.weight into unfused slots
    # corrupts detection (double normalization -> zero boxes), so detector
    # keys are NEVER loaded: the detector is frozen and identical anyway.
    # Only non-detector (trainable) keys are checked strictly.
    filtered = {k: v for k, v in state_dict.items() if not k.startswith('detector.')}
    n_dropped = len(state_dict) - len(filtered)
    incompat = model.load_state_dict(filtered, strict=False)
    bad_missing = [k for k in incompat.missing_keys if not k.startswith('detector.')]
    if bad_missing or incompat.unexpected_keys:
        raise RuntimeError(
            f"checkpoint mismatch in trainable params: missing {bad_missing} "
            f"unexpected {list(incompat.unexpected_keys)}"
        )
    print(f"=> loaded trainable params, dropped {n_dropped} frozen-detector keys", flush=True)


def _load_checkpoint_into(path, model, optimizer, scheduler, criterion):
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    _load_model_state_tolerant(model, checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    if isinstance(criterion, AdaLEA):
        criterion.last_mtta = checkpoint.get('last_mtta', 0.0)
    sched_state = checkpoint.get('scheduler_state_dict')
    if sched_state is not None and scheduler is not None:
        try:
            scheduler.load_state_dict(sched_state)
        except Exception as sched_e:
            print(f"=> scheduler state restore skipped: {sched_e}", flush=True)
    return checkpoint


def set_seed(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(config: Dict[str, Any], device: torch.device) -> nn.Module:
    m = config['model']
    return YOLOv10TAADetectionModel(
        yolo_id=m['detector'],
        yolo_ft=m['yolo_ft'],
        conf_thresh=m['conf_thresh'],
        obj_feats_mode=m.get('obj_feats_mode', 'all'),
        obj_self_attn=bool(m.get('obj_self_attn', False)),
        obj_self_attn_heads=int(m.get('obj_self_attn_heads', 4)),
        grad_checkpoint=bool(m.get('grad_checkpoint', False)),
    ).to(device)


def build_criterion(config: Dict[str, Any], device: torch.device) -> nn.Module:
    L = config['loss']
    return AdaLEA(
        lambda_temporal=L['lambda_temporal'],
        lambda_attn=L['lambda_attn'],
        fps=config['dataset']['fps'],
        iou_thresh=L['iou_thresh'],
        gamma=L['gamma'],
        focal_gamma=L.get('focal_gamma', 0.0),
    ).to(device)


def train(config: Dict[str, Any]):
    seed = int(config['train'].get('seed', 0))
    set_seed(seed)

    # 로거 초기화
    output_dir = config.get('logging', {}).get('output_dir')
    logger = ExpLogger(log_dir=output_dir)
    logger.save_exp_info(config)
    epoch_log_path = os.path.join(logger.log_dir, 'epoch_log.txt')

    # 디바이스 설정
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"seed {seed} device {device} "
          f"gpu {torch.cuda.get_device_name(0) if device.type == 'cuda' else '-'}", flush=True)

    # 모델 생성
    if config['model']['opticalflow'] == 'neuflow':
        from taa.model.taa_yolov10_neuflow import YOLOv10TAANeuFlowDetectionModel
        model = YOLOv10TAANeuFlowDetectionModel(
            yolo_id=config['model']['detector'],
            yolo_ft=config['model']['yolo_ft'],
            conf_thresh=config['model']['conf_thresh']
        ).to(device)
    else:
        model = build_model(config, device)

    # Loss 함수와 optimizer 설정
    if config['loss'].get('name', 'TAATemporal') == 'AdaLEA':
        criterion = build_criterion(config, device)
    else:
        criterion = TAATemporal(
            lambda_temporal=config['loss']['lambda_temporal'],
            lambda_attn=config['loss']['lambda_attn'],
            fps=config['dataset']['fps'],
            iou_thresh=config['loss']['iou_thresh']
        ).to(device)
    
    # select paramters not in detector, flow_model and only requires_grad
    train_paramerters = [p for n, p in model.named_parameters() if 'detector' not in n and 'flow_model' not in n and p.requires_grad]
    
    # Optimizer 설정
    if config['train']['optimizer'] == 'Adam':
        optimizer = optim.Adam(
            train_paramerters,
            lr=float(config['train']['learning_rate'])
        )
    elif config['train']['optimizer'] == 'AdamW':
        optimizer = optim.AdamW(
            train_paramerters,
            lr=float(config['train']['learning_rate'])
        )
    elif config['train']['optimizer'] == 'SGD':
        optimizer = optim.SGD(
            train_paramerters,
            lr=float(config['train']['learning_rate'])
        )
    else:
        raise ValueError(f"Invalid optimizer: {config['train']['optimizer']}")
    
    # Scheduler 설정
    if config['train']['scheduler'] == 'ReduceLROnPlateau':
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=2, threshold=0.2
        )
    elif config['train']['scheduler'] == 'StepLR':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=10, gamma=0.1
        )
    elif config['train']['scheduler'] == 'CosineAnnealingLR':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=100, eta_min=1e-5
        )
    else:
        raise ValueError(f"Invalid scheduler: {config['train']['scheduler']}")

    # Resume from checkpoint if specified
    start_epoch = 0
    best_val_ap = 0
    own_latest_for_resume = logger.get_checkpoint_path('latest')
    auto_resume_path = None
    if config['train'].get('resume', False) and config['train'].get('resume_path'):
        auto_resume_path = config['train']['resume_path']
    elif os.path.isfile(own_latest_for_resume):
        auto_resume_path = own_latest_for_resume
        print(f"=> auto-resuming from own latest '{auto_resume_path}'")
    _resume_flag = auto_resume_path is not None
    if _resume_flag:
        if os.path.isfile(auto_resume_path):
            print(f"=> loading checkpoint '{auto_resume_path}'")
            checkpoint = _load_checkpoint_into(auto_resume_path, model, optimizer, scheduler, criterion)
            best_val_ap = checkpoint.get('best_val_ap', 0)
            if checkpoint.get('val_done', True):
                start_epoch = checkpoint['epoch'] + 1
            else:
                start_epoch = checkpoint['epoch']
            print(f"=> loaded checkpoint epoch {checkpoint['epoch']} val_done {checkpoint.get('val_done', True)}")
        else:
            print(f"=> no checkpoint found at '{auto_resume_path}'")

    # 데이터 로더 생성
    if config['dataset']['name'] == 'DAD' or config['dataset']['name'] == 'DAD_test':
        if config['dataset']['hdf5']:
            from taa.dataset.DAD_hdf5 import create_dad_loader_hdf5 as create_data_loader
            from taa.dataset.DAD_hdf5 import DADDatasetHDF5 as Dataset
        else:
            from taa.dataset.DAD import create_dad_loader as create_data_loader
            from taa.dataset.DAD import Dataset
    elif config['dataset']['name'] == 'CCD':
        from taa.dataset.CCD import create_ccd_loader as create_data_loader
    elif config['dataset']['name'] == 'ROL':
        from taa.dataset.ROL import create_rol_loader as create_data_loader
        from taa.dataset.ROL import ROLDataset as Dataset
    else:
        raise ValueError(f"Invalid dataset: {config['dataset']['name']}")

    ds_cfg = config['dataset']
    eval_bs = int(config['train'].get('eval_batch_size', 1))
    if ds_cfg['name'] == 'DAD' and not ds_cfg.get('hdf5', False):
        # train_list / val_list: clips of frames/training. Without val_list the
        # official behaviour (select on the test folder) is kept and flagged.
        train_list = ds_cfg.get('train_list') or None
        val_list = ds_cfg.get('val_list') or None
        train_loader = create_data_loader(
            root_path=ds_cfg['root_path'], split='training',
            batch_size=config['train']['batch_size'], num_workers=config['train']['num_workers'],
            img_size=ds_cfg['img_size'], list_file=train_list,
        )
        if val_list:
            val_loader = create_data_loader(
                root_path=ds_cfg['root_path'], split='training', list_file=val_list, augment=False,
                batch_size=eval_bs, num_workers=config['train']['num_workers'],
                img_size=ds_cfg['img_size'], drop_last=False,
            )
            val_name = 'val'
        else:
            val_loader = create_data_loader(
                root_path=ds_cfg['root_path'], split='testing',
                batch_size=eval_bs, num_workers=config['train']['num_workers'],
                img_size=ds_cfg['img_size'], drop_last=False,
            )
            val_name = 'TEST (no val_list: epoch selection uses the test clips)'
    else:
        train_loader = create_data_loader(
            root_path=ds_cfg['root_path'], split='training',
            batch_size=config['train']['batch_size'], num_workers=config['train']['num_workers'],
            img_size=ds_cfg['img_size'],
        )
        val_loader = create_data_loader(
            root_path=ds_cfg['root_path'], split='testing',
            batch_size=config['train']['batch_size'], num_workers=config['train']['num_workers'],
            img_size=ds_cfg['img_size'],
        )
        val_name = 'test'

    train_ds = train_loader.dataset
    val_ds = val_loader.dataset
    model.train()
    detector_trainable = any(param.requires_grad for param in model.detector.parameters())
    print(
        f"split train {train_ds.n_pos_videos}+{train_ds.n_neg_videos}={len(train_ds)} "
        f"{val_name} {val_ds.n_pos_videos}+{val_ds.n_neg_videos}={len(val_ds)}",
        flush=True,
    )
    print(
        f"focal_gamma {getattr(criterion, 'focal_gamma', 0.0)} lambda_attn {criterion.lambda_attn} "
        f"obj_self_attn {model.obj_self_attn is not None} "
        f"trainable_params {sum(p.numel() for p in train_paramerters)}",
        flush=True,
    )
    print(
        f"train_flip {train_ds.transform.is_train} test_flip {val_ds.transform.is_train} "
        f"resume {config['train'].get('resume', False)} "
        f"detector_inner_training {model.detector.model.training} "
        f"detector_trainable {detector_trainable} "
        f"obj_feats_mode {config['model'].get('obj_feats_mode')} "
        f"output {logger.log_dir}",
        flush=True,
    )
    if not (os.path.isfile(epoch_log_path) and os.path.getsize(epoch_log_path) > 0):
        _append_epoch_log(
            epoch_log_path,
            "epoch total_loss ce_loss attn_loss frames_pos_gt frames_pos_and_neg "
            "frames_attn_nonzero risk_nonfinite grad_nonfinite peak_gb seconds "
            "val_ap val_mtta"
        )

    # 메트릭 계산기 초기화. DAD 20 FPS / CCD 10 FPS.
    metrics_calculator = TAAMetrics(dataset=config['dataset']['name'])

    # 학습 루프
    for epoch in range(start_epoch, int(config['train']['num_epochs'])):
        epoch_start = time.perf_counter()
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
        # 학습
        train_losses, train_stats = train_epoch(
            model, train_loader, criterion, optimizer,
            device, epoch, logger
        )

        # Train-only checkpoint first so a validation crash keeps this epoch.
        pre_val_ckpt = _build_checkpoint(
            model, optimizer, scheduler, epoch, best_val_ap, criterion,
            train_losses=train_losses, val_done=False,
        )
        torch.save(pre_val_ckpt, logger.get_checkpoint_path('latest'))
        print(f"train checkpoint saved epoch {epoch} -> {logger.get_checkpoint_path('latest')}", flush=True)

        # 검증
        try:
            val_losses, val_metrics, val_stats = validate(
                model, val_loader, criterion, metrics_calculator,
                device, epoch
            )
        except RuntimeError as val_e:
            epoch_seconds = time.perf_counter() - epoch_start
            peak_gb = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                if device.type == 'cuda' else 0.0
            )
            _append_epoch_log(
                epoch_log_path,
                f"{epoch} {train_losses['total_loss']:.6f} {train_losses['ce_loss']:.6f} "
                f"{train_losses['attn_loss']:.6f} {train_stats.get('frames_pos_gt', 0)} "
                f"{train_stats.get('frames_pos_and_neg', 0)} {train_stats.get('frames_attn_nonzero', 0)} "
                f"{train_stats.get('risk_nonfinite', 0)} {train_stats.get('grad_nonfinite', 0)} "
                f"{peak_gb:.3f} {epoch_seconds:.1f} nan nan",
            )
            print(f"validation failed at epoch {epoch}: {val_e}", flush=True)
            print(f"train checkpoint kept at {logger.get_checkpoint_path('latest')}", flush=True)
            raise
        epoch_seconds = time.perf_counter() - epoch_start
        peak_gb = (
            torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            if device.type == 'cuda' else 0.0
        )

        # 로그 기록
        logger.log_eval(epoch, val_losses, val_metrics)

        if isinstance(criterion, AdaLEA):
            criterion.last_mtta = float(val_metrics.get('mtta', 0.0))

        # 학습률 조정
        scheduler.step(val_losses['total_loss'])

        # Update best_val_ap BEFORE building the checkpoint, so latest.pth carries the
        # running best and a resumed run cannot overwrite best_model.pth with a worse epoch.
        is_best = val_metrics['ap'] > best_val_ap
        if is_best:
            best_val_ap = val_metrics['ap']
        checkpoint = _build_checkpoint(
            model, optimizer, scheduler, epoch, best_val_ap, criterion,
            train_losses=train_losses, val_done=True,
        )
        checkpoint['val_metrics'] = {k: float(v) for k, v in val_metrics.items()}

        # Save latest checkpoint
        torch.save(checkpoint, logger.get_checkpoint_path('latest'))

        # Save best model checkpoint
        if is_best:
            torch.save(checkpoint, logger.get_checkpoint_path('best_model'))
            print(f"Best model saved! AP: {best_val_ap:.4f}")

        # 현재 epoch 결과 출력
        log_line = (
            f"{epoch} {train_losses['total_loss']:.6f} {train_losses['ce_loss']:.6f} "
            f"{train_losses['attn_loss']:.6f} {train_stats.get('frames_pos_gt', 0)} "
            f"{train_stats.get('frames_pos_and_neg', 0)} {train_stats.get('frames_attn_nonzero', 0)} "
            f"{train_stats.get('risk_nonfinite', 0) + val_stats.get('risk_nonfinite', 0)} "
            f"{train_stats.get('grad_nonfinite', 0)} {peak_gb:.3f} {epoch_seconds:.1f} "
            f"{val_metrics.get('ap', float('nan')):.6f} {val_metrics.get('mtta', float('nan')):.6f}"
        )
        _append_epoch_log(epoch_log_path, log_line)
        print(f"\nEpoch {epoch}")
        print("Train:", {k: f"{v:.4f}" for k, v in train_losses.items()})
        print("Train stats:", train_stats)
        print("Val losses:", {k: f"{v:.4f}" for k, v in val_losses.items()})
        print("Val stats:", val_stats)
        print("Val metrics:", {k: f"{v:.4f}" for k, v in val_metrics.items()})
        print(f"peak_gb {peak_gb:.3f} epoch_seconds {epoch_seconds:.1f}")
        print("-" * 50)

    latest_path = logger.get_checkpoint_path('latest')
    reloaded = torch.load(latest_path, map_location=device, weights_only=False)
    _load_model_state_tolerant(model, reloaded['model_state_dict'])
    print(
        f"checkpoint reload ok epoch {reloaded['epoch']} path {latest_path}",
        flush=True,
    )

def main():
    config_path = sys.argv[1] if len(sys.argv) > 1 else 'taa/configs/taa_DAD_yolov10.yaml'
    config = Config.load_config(config_path)
    train(config)

if __name__ == '__main__':
    main() 