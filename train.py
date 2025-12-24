import os
import shutil
import argparse
import torch
import torch.utils.tensorboard
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from diffab.datasets import get_dataset
from diffab.models import get_model
from diffab.utils.misc import *
from diffab.utils.data import *
from diffab.utils.train import *
# 确保 diffab.utils.train 中包含你刚才添加的 EarlyStopping 类
from diffab.utils.train import EarlyStopping  

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config', type=str)
    parser.add_argument('--logdir', type=str, default='./logs')
    parser.add_argument('--debug', action='store_true', default=False)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--num_workers', type=int, default=8)
    parser.add_argument('--tag', type=str, default='')
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--finetune', type=str, default=None)
    args = parser.parse_args()

    # Load configs
    config, config_name = load_config(args.config)
    seed_all(config.train.seed)

    # Logging
    if args.debug:
        logger = get_logger('train', None)
        writer = BlackHole()
        ckpt_dir = None
    else:
        if args.resume:
            log_dir = os.path.dirname(os.path.dirname(args.resume))
        else:
            log_dir = get_new_log_dir(args.logdir, prefix=config_name, tag=args.tag)
        
        ckpt_dir = os.path.join(log_dir, 'checkpoints')
        if not os.path.exists(ckpt_dir): os.makedirs(ckpt_dir)
        
        logger = get_logger('train', log_dir)
        writer = torch.utils.tensorboard.SummaryWriter(log_dir)
        tensorboard_trace_handler = torch.profiler.tensorboard_trace_handler(log_dir)
        if not os.path.exists(os.path.join(log_dir, os.path.basename(args.config))):
            shutil.copyfile(args.config, os.path.join(log_dir, os.path.basename(args.config)))
            
    logger.info(args)
    logger.info(config)

    # Data
    logger.info('Loading dataset...')
    train_dataset = get_dataset(config.dataset.train)
    
    val_dataset = get_dataset(config.dataset.val)
    train_iterator = inf_iterator(DataLoader(
        train_dataset, 
        batch_size=config.train.batch_size, 
        collate_fn=PaddingCollate(), 
        shuffle=True,
        num_workers=args.num_workers
    ))
    val_loader = DataLoader(val_dataset, batch_size=config.train.batch_size, collate_fn=PaddingCollate(), shuffle=False, num_workers=args.num_workers)
    logger.info('Train %d | Val %d' % (len(train_dataset), len(val_dataset)))
    
    # Model
    logger.info('Building model...')
    model = get_model(config.model).to(args.device)
    logger.info('Number of parameters: %d' % count_parameters(model))

    # Optimizer & scheduler
    optimizer = get_optimizer(config.train.optimizer, model)
    scheduler = get_scheduler(config.train.scheduler, optimizer)
    optimizer.zero_grad()
    it_first = 1

    # Resume
    if args.resume is not None or args.finetune is not None:
        ckpt_path = args.resume if args.resume is not None else args.finetune
        logger.info('Resuming from checkpoint: %s' % ckpt_path)
        ckpt = torch.load(ckpt_path, map_location=args.device)
        it_first = ckpt['iteration']  # + 1
        model.load_state_dict(ckpt['model'])
        logger.info('Resuming optimizer states...')
        optimizer.load_state_dict(ckpt['optimizer'])
        logger.info('Resuming scheduler states...')
        scheduler.load_state_dict(ckpt['scheduler'])

    # --- 初始化 EarlyStopping ---
    early_stopping = None
    # 检查配置文件中是否开启了 early_stopping
    es_config = config.train.get('early_stopping', {})
    if es_config.get('enabled', False) and not args.debug:
        patience = es_config.get('patience', 10)
        delta = es_config.get('delta', 0.0)
        # 这里设置一个基础路径，EarlyStopping 类通常会在这个目录下保存 best_checkpoint.pt
        es_path = os.path.join(ckpt_dir, 'checkpoint.pt')
        
        early_stopping = EarlyStopping(
            patience=patience,
            verbose=True,
            delta=delta,
            path=es_path,
            trace_func=logger.info
        )
        logger.info(f"Early Stopping initialized: patience={patience}, delta={delta}")
    # ---------------------------

    # Train Function
    def train(it):
        time_start = current_milli_time()
        model.train()
    
        # Prepare data
        batch = recursive_to(next(train_iterator), args.device)
    
        # Forward
        loss_dict = model(batch)
        loss = sum_weighted_losses(loss_dict, config.train.loss_weights)
        loss_dict['overall'] = loss
        time_forward_end = current_milli_time()
    
        # Backward
        loss.backward()
        orig_grad_norm = clip_grad_norm_(model.parameters(), config.train.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad()
        time_backward_end = current_milli_time()
    
        # Logging
        log_losses(loss_dict, it, 'train', logger, writer, others={
            'grad': orig_grad_norm,
            'lr': optimizer.param_groups[0]['lr'],
            'time_forward': (time_forward_end - time_start) / 1000,
            'time_backward': (time_backward_end - time_forward_end) / 1000,
        })
    
        # Print info (Optionally reduce frequency if too verbose)
        if it % 10 == 0: # 稍微减少打印频率，防止刷屏
            logger.info(f"Iter: {it} | Loss: {loss.item():.4f} | Grad: {orig_grad_norm:.2f} | "
                        f"LR: {optimizer.param_groups[0]['lr']:.2e}")
    
        # Handle NaN or Inf loss
        if not torch.isfinite(loss):
            logger.error('NaN or Inf detected.')
            if not args.debug:
                torch.save({
                    'config': config,
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'iteration': it,
                    'batch': recursive_to(batch, 'cpu'),
                }, os.path.join(log_dir, 'checkpoint_nan_%d.pt' % it))
            raise KeyboardInterrupt()

    # Validate Function
    def validate(it):
        loss_tape = ValidationLossTape()
        with torch.no_grad():
            model.eval()
            for i, batch in enumerate(tqdm(val_loader, desc='Validate', dynamic_ncols=True)):
                # Prepare data
                batch = recursive_to(batch, args.device)
                # Forward
                loss_dict = model(batch)
                loss = sum_weighted_losses(loss_dict, config.train.loss_weights)
                loss_dict['overall'] = loss

                loss_tape.update(loss_dict, 1)

        avg_loss = loss_tape.log(it, logger, writer, 'val')
        # Trigger scheduler
        if config.train.scheduler.type == 'plateau':
            scheduler.step(avg_loss)
        else:
            scheduler.step()
        return avg_loss

    # Main Loop
    try:
        logger.info(f"Starting training from iteration {it_first}...")
        best_val_loss = float('inf')  # 仅当 EarlyStopping 关闭时使用

        for it in range(it_first, config.train.max_iters + 1):
            train(it)
            
            if it % config.train.val_freq == 0:
                avg_val_loss = validate(it)
                
                # --- Early Stopping Logic ---
                if early_stopping is not None:
                    # EarlyStopping 内部会自动保存最佳模型 (best_checkpoint.pt)
                    early_stopping(avg_val_loss, model, optimizer, config, it)
                    
                    if early_stopping.early_stop:
                        logger.info("Early stopping triggered. Stopping training.")
                        break
                # ----------------------------
                
                # --- Fallback Logic (如果没开 EarlyStopping) ---
                else:
                    if avg_val_loss < best_val_loss:
                        best_val_loss = avg_val_loss
                        if not args.debug:
                            best_model_path = os.path.join(ckpt_dir, 'best_model.pt')
                            torch.save({
                                'config': config,
                                'model': model.state_dict(),
                                'optimizer': optimizer.state_dict(),
                                'scheduler': scheduler.state_dict(),
                                'iteration': it,
                                'avg_val_loss': avg_val_loss,
                            }, best_model_path)
                            logger.info(f"New best model saved at iteration {it} (Loss: {avg_val_loss:.4f})")
                
                # 定期保存普通 checkpoint (latest)
                if not args.debug:
                    latest_path = os.path.join(ckpt_dir, 'latest_checkpoint.pt')
                    torch.save({
                        'config': config,
                        'model': model.state_dict(),
                        'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict(),
                        'iteration': it,
                    }, latest_path)

    except KeyboardInterrupt:
        logger.info('Terminating...')