"""
train_bc.py

Orchestrates the Behavioral Cloning (Supervised Learning) phase.
Trains the Mahjong AI to mimic human experts using Tenhou game logs.

Now includes Weights & Biases integration for experiment tracking.
"""

from __future__ import annotations

import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

# Add project root to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models.actor_critic import MahjongActorCritic
from src.data_pipeline.dataset import MahjongBCDataset
from src.utils.experiment_tracker import ExperimentTracker, TrackerConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Behavioral Cloning Training for Mahjong AI")
    
    # Data paths
    parser.add_argument("--data_dir", type=str, default="./data/processed")
    parser.add_argument("--output_dir", type=str, default="./checkpoints")
    
    # Training hyperparameters
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    
    # Model configuration
    parser.add_argument("--state_shape", type=int, nargs=3, default=[34, 4, 26])
    parser.add_argument("--num_actions", type=int, default=46)
    
    # Training control
    parser.add_argument("--val_split", type=float, default=0.1)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    
    # W&B tracking
    parser.add_argument("--wandb_config", type=str, default="./configs/wandb_config.yaml")
    parser.add_argument("--wandb_tags", type=str, nargs="+", default=["bc"])
    parser.add_argument("--wandb_run_name", type=str, default=None)
    parser.add_argument("--no_wandb", action="store_true", help="Disable W&B tracking")
    
    return parser.parse_args()


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: str,
    grad_clip: float,
    tracker: ExperimentTracker,
    epoch: int,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, batch in enumerate(dataloader):
        obs = {
            "state": batch["state"].to(device),
            "action_mask": batch["action_mask"].to(device),
        }
        target_actions = batch["target_action"].to(device)
        
        optimizer.zero_grad()
        
        masked_logits, _, _ = model(obs)
        loss = criterion(masked_logits, target_actions)
        
        loss.backward()
        
        if grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        
        optimizer.step()
        
        total_loss += loss.item()
        
        _, predicted = torch.max(masked_logits, 1)
        correct += (predicted == target_actions).sum().item()
        total += target_actions.size(0)
        
        # Log batch metrics every 50 batches
        if (batch_idx + 1) % 50 == 0:
            batch_loss = total_loss / (batch_idx + 1)
            batch_acc = 100 * correct / total
            tracker.log_metrics({
                "train/batch_loss": loss.item(),
                "train/batch_accuracy": 100 * (predicted == target_actions).sum().item() / target_actions.size(0),
                "train/running_loss": batch_loss,
                "train/running_accuracy": batch_acc,
                "train/grad_norm": grad_norm.item() if grad_clip > 0 else 0.0,
                "train/learning_rate": optimizer.param_groups[0]["lr"],
            })
            
            print(f"    Batch {batch_idx + 1}/{len(dataloader)} | "
                  f"Loss: {loss.item():.4f} | Acc: {batch_acc:.2f}%")
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


def validate_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: str,
) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in dataloader:
            obs = {
                "state": batch["state"].to(device),
                "action_mask": batch["action_mask"].to(device),
            }
            target_actions = batch["target_action"].to(device)
            
            masked_logits, _, _ = model(obs)
            loss = criterion(masked_logits, target_actions)
            
            total_loss += loss.item()
            
            _, predicted = torch.max(masked_logits, 1)
            correct += (predicted == target_actions).sum().item()
            total += target_actions.size(0)
    
    avg_loss = total_loss / len(dataloader)
    accuracy = 100 * correct / total
    
    return avg_loss, accuracy


def main():
    args = parse_args()
    
    print("=" * 60)
    print("🀄 Mahjong Behavioral Cloning Training")
    print("=" * 60)
    print(f"📅 Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"🖥️  Device: {args.device}")
    print(f"🎯 Epochs: {args.epochs}")
    print(f"📦 Batch Size: {args.batch_size}")
    print(f"📊 Learning Rate: {args.lr}")
    print("=" * 60)
    
    # Set random seed
    set_seed(args.seed)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # ==========================================
    # Initialize W&B Tracker
    # ==========================================
    tracker = None
    if not args.no_wandb:
        try:
            tracker_config = TrackerConfig.from_yaml(args.wandb_config)
            tracker_config.tags = args.wandb_tags
            if args.wandb_run_name:
                tracker_config.run_name = args.wandb_run_name
            else:
                timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
                tracker_config.run_name = f"bc-{timestamp}"
            tracker_config.group = "behavioral-cloning"
            
            tracker = ExperimentTracker(tracker_config)
            
            # Log configuration
            tracker.log_config({
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "grad_clip": args.grad_clip,
                "state_shape": args.state_shape,
                "num_actions": args.num_actions,
                "val_split": args.val_split,
                "device": args.device,
                "seed": args.seed,
                "data_dir": args.data_dir,
            })
        except Exception as e:
            print(f"⚠️  Failed to initialize W&B tracker: {e}")
            print("   Continuing without tracking...")
            tracker = None
    
    try:
        # ==========================================
        # 1. Load Dataset
        # ==========================================
        print("\n📂 Loading dataset...")
        states_path = os.path.join(args.data_dir, "states.npy")
        actions_path = os.path.join(args.data_dir, "actions.npy")
        masks_path = os.path.join(args.data_dir, "masks.npy")
        
        for path in [states_path, actions_path, masks_path]:
            if not os.path.exists(path):
                print(f"❌ Error: File not found: {path}")
                sys.exit(1)
        
        dataset = MahjongBCDataset(states_path, actions_path, masks_path)
        print(f"✅ Loaded {len(dataset)} training samples")
        
        # Log dataset as artifact
        if tracker:
            tracker.log_artifact(
                name="bc-dataset",
                artifact_type="dataset",
                path=args.data_dir,
                metadata={"num_samples": len(dataset)},
                aliases=["latest"],
            )
        
        val_size = int(len(dataset) * args.val_split)
        train_size = len(dataset) - val_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        
        print(f"📊 Train samples: {train_size} | Val samples: {val_size}")
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            pin_memory=True if args.device == "cuda" else False,
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True if args.device == "cuda" else False,
        )
        
        # ==========================================
        # 2. Initialize Model
        # ==========================================
        print("\n🧠 Initializing model...")
        model = MahjongActorCritic(
            num_actions=args.num_actions,
            state_shape=tuple(args.state_shape),
        )
        model.to(args.device)
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"✅ Model initialized with {total_params:,} total parameters")
        
        # Watch model for gradient logging
        if tracker:
            tracker.log_config({"total_parameters": total_params, "trainable_parameters": trainable_params})
        
        # ==========================================
        # 3. Setup Training Components
        # ==========================================
        print("\n⚙️  Setting up training components...")
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', factor=0.5, patience=3, verbose=True
        )
        
        # ==========================================
        # 4. Training Loop
        # ==========================================
        print("\n🚀 Starting training...")
        print("-" * 60)
        
        best_val_loss = float('inf')
        best_val_acc = 0.0
        
        for epoch in range(args.epochs):
            print(f"\n📈 Epoch {epoch + 1}/{args.epochs}")
            print("-" * 60)
            
            # Train
            train_loss, train_acc = train_epoch(
                model, train_loader, criterion, optimizer, args.device, 
                args.grad_clip, tracker, epoch,
            )
            
            # Validate
            val_loss, val_acc = validate_epoch(model, val_loader, criterion, args.device)
            
            # Update learning rate scheduler
            scheduler.step(val_loss)
            
            # Log epoch metrics
            epoch_metrics = {
                "epoch": epoch + 1,
                "train/loss": train_loss,
                "train/accuracy": train_acc,
                "val/loss": val_loss,
                "val/accuracy": val_acc,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            
            if tracker:
                tracker.log_metrics(epoch_metrics, step=epoch)
            
            # Print epoch summary
            print(f"\n📊 Epoch {epoch + 1} Summary:")
            print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
            print(f"   Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.2f}%")
            print(f"   Current LR: {optimizer.param_groups[0]['lr']:.2e}")
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_val_acc = val_acc
                best_model_path = os.path.join(args.output_dir, "bc_pretrained.pth")
                torch.save(model.state_dict(), best_model_path)
                print(f"   💾 Saved best model (Val Loss: {val_loss:.4f})")
                
                # Log best model as artifact
                if tracker:
                    tracker.log_artifact(
                        name="bc-model-best",
                        artifact_type="model",
                        path=best_model_path,
                        metadata={
                            "val_loss": val_loss,
                            "val_accuracy": val_acc,
                            "epoch": epoch + 1,
                        },
                        aliases=["latest", "best"],
                    )
            
            # Save checkpoint every 5 epochs
            if (epoch + 1) % 5 == 0:
                checkpoint_path = os.path.join(args.output_dir, f"bc_checkpoint_epoch_{epoch + 1}.pth")
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_loss': val_loss,
                    'val_acc': val_acc,
                }, checkpoint_path)
                print(f"   💾 Saved checkpoint: {checkpoint_path}")
        
        # ==========================================
        # 5. Final Summary
        # ==========================================
        print("\n" + "=" * 60)
        print("✅ Behavioral Cloning Training Complete!")
        print("=" * 60)
        print(f"🏆 Best Validation Loss: {best_val_loss:.4f}")
        print(f"🏆 Best Validation Accuracy: {best_val_acc:.2f}%")
        print(f"💾 Best model saved to: {os.path.join(args.output_dir, 'bc_pretrained.pth')}")
        print("=" * 60)
        
        # Log final summary to W&B
        if tracker:
            tracker.log_summary({
                "best_val_loss": best_val_loss,
                "best_val_accuracy": best_val_acc,
                "final_lr": optimizer.param_groups[0]["lr"],
            })
    
    finally:
        if tracker:
            tracker.finish()


if __name__ == "__main__":
    main()