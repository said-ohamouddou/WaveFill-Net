"""Base class of the point-cloud classification models (from LIDARLearn)."""

from abc import ABC, abstractmethod
import torch
import torch.nn as nn
import torch.nn.functional as F


def print_model_info(config, width: int = 60, mode: str = 'finetune', dataset: str = None) -> None:
    """Prints a framed banner naming the model being trained (mode 'finetune' or 'pretrain')."""
    base = config.base_model if hasattr(config, 'base_model') else config.NAME
    strategy = config.finetuning_strategy if hasattr(config, 'finetuning_strategy') else ''

    if strategy:
        display_name = f"{base}:{strategy}"
    else:
        display_name = base

    if mode == 'pretrain':
        if dataset is None:
            dataset = config.pretrain_dataset if hasattr(config, 'pretrain_dataset') else None
        if dataset:
            message = f"Pretraining: {display_name} on {dataset}"
        else:
            message = f"Pretraining: {display_name}"
    else:
        message = f"Training: {display_name}"

    padding = (width - 2 - len(message)) // 2
    padded_message = " " * padding + message + " " * (width - 2 - padding - len(message))

    print("╔" + "═" * (width - 2) + "╗")
    print("║" + padded_message + "║")
    print("╚" + "═" * (width - 2) + "╝")


class BasePointCloudModel(nn.Module, ABC):
    """Base class of the classification backbones: subclasses implement forward(x) and
    get_loss_acc(pred, gt, smoothing)."""

    def __init__(self, config, num_classes=40, **kwargs):
        super().__init__()

        self.num_classes = config.num_classes if hasattr(config, 'num_classes') else num_classes
        self.label_smoothing = config.label_smoothing if hasattr(config, 'label_smoothing') else 0.0

        self.config = config

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[B, N, C] or [B, C, N] point cloud -> [B, num_classes] logits."""
        pass

    def get_loss_acc(self, pred: torch.Tensor, gt: torch.Tensor,
                     smoothing: float = None) -> tuple:
        """(loss, accuracy in %); smoothing defaults to self.label_smoothing."""
        loss = self._compute_loss_with_smoothing(pred, gt, smoothing)
        acc = self._compute_accuracy(pred, gt)
        return loss, acc

    def _compute_loss_with_smoothing(self, pred: torch.Tensor, gt: torch.Tensor,
                                     smoothing: float = None) -> torch.Tensor:
        """Cross-entropy with optional label smoothing."""
        gt = gt.contiguous().view(-1).long()

        if smoothing is None:
            smoothing = self.label_smoothing

        if smoothing > 0:
            eps = smoothing
            n_class = pred.size(1)

            one_hot = torch.zeros_like(pred).scatter(1, gt.view(-1, 1), 1)
            one_hot = one_hot * (1 - eps) + (1 - one_hot) * eps / (n_class - 1)
            log_prb = F.log_softmax(pred, dim=1)

            loss = -(one_hot * log_prb).sum(dim=1).mean()
        else:
            loss = F.cross_entropy(pred, gt)

        return loss

    def _compute_accuracy(self, pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
        """Classification accuracy in %."""
        gt = gt.contiguous().view(-1).long()
        pred_cls = pred.argmax(-1)
        acc = (pred_cls == gt).sum() / float(gt.size(0))
        return acc * 100

    def get_num_parameters(self, trainable_only: bool = True) -> int:
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        else:
            return sum(p.numel() for p in self.parameters())

    def __repr__(self) -> str:
        return (f"{self.__class__.__name__}("
                f"num_classes={self.num_classes}, "
                f"label_smoothing={self.label_smoothing}, "
                f"params={self.get_num_parameters():,})")
