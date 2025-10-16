from typing import Any, Dict, Tuple
from pathlib import Path

import torch
from torch import nn
from lightning import LightningModule
from torchmetrics import MaxMetric, MeanMetric, MinMetric
from torchmetrics.classification.accuracy import Accuracy
from torchmetrics.functional.text import word_error_rate
from torchmetrics.functional.text import char_error_rate
from lightning.pytorch.loggers.tensorboard import TensorBoardLogger

from src.utils.decoders import GreedyCTCDecoder, MixedBeamCTCDecoder
from src.utils.io import store_alphabet
from src.data.tokenisers import AlphabetMapper

### arc_margin / center_loss 추가 ###
from torch import nn
import torch.nn.functional as F
import math

class ArcMarginProduct(nn.Module):
    def __init__(self, in_features, out_features, s=30.0, m=0.25, easy_margin=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.s = s
        self.m = m
        self.weight = nn.Parameter(torch.FloatTensor(out_features, in_features))
        nn.init.xavier_uniform_(self.weight)
        self.easy_margin = easy_margin
        self.cos_m = math.cos(m)
        self.sin_m = math.sin(m)
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, x, label):
        # x: (B, D), label: (B,) in [0..C-1]
        x_norm = F.normalize(x, dim=1)
        W_norm = F.normalize(self.weight, dim=1)
        cosine = F.linear(x_norm, W_norm)                       # (B, C)
        sine = torch.sqrt(torch.clamp(1.0 - cosine**2, min=0.0))
        phi = cosine * self.cos_m - sine * self.sin_m           # cos(θ + m)

        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)

        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, label.view(-1, 1), 1.0)
        logits = (one_hot * phi) + ((1.0 - one_hot) * cosine)
        logits *= self.s
        return logits

class CenterLoss(nn.Module):
    def __init__(self, num_classes, feat_dim):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))

    def forward(self, features, labels):
        # features: (B, D), labels: (B,)
        centers_batch = self.centers.index_select(0, labels)    # (B, D)
        loss = ((features - centers_batch) ** 2).sum(dim=1).mean()
        return loss


#######################################################


class LitModule1(LightningModule):
    def __init__(
        self,
        nodes_per_layer: int,
        number_of_layers: int,
        dropout: float,
        decoder: str, 
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler,
        alphabet: list[str],
        number_of_channels: int,

        # --- 추가 ---
        use_arc_margin: bool = False,
        arc_s: float = 30.0,
        arc_m: float = 0.25,
        arc_easy_margin: bool = False,
        arc_loss_weight: float = 0.02,

        use_center_loss: bool = True,
        center_loss_weight: float = 1e-3,

        beam_size: int = 16,
        lm_char_path: str | None = None,
        lm_word_path: str | None = None,
        alpha_char: float = 0.6,
        gamma_word: float = 0.4,
        delta_cls: float  = 0.2,

    ) -> None:
        super().__init__()
        self.save_hyperparameters(logger=False)

        self.alphabet = list(alphabet)
        self.alphabet_mapper = AlphabetMapper(self.alphabet)
        if decoder == "mixed_beam":
            self.decoder = MixedBeamCTCDecoder(
                alphabet_mapper=self.alphabet_mapper,
                beam_size=beam_size,
                blank_index=0,
                lm_char_path=lm_char_path,
                lm_word_path=lm_word_path,
                alpha_char=alpha_char,
                gamma_word=gamma_word,
                delta_cls=delta_cls,
                class_bonus={
                    "DIGIT": 0.20,
                    "LATIN": 0.15,
                    "HANGUL": 0.15,
                    "SPACE": 0.05,
                    "PUNCT": 0.02,
                },
            )
            print(f"[MixedBeamCTCDecoder] char_lm={'ON' if getattr(self.decoder, 'char_lm', None) else 'OFF'}, "
                f"word_lm={'ON' if getattr(self.decoder, 'word_lm', None) else 'OFF'}")


        else:
            self.decoder = GreedyCTCDecoder()

        self.criterion = torch.nn.CTCLoss(blank=0, reduction='mean', zero_infinity=True)
        self.log_softmax = nn.LogSoftmax(dim=2)

        self.lstm_stack = nn.LSTM(
            input_size=number_of_channels,
            hidden_size=nodes_per_layer,
            num_layers=number_of_layers,
            bias=True,
            batch_first=False,
            dropout=dropout,
            bidirectional=True,
            proj_size=0,
        )

        self.linear = nn.Linear(
            in_features=2 * nodes_per_layer,
            out_features=len(self.alphabet) + 1,
            bias=True,
        )

        # --- 추가: 보조 헤드 ---
        self.feature_dim = 2 * nodes_per_layer
        self.num_classes = len(self.alphabet)

        self.use_arc_margin = use_arc_margin
        self.arc_loss_weight = arc_loss_weight
        self.arc_margin = ArcMarginProduct(
            in_features=self.feature_dim,
            out_features=self.num_classes,
            s=arc_s,
            m=arc_m,
            easy_margin=arc_easy_margin,
        ) if use_arc_margin else None

        self.use_center_loss = use_center_loss
        self.center_loss_weight = center_loss_weight
        self.center_criterion = CenterLoss(self.num_classes, self.feature_dim) if use_center_loss else None

        self.hp_metric = MinMetric()

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        feat, _ = self.lstm_stack(x)  # (T, B, 2H)
        return feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self._encode(x)               # (T, B, D)
        logits = self.linear(feat)           # (T, B, C+1)
        return self.log_softmax(logits)      # for CTC

    @staticmethod
    def _mean_pool_time(feat: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # feat: (T, B, D), lengths: (B,)
        B = feat.shape[1]
        out = []
        for i in range(B):
            L = int(lengths[i].item())
            out.append(feat[:L, i, :].mean(dim=0))
        return torch.stack(out, dim=0)  # (B, D)


    # --- One step (loss compute) ---
    def model_step(self, batch) -> Tuple[torch.Tensor, Dict]:
        # 공통 인코딩 1회
        feat = self._encode(batch['ink'])        # (T, B, D)
        logits = self.linear(feat)               # (T, B, C+1)
        log_probs = self.log_softmax(logits)

        # ctc_loss = self.criterion(
        #     log_probs,
        #     batch['label'],
        #     batch['ink_lengths'],
        #     batch['label_lengths'],
        # )
        ctc_loss = self.criterion(
            log_probs,
            batch['label'],                                  # (B, S) padded OK
            batch['ink_lengths'].to('cpu', dtype=torch.int32),
            batch['label_lengths'].to('cpu', dtype=torch.int32),
        )
        total_loss = ctc_loss

        metrics: Dict[str, float] = {"ctc_loss": float(ctc_loss.detach().cpu())}

        # ArcFace / CenterLoss (단일 글자 라벨에서만 적용)
        if (self.use_arc_margin or self.use_center_loss):
            is_single_char_batch = all((isinstance(s, str) and len(s) == 1) for s in batch['label_str'])
            if is_single_char_batch:
                with torch.no_grad():
                    targets = torch.tensor(
                        [self.alphabet_mapper.character_to_index(s[0]) - 1 for s in batch['label_str']],
                        device=log_probs.device, dtype=torch.long
                    )  # 0..num_classes-1

                emb = self._mean_pool_time(feat, batch['ink_lengths'])  # (B, D)

                if self.use_arc_margin and self.arc_margin is not None:
                    margin_logits = self.arc_margin(emb, targets)        # (B, C)
                    arc_ce = F.cross_entropy(margin_logits, targets)
                    total_loss = total_loss + self.arc_loss_weight * arc_ce
                    metrics["arc_ce"] = float(arc_ce.detach().cpu())

                if self.use_center_loss and self.center_criterion is not None:
                    cen = self.center_criterion(emb, targets)
                    total_loss = total_loss + self.center_loss_weight * cen
                    metrics["center_loss"] = float(cen.detach().cpu())

        metrics["total_loss"] = float(total_loss.detach().cpu())
        return total_loss, metrics



    def training_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> torch.Tensor:
        loss, metrics = self.model_step(batch)
        self.batch_size = batch['ink'].shape[1]

        if batch_idx < 1:
            with torch.no_grad():
                logits = self.forward(batch['ink'])  # (T, B, C+1) log-prob
                preds = self.decoder(logits, self.alphabet_mapper)
                for i in range(min(3, len(preds))):
                    pred = preds[i]
                    gt = batch['label_str'][i]
                    print(f"[{i}] Pred: {pred} | GT: {gt}")

        self.log("train/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=self.batch_size)
        # 보조 로그
        if "arc_ce" in metrics:
            self.log("train/arc_ce", metrics["arc_ce"], on_step=False, on_epoch=True, batch_size=self.batch_size)
        if "center_loss" in metrics:
            self.log("train/center_loss", metrics["center_loss"], on_step=False, on_epoch=True, batch_size=self.batch_size)
        self.log("train/ctc_loss", metrics["ctc_loss"], on_step=False, on_epoch=True, batch_size=self.batch_size)

        return loss



    def validation_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        loss, metrics = self.model_step(batch)
        self.batch_size = batch['ink'].shape[1]

        self.log("val/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=self.batch_size)
        if "arc_ce" in metrics:
            self.log("val/arc_ce", metrics["arc_ce"], on_step=False, on_epoch=True, batch_size=self.batch_size)
        if "center_loss" in metrics:
            self.log("val/center_loss", metrics["center_loss"], on_step=False, on_epoch=True, batch_size=self.batch_size)
        self.log("val/ctc_loss", metrics["ctc_loss"], on_step=False, on_epoch=True, batch_size=self.batch_size)

        self.hp_metric.update(loss.item())
        self.log("hp_metric", self.hp_metric.compute(), batch_size=self.batch_size)



    def test_step(self, batch: Tuple[torch.Tensor, torch.Tensor], batch_idx: int) -> None:
        loss, metrics = self.model_step(batch)
        self.batch_size = batch['ink'].shape[1]
        self.log("test/loss", loss, on_step=False, on_epoch=True, prog_bar=True, batch_size=self.batch_size)
        if "arc_ce" in metrics:
            self.log("test/arc_ce", metrics["arc_ce"], on_step=False, on_epoch=True, batch_size=self.batch_size)
        if "center_loss" in metrics:
            self.log("test/center_loss", metrics["center_loss"], on_step=False, on_epoch=True, batch_size=self.batch_size)
        self.log("test/ctc_loss", metrics["ctc_loss"], on_step=False, on_epoch=True, batch_size=self.batch_size)



    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = self.hparams.optimizer(params=self.trainer.model.parameters())
        if self.hparams.scheduler is not None:
            scheduler = self.hparams.scheduler(optimizer=optimizer)
            return {
                "optimizer": optimizer,
                "lr_scheduler": {
                    "scheduler": scheduler,
                    "monitor": "val/loss",
                    "interval": "epoch",
                    "frequency": self.trainer.check_val_every_n_epoch,
                },
            }
        return {"optimizer": optimizer}



    def on_fit_start(self):
        dm = self.trainer.datamodule
        store_alphabet(
            outfile=Path(self.trainer.default_root_dir) / 'alphabet.json',
            alphabet=dm.alphabet,
        )


