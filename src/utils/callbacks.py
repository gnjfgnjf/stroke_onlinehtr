# src/utils/callbacks.py

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, List

import numpy as np
import torch
from pytorch_lightning import Callback

# Headless backend
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Optional: sklearn (PCA/StandardScaler/TSNE/silhouette). Fallbacks are implemented.
try:
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.manifold import TSNE
    from sklearn.metrics import silhouette_score
    _SKLEARN_OK = True
except Exception:
    PCA = None
    StandardScaler = None
    TSNE = None
    silhouette_score = None
    _SKLEARN_OK = False


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _to_numpy(x: torch.Tensor) -> np.ndarray:
    x = x.detach()
    if x.is_cuda:
        x = x.cpu()
    return x.numpy()


class ClassEmbeddingPlotterLite(Callback):
    """
    검증 단계에서 지정 레이어의 입력/출력 임베딩을 수집해 2D로 투영하여 저장.
    - (T,B,D) 형태는 길이 텐서로 시간 평균 풀링하여 (B,D)로 변환.
    - 라벨은 batch['label_str'][i]의 첫 글자 → AlphabetMapper로 1..C → 0..C-1 보정.
    - reducer='pca'일 때: sklearn이 있으면 첫 실행에서 fit 후 이후 transform으로 축 고정.
      sklearn이 없으면 torch.pca_lowrank로 폴백(이 경우 축 고정은 간단 구현).
    """

    def __init__(
        self,
        layer_name: str,
        save_dir: str,
        reducer: str = "pca",              # "pca" | "tsne"
        capture_input: bool = True,        # True: layer input, False: output
        every_n_epochs: int = 1,
        max_samples: int = 10000,
        random_state: int = 42,
        tsne_perplexity: int = 30,
        tsne_metric: str = "cosine",
        log_silhouette: bool = False,
    ):
        super().__init__()
        self.layer_name = layer_name
        self.save_dir = Path(save_dir)
        self.reducer = reducer.lower()
        assert self.reducer in {"pca", "tsne"}
        self.capture_input = capture_input
        self.every_n_epochs = max(1, int(every_n_epochs))
        self.max_samples = int(max_samples)
        self.random_state = int(random_state)
        self.tsne_perplexity = int(tsne_perplexity)
        self.tsne_metric = tsne_metric
        self.log_silhouette = bool(log_silhouette)

        # runtime
        self._handle = None
        self._last_feat: Optional[torch.Tensor] = None
        self._feat_buf: List[torch.Tensor] = []
        self._label_buf: List[torch.Tensor] = []

        # sklearn PCA state
        self._scaler = None
        self._pca = None

        # torch PCA fallback state
        self._torch_pca_mean: Optional[torch.Tensor] = None
        self._torch_pca_V2: Optional[torch.Tensor] = None

    # ---------- Hook 등록/해제 ----------

    def on_fit_start(self, trainer, pl_module) -> None:
        _ensure_dir(self.save_dir)
        modules = dict(pl_module.named_modules())
        if self.layer_name not in modules:
            raise KeyError(f"layer_name='{self.layer_name}' not found in named_modules().")
        layer = modules[self.layer_name]

        if self.capture_input:
            def pre_hook(_, inputs):
                x = inputs[0] if isinstance(inputs, (tuple, list)) else inputs
                self._last_feat = x.detach()
            self._handle = layer.register_forward_pre_hook(pre_hook)
        else:
            def post_hook(_, __, output):
                self._last_feat = output.detach()
            self._handle = layer.register_forward_hook(post_hook)

    def on_fit_end(self, trainer, pl_module) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    # ---------- 유틸 ----------

    @staticmethod
    def _mean_pool_time(feat: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        # feat: (T, B, D), lengths: (B,)
        if feat.ndim != 3:
            return feat
        T, B, D = feat.shape
        out = []
        Ls = lengths.detach().cpu().tolist()
        for i in range(B):
            L = int(Ls[i]) if i < len(Ls) else T
            L = max(1, min(L, T))
            out.append(feat[:L, i, :].mean(dim=0))
        return torch.stack(out, dim=0)  # (B, D)

    def _concat_and_downsample(self) -> Tuple[np.ndarray, np.ndarray]:
        if not self._feat_buf:
            return np.empty((0, 2)), np.empty((0,), dtype=np.int64)

        X = torch.cat(self._feat_buf, dim=0)  # (N, D)
        y = torch.cat(self._label_buf, dim=0)  # (N,)
        self._feat_buf.clear()
        self._label_buf.clear()

        X_np = _to_numpy(X)
        y_np = _to_numpy(y).astype(np.int64)

        n = X_np.shape[0]
        if self.max_samples > 0 and n > self.max_samples:
            rng = np.random.default_rng(self.random_state)
            idx = rng.choice(n, size=self.max_samples, replace=False)
            X_np = X_np[idx]
            y_np = y_np[idx]
        return X_np, y_np

    def _torch_pca_fit(self, X_np: np.ndarray) -> np.ndarray:
        Xt = torch.from_numpy(X_np).to(torch.float32)
        mean = Xt.mean(dim=0, keepdim=True)
        Xt0 = Xt - mean
        # q=2 → 2 principal components
        U, S, V = torch.pca_lowrank(Xt0, q=2, center=False)
        self._torch_pca_mean = mean
        self._torch_pca_V2 = V[:, :2]
        Z = Xt0 @ self._torch_pca_V2
        return _to_numpy(Z)

    def _torch_pca_transform(self, X_np: np.ndarray) -> np.ndarray:
        assert self._torch_pca_mean is not None and self._torch_pca_V2 is not None
        Xt = torch.from_numpy(X_np).to(torch.float32)
        Xt0 = Xt - self._torch_pca_mean
        Z = Xt0 @ self._torch_pca_V2
        return _to_numpy(Z)

    @staticmethod
    def _scatter(Z2: np.ndarray, y: np.ndarray, title: str = "") -> plt.Figure:
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111)

        uniq = np.unique(y)
        if len(uniq) <= 20:
            cmap = plt.cm.get_cmap("tab20", len(uniq))
            color_map = {c: cmap(i) for i, c in enumerate(uniq)}
            colors = [color_map[c] for c in y]
            ax.scatter(Z2[:, 0], Z2[:, 1], s=6, c=colors, alpha=0.8, linewidths=0)
        else:
            # 많은 클래스일 때는 회색 점으로만 표시
            ax.scatter(Z2[:, 0], Z2[:, 1], s=4, c="black", alpha=0.35, linewidths=0)

        ax.set_title(title)
        ax.set_xlabel("dim-1")
        ax.set_ylabel("dim-2")
        ax.grid(False)
        return fig

    # ---------- 배치 종료 시 임베딩 수집 ----------

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx: int = 0) -> None:
        if self._last_feat is None:
            return

        feat = self._last_feat
        if isinstance(feat, (tuple, list)):
            feat = feat[0]

        # 라벨: label_str 사용(권장). 없으면 label 텐서에서 첫 non-blank 토큰 폴백.
        if isinstance(batch, dict) and "label_str" in batch:
            with torch.no_grad():
                # 1..C → 0..C-1
                targets = torch.tensor(
                    [pl_module.alphabet_mapper.character_to_index(s[0]) - 1 for s in batch["label_str"]],
                    device=feat.device if isinstance(feat, torch.Tensor) and feat.is_cuda else "cpu",
                    dtype=torch.long,
                )
        elif isinstance(batch, dict) and "label" in batch:
            # padded [B,S] → 첫 non-blank
            y = batch["label"]
            nz = (y != 0).int()
            first_idx = nz.argmax(dim=1)
            targets = y[torch.arange(y.shape[0]), first_idx].detach().cpu() - 1  # 1..C → 0..C-1
        else:
            return

        # 시간 평균 풀링
        if isinstance(batch, dict) and "ink_lengths" in batch and isinstance(feat, torch.Tensor) and feat.ndim == 3:
            feat2 = self._mean_pool_time(feat, batch["ink_lengths"])
        elif isinstance(feat, torch.Tensor) and feat.ndim > 2:
            feat2 = torch.flatten(feat, start_dim=1)  # 폴백
        else:
            feat2 = feat if isinstance(feat, torch.Tensor) else torch.as_tensor(feat)

        self._feat_buf.append(feat2.detach().cpu())
        self._label_buf.append(targets.detach().cpu())

    # ---------- 에폭 종료 시 투영/로깅 ----------

    def on_validation_epoch_end(self, trainer, pl_module) -> None:
        epoch = int(getattr(trainer, "current_epoch", 0))
        if epoch % self.every_n_epochs != 0:
            return

        X_np, y_np = self._concat_and_downsample()
        if X_np.size == 0:
            return

        # sil score (optional, 비용 큼)
        if self.log_silhouette and _SKLEARN_OK and silhouette_score is not None:
            try:
                n = X_np.shape[0]
                if n > 10000:
                    idx = np.random.default_rng(self.random_state).choice(n, size=10000, replace=False)
                    sil = float(silhouette_score(X_np[idx], y_np[idx], metric="euclidean"))
                else:
                    sil = float(silhouette_score(X_np, y_np, metric="euclidean"))
                if hasattr(trainer.logger, "experiment"):
                    trainer.logger.experiment.add_scalar("emb/silhouette", sil, epoch)
            except Exception as e:
                # optional metric 실패는 무시
                pass

        # 차원 축소
        if self.reducer == "tsne" and _SKLEARN_OK and TSNE is not None:
            perpl = max(5, min(self.tsne_perplexity, max(5, X_np.shape[0] // 10)))
            Z = TSNE(
                n_components=2,
                perplexity=perpl,
                learning_rate="auto",
                init="random",
                metric=self.tsne_metric,
                random_state=self.random_state,
            ).fit_transform(X_np)
            title = f"t-SNE (perp={perpl})"
        else:
            # PCA
            if _SKLEARN_OK and PCA is not None and StandardScaler is not None:
                if self._pca is None:
                    self._scaler = StandardScaler().fit(X_np)
                    Xs = self._scaler.transform(X_np)
                    self._pca = PCA(n_components=2, random_state=self.random_state).fit(Xs)
                    Z = self._pca.transform(Xs)
                else:
                    Xs = self._scaler.transform(X_np)
                    Z = self._pca.transform(Xs)
                title = "PCA (fixed axes)"
            else:
                # torch 폴백 (첫 에폭 fit, 이후 transform)
                if self._torch_pca_V2 is None:
                    Z = self._torch_pca_fit(X_np)
                else:
                    Z = self._torch_pca_transform(X_np)
                title = "torch PCA (fallback)"

        # 시각화
        fig = self._scatter(Z, y_np, title=f"{title} @epoch {epoch}")
        _ensure_dir(self.save_dir)
        out_png = self.save_dir / f"emb_epoch_{epoch:04d}.png"
        fig.savefig(out_png, bbox_inches="tight", dpi=160)
        plt.close(fig)

        # TensorBoard 로깅
        if hasattr(trainer.logger, "experiment"):
            try:
                trainer.logger.experiment.add_figure("emb/plot", fig, epoch)
            except Exception:
                # 일부 로거는 add_figure 미지원 → 이미지로 대체
                import io
                buf = io.BytesIO()
                fig.savefig(buf, format="png", bbox_inches="tight", dpi=160)
                buf.seek(0)
                import PIL.Image
                im = PIL.Image.open(buf)
                im_np = np.asarray(im)
                trainer.logger.experiment.add_image("emb/plot_image", im_np.transpose(2, 0, 1), epoch)
