from typing import Any, Dict, Optional, Tuple
from pathlib import Path

import torch
from lightning import LightningDataModule
from torch.utils.data import ConcatDataset, DataLoader, Dataset, random_split
from torchvision.datasets import MNIST
from torchvision.transforms import transforms

from src.data.online_handwriting_datasets import Own_Dataset
from src.data.transforms import TwoChannels
from src.data.transforms import CharactersToIndices
from src.data.collate_functions import ctc_loss_collator
from src.data.transforms import Carbune2020
from src.data.transforms import DictToTensor
# from src.data.transforms import SimpleNormalise
from src.data.tokenisers import AlphabetMapper
from src.data.online_handwriting_datasets import get_alphabet_from_dataset
from src.data.online_handwriting_datasets import get_number_of_channels_from_dataset


class IAMOnDBDataModule(LightningDataModule):
    """DataModule that wraps around datasets, provides data loaders
    and is used by PyTorch Lightning Trainer."""

    def __init__(
        self,
        data_dir: str = "data/",
        train_val_test_split: Tuple[int, int, int] = (14850, 1650, 0),
        batch_size: int = 64,
        num_workers: int = 4,
        limit: int = -1,
        pin_memory: bool = True,
        transform: str = "carbune2020_xytn",
    ) -> None:

        super().__init__()

        self.save_hyperparameters(logger=False)

        self.data_train: Optional[Dataset] = None
        self.data_val: Optional[Dataset] = None
        self.data_test: Optional[Dataset] = None

        self.batch_size_per_device = batch_size

    def setup(self, stage: Optional[str] = None) -> None:

        if not self.data_train and not self.data_val and not self.data_test:

            if self.hparams.transform == 'carbune2020_xytn':

                # self.dataset = IAM_OnDB_Dataset_Carbune2020(
                self.dataset = Own_Dataset(
                        Path(self.hparams.data_dir),
                        transform=None,
                        # limit=self.hparams.limit,
                        # use_filename_as_label=True,
                )


                if sum(self.hparams.train_val_test_split) > len(self.dataset):
                    raise RuntimeError(
                        f"Dataset (len={len(self.dataset)}) too short for requested splits ({self.hparams.train_val_test_split})."
                    )

                self.alphabet = get_alphabet_from_dataset( self.dataset )
                self.alphabet_mapper = AlphabetMapper( self.alphabet )


                transform = transforms.Compose([
                    Carbune2020(target_length=512),
                    DictToTensor(
                        channel_names=[
                            "x", "y",
                            "x_unit", "y_unit",
                            "sin_theta", "cos_theta",
                            "pen_down","stroke_pos","n"
                        ],
                        unwrap_theta=True
                    ),
                    CharactersToIndices(self.alphabet),
                ])


                self.dataset.transform = transform


            else:
                raise ValueError('`transform` set to non-existent value')

            self.number_of_channels = get_number_of_channels_from_dataset( self.dataset )

            self.data_train, self.data_val, self.data_test = random_split(
                dataset=self.dataset,
                lengths=self.hparams.train_val_test_split,
                generator=torch.Generator().manual_seed(42),
            )
            
    def train_dataloader(self) -> DataLoader[Any]:

        return DataLoader(
            dataset=self.data_train,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=True,
            collate_fn=ctc_loss_collator,
        )

    def val_dataloader(self) -> DataLoader[Any]:

        return DataLoader(
            dataset=self.data_val,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=ctc_loss_collator,
        )

    def test_dataloader(self) -> DataLoader[Any]:

        return DataLoader(
            dataset=self.data_test,
            batch_size=self.batch_size_per_device,
            num_workers=self.hparams.num_workers,
            pin_memory=self.hparams.pin_memory,
            shuffle=False,
            collate_fn=ctc_loss_collator,
        )

# # -*- coding: utf-8 -*-
# from __future__ import annotations

# from typing import Any, Dict, Optional, Tuple, List
# from pathlib import Path

# import torch
# from lightning import LightningDataModule
# from torch.utils.data import DataLoader, random_split

# # 프로젝트 모듈
# from src.data.online_handwriting_datasets import (
#     Own_Dataset,
#     Own_JSON_Dataset,
#     get_alphabet_from_dataset,
#     get_number_of_channels_from_dataset,
# )
# from src.data.transforms import Carbune2020, DictToTensor, CharactersToIndices
# from src.data.collate_functions import ctc_loss_collator


# class IAMOnDBDataModule(LightningDataModule):
#     """
#     CSV/JSON 공용 DataModule
#     - data_format: "csv" | "json"
#     - data_dir 구조: 하위에 *.csv 또는 *.json 파일들 존재
#     - 파일명은 "<idx>_<label>.<ext>" 규칙 권장
#     """

#     def __init__(
#         self,
#         data_dir: str = "data/",
#         train_val_test_split: Tuple[int, int, int] = (2672370, 296930, 0),
#         batch_size: int = 64,
#         num_workers: int = 4,
#         limit: int = -1,
#         pin_memory: bool = True,
#         transform: str = "carbune2020_xytn",
#         data_format: str = "json",   # ← CSV/JSON 선택
#     ) -> None:
#         super().__init__()
#         self.save_hyperparameters(logger=False)

#         self.data_train = None
#         self.data_val = None
#         self.data_test = None

#         self.dataset = None
#         self.alphabet = None
#         self.alphabet_mapper = None

#     @property
#     def batch_size_per_device(self) -> int:
#         return self.hparams.batch_size

#     def _build_base_dataset(self):
#         root = Path(self.hparams.data_dir)

#         if self.hparams.data_format.lower() == "json":
#             base = Own_JSON_Dataset(path=root, transform=None, use_filename_as_label=True, mode="train")
#         else:
#             base = Own_Dataset(path=root, transform=None, use_filename_as_label=True, mode="train")

#         if self.hparams.limit and self.hparams.limit > 0:
#             base.data = base.data[: int(self.hparams.limit)]
#         return base

#    # 기존: CharactersToIndices(None)를 만들어서 반환 ⇒ 삭제
#     def _build_transforms(self):
#         if self.hparams.transform != "carbune2020_xytn":
#             raise ValueError("Only 'carbune2020_xytn' is supported in this configuration.")
#         # 마지막 CharactersToIndices는 여기서 만들지 않습니다.
#         tfs = [
#             Carbune2020(target_length=512),
#             DictToTensor(
#                 channel_names=[
#                     "x","y",
#                     "x_unit","y_unit",
#                     "sin_theta","cos_theta",
#                     "pen_down","stroke_pos","n",
#                 ],
#                 unwrap_theta=True,
#             ),
#         ]
#         return tfs


#     def setup(self, stage: Optional[str] = None) -> None:
#         if self.dataset is not None:
#             return

#         base = self._build_base_dataset()
#         self.dataset = base

#         # 1) alphabet 구성
#         self.alphabet = get_alphabet_from_dataset(self.dataset)

#         # 2) 변환 구성 (마지막에 CharactersToIndices(alphabet) 추가)
#         tfs = self._build_transforms()
#         tfs.append(CharactersToIndices(self.alphabet))  # ← 여기서 생성

#         class _Compose:
#             def __init__(self, tfs): self.tfs = tfs
#             def __call__(self, sample):
#                 for tf in self.tfs:
#                     sample = tf(sample)
#                 return sample
#         self.dataset.transform = _Compose(tfs)

#         # 3) number_of_channels 계산 (모델 생성 시 필요)
#         self.number_of_channels = get_number_of_channels_from_dataset(self.dataset)

#         # 4) split
#         n_total = len(self.dataset)
#         n_train, n_val, n_test = self.hparams.train_val_test_split
#         if n_test == 0:
#             n_test = max(0, n_total - n_train - n_val)
#         if (n_train + n_val + n_test) > n_total:
#             ratio = n_total / max(1, (n_train + n_val + n_test))
#             n_train = int(n_train * ratio); n_val = int(n_val * ratio)
#             n_test = n_total - n_train - n_val

#         self.data_train, self.data_val, self.data_test = random_split(
#             self.dataset, [n_train, n_val, n_test],
#             generator=torch.Generator().manual_seed(42),
#         )


#     # dataloaders
#     def train_dataloader(self) -> DataLoader[Any]:
#         return DataLoader(
#             dataset=self.data_train,
#             batch_size=self.batch_size_per_device,
#             num_workers=self.hparams.num_workers,
#             pin_memory=self.hparams.pin_memory,
#             shuffle=True,
#             collate_fn=ctc_loss_collator,
#         )

#     def val_dataloader(self) -> DataLoader[Any]:
#         return DataLoader(
#             dataset=self.data_val,
#             batch_size=self.batch_size_per_device,
#             num_workers=self.hparams.num_workers,
#             pin_memory=self.hparams.pin_memory,
#             shuffle=False,
#             collate_fn=ctc_loss_collator,
#         )

#     def test_dataloader(self) -> DataLoader[Any]:
#         return DataLoader(
#             dataset=self.data_test,
#             batch_size=self.batch_size_per_device,
#             num_workers=self.hparams.num_workers,
#             pin_memory=self.hparams.pin_memory,
#             shuffle=False,
#             collate_fn=ctc_loss_collator,
#         )
