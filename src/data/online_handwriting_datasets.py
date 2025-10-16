from typing import List, Optional
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from torch.utils.data import Dataset

class Own_Dataset(Dataset):


    LENGTH = 1

    def __init__(
        self,
        path: Path,
        transform=None,
        use_filename_as_label: Optional[bool] = None,
        files: Optional[List[Path]] = None,
        mode: str = "auto",
    ) -> None:
        self.path = path
        self.transform = transform
        self.files = files

        # 모드 자동/강제 결정
        if mode not in {"auto", "train", "inference"}:
            raise ValueError("mode must be one of {'auto', 'train', 'inference'}")

        if mode == "auto":
            resolved_mode = "inference" if (self.files and len(self.files) > 0) else "train"
        else:
            resolved_mode = mode
        self.mode = resolved_mode

        # 레이블 사용 여부 자동/강제 결정
        if use_filename_as_label is None:
            self.use_filename_as_label = (self.mode == "train")
        else:
            self.use_filename_as_label = use_filename_as_label

        self.data = self.load_data()

    def load_data(self) -> List[dict]:
        result = []

        # 파일 소스 선택
        if self.mode == "inference" and self.files:
            files = list(self.files)
        else:
            files = sorted(list(self.path.rglob("*.csv")), key=lambda f: f.stem)

        for f in files:
            sample_name = f.name.replace(".csv", "")

            if self.use_filename_as_label:
                # 파일명: "<index>_<label>.csv" 형식 기대
                if "_" not in sample_name:
                    raise ValueError(f"{sample_name} : 파일 이름 형식 불일치 (예: '0_가.csv')")
                _, label = sample_name.split("_", 1)
            else:
                label = ""  # 추론 시

            df = pd.read_csv(f)

            result.append(
                {
                    "x": df["x"].to_numpy(),
                    "y": df["y"].to_numpy(),
                    "t": df["t"].to_numpy() if "t" in df.columns else np.zeros(len(df)),
                    "stroke_nr": df["stroke_nr"].to_numpy(),
                    "label": label,
                    "sample_name": sample_name,
                }
            )

        return result

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx) -> dict:
        sample = self.data[idx]
        sample_name = sample["sample_name"]
        if self.transform:
            sample = self.transform(sample)
        sample["sample_name"] = sample_name
        return sample

    def plot_sample_to_image_file(self, sample_index: int, file_path: Path) -> None:
        sample = self[sample_index]
        plt.figure()
        plt.scatter(
            sample["x"],
            sample["y"],
            c=sample["stroke_nr"],
            s=1,
            cmap=matplotlib.colormaps.get_cmap("Set1"),
        )
        plt.title(f"{sample['sample_name']}: {sample['label']}")
        plt.gca().set_aspect("equal")
        plt.savefig(file_path)
        plt.close()

def get_alphabet_from_dataset(dataset: Dataset) -> List[str]:
    alphabet = []
    for sample in dataset:
        for letter in sample["label"]:
            alphabet.append(letter)
    alphabet = sorted(set(alphabet))
    return alphabet

def get_number_of_channels_from_dataset(dataset: Dataset) -> int:
    for sample in dataset:
        if "input" in sample:
            return sample["input"].shape[-1]
        if "ink" in sample:
            return sample["ink"].shape[-1]
    raise ValueError("No suitable feature field found in dataset sample (expected 'input' or 'ink').")


# # -*- coding: utf-8 -*-
# from __future__ import annotations

# from typing import List, Optional, Iterable, Tuple
# from pathlib import Path
# import json
# import pandas as pd
# import numpy as np
# from torch.utils.data import Dataset


# def _parse_label_from_filename(stem: str) -> Tuple[str, str]:
#     """
#     파일명에서 라벨 추출: "123_가.csv" / "123_가.json" → ("123", "가")
#     """
#     if "_" not in stem:
#         raise ValueError(f"Filename must be '<idx>_<label>.<ext>': {stem}")
#     idx, label = stem.split("_", 1)
#     return idx, label


# # ---------------------------------------------------------------------
# # CSV Dataset
# # ---------------------------------------------------------------------
# class Own_Dataset(Dataset):
#     """
#     CSV 기반 Online Handwriting Dataset
#     반환 딕셔너리 키:
#       - x: np.float32 (T,)
#       - y: np.float32 (T,)
#       - t: np.float32 (T,)  (없으면 0 벡터)
#       - stroke_nr: np.int32 (T,)
#       - label: str
#       - sample_name: str (확장자 제외 파일명)
#     """

#     LENGTH = 1

#     def __init__(
#         self,
#         path: Path,
#         transform=None,
#         use_filename_as_label: Optional[bool] = None,
#         files: Optional[List[Path]] = None,
#         mode: str = "auto",
#     ) -> None:
#         self.path = Path(path)
#         self.transform = transform
#         self.files = files

#         if mode not in {"auto", "train", "inference"}:
#             raise ValueError("mode must be one of {'auto','train','inference'}")
#         self.mode = "inference" if (mode == "auto" and self.files) else ("train" if mode == "auto" else mode)

#         if use_filename_as_label is None:
#             self.use_filename_as_label = (self.mode == "train")
#         else:
#             self.use_filename_as_label = use_filename_as_label

#         self.data = self._load_data_csv()

#     # --- CSV 로딩 ---
#     @staticmethod
#     def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
#         cols = [c.strip().lower() for c in df.columns]
#         df = df.copy()
#         df.columns = cols
#         if "stroke" in df.columns and "stroke_nr" not in df.columns:
#             df = df.rename(columns={"stroke": "stroke_nr"})
#         if "time" in df.columns and "t" not in df.columns:
#             df = df.rename(columns={"time": "t"})
#         return df

#     @staticmethod
#     def _to_numpy_1d(a: Iterable, dtype) -> np.ndarray:
#         arr = np.asarray(list(a), dtype=dtype)
#         return arr.reshape(-1)

#     def _read_csv_one(self, p: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
#         df = pd.read_csv(p)
#         df = self._standardize_columns(df)

#         if not {"x", "y"}.issubset(df.columns):
#             raise ValueError(f"CSV missing required columns x,y: {p}")

#         x = self._to_numpy_1d(df.get("x", []), np.float32)
#         y = self._to_numpy_1d(df.get("y", []), np.float32)
#         t = self._to_numpy_1d(df.get("t", np.zeros(len(x))), np.float32)
#         s = self._to_numpy_1d(df.get("stroke_nr", np.zeros(len(x))), np.int32)

#         T = min(len(x), len(y), len(t), len(s))
#         return x[:T], y[:T], t[:T], s[:T]

#     def _load_data_csv(self) -> List[dict]:
#         if self.mode == "inference" and self.files:
#             files = list(self.files)
#         else:
#             files = sorted(self.path.rglob("*.csv"), key=lambda f: f.stem)

#         result: List[dict] = []
#         for f in files:
#             sample_name = f.stem
#             _, label = _parse_label_from_filename(sample_name) if self.use_filename_as_label else ("", "")
#             x, y, t, s = self._read_csv_one(f)
#             result.append(
#                 {
#                     "x": x,
#                     "y": y,
#                     "t": t,
#                     "stroke_nr": s,
#                     "label": label,
#                     "sample_name": sample_name,
#                 }
#             )
#         return result

#     def __len__(self) -> int:
#         return len(self.data)

#     def __getitem__(self, idx: int) -> dict:
#         sample = self.data[idx]
#         sample_name = sample["sample_name"]
#         if self.transform:
#             sample = self.transform(sample)
#         sample["sample_name"] = sample_name
#         return sample


# # ---------------------------------------------------------------------
# # JSON Dataset
# # ---------------------------------------------------------------------
# class Own_JSON_Dataset(Dataset):
#     """
#     JSON 기반 Online Handwriting Dataset
#     지원 스키마:
#       1) 포인트 배열:
#          [
#            {"x":..., "y":..., "t":..., "stroke_nr":...},
#            ...
#          ]
#       2) 배열형 필드:
#          {"x":[...], "y":[...], "t":[...], "stroke_nr":[...]}

#     반환 딕셔너리 키: Own_Dataset과 동일
#     """

#     LENGTH = 1

#     def __init__(
#         self,
#         path: Path,
#         transform=None,
#         use_filename_as_label: Optional[bool] = None,
#         files: Optional[List[Path]] = None,
#         mode: str = "auto",
#     ) -> None:
#         self.path = Path(path)
#         self.transform = transform
#         self.files = files

#         if mode not in {"auto", "train", "inference"}:
#             raise ValueError("mode must be one of {'auto','train','inference'}")
#         self.mode = "inference" if (mode == "auto" and self.files) else ("train" if mode == "auto" else mode)

#         if use_filename_as_label is None:
#             self.use_filename_as_label = (self.mode == "train")
#         else:
#             self.use_filename_as_label = use_filename_as_label

#         self.data = self._load_data_json()

#     @staticmethod
#     def _to_np_1d(seq, dtype, length_hint: int | None = None) -> np.ndarray:
#         if seq is None and length_hint is not None:
#             return np.zeros(length_hint, dtype=dtype)
#         arr = np.asarray(seq if seq is not None else [], dtype=dtype)
#         return arr.reshape(-1)

#     def _read_json_one(self, p: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
#         with open(p, "r", encoding="utf-8") as f:
#             obj = json.load(f)

#         # case 1: list of point dicts
#         if isinstance(obj, list):
#             xs, ys, ts, ss = [], [], [], []
#             for it in obj:
#                 xs.append(float(it.get("x", 0.0)))
#                 ys.append(float(it.get("y", 0.0)))
#                 ts.append(float(it.get("t", 0.0)))
#                 ss.append(int(it.get("stroke_nr", 0)))
#             x = np.asarray(xs, dtype=np.float32)
#             y = np.asarray(ys, dtype=np.float32)
#             t = np.asarray(ts, dtype=np.float32)
#             s = np.asarray(ss, dtype=np.int32)
#             T = min(len(x), len(y), len(t), len(s))
#             return x[:T], y[:T], t[:T], s[:T]

#         # case 2: dict of arrays
#         if isinstance(obj, dict):
#             x = self._to_np_1d(obj.get("x"), np.float32)
#             y = self._to_np_1d(obj.get("y"), np.float32)
#             T = min(len(x), len(y)) if len(x) and len(y) else max(len(x), len(y))
#             t = self._to_np_1d(obj.get("t"), np.float32, length_hint=T)
#             s = self._to_np_1d(obj.get("stroke_nr"), np.int32, length_hint=T)
#             T = min(len(x), len(y), len(t), len(s))
#             return x[:T], y[:T], t[:T], s[:T]

#         raise ValueError(f"Unsupported JSON schema: {p}")

#     def _load_data_json(self) -> List[dict]:
#         if self.mode == "inference" and self.files:
#             files = list(self.files)
#         else:
#             files = sorted(self.path.rglob("*.json"), key=lambda f: f.stem)

#         result: List[dict] = []
#         for f in files:
#             sample_name = f.stem
#             _, label = _parse_label_from_filename(sample_name) if self.use_filename_as_label else ("", "")
#             x, y, t, s = self._read_json_one(f)
#             result.append(
#                 {
#                     "x": x,
#                     "y": y,
#                     "t": t,
#                     "stroke_nr": s,
#                     "label": label,
#                     "sample_name": sample_name,
#                 }
#             )
#         return result

#     def __len__(self) -> int:
#         return len(self.data)

#     def __getitem__(self, idx: int) -> dict:
#         sample = self.data[idx]
#         sample_name = sample["sample_name"]
#         if self.transform:
#             sample = self.transform(sample)
#         sample["sample_name"] = sample_name
#         return sample


# # ---------------------------------------------------------------------
# # Utilities
# # ---------------------------------------------------------------------
# def get_alphabet_from_dataset(dataset: Dataset) -> List[str]:
#     """
#     Dataset 순회로 라벨 문자열에서 알파벳 집합을 구성.
#     CharactersToIndices 이전 단계에서 호출됨.
#     """
#     alphabet: List[str] = []
#     for sample in dataset:
#         label: str = sample.get("label", "")
#         if label:
#             alphabet.extend(list(label))
#     return sorted(set(alphabet))


# def get_number_of_channels_from_dataset(dataset: Dataset) -> int:
#     """
#     Transform 이후 샘플에서 채널 수 확인.
#     """
#     for sample in dataset:
#         if "input" in sample and hasattr(sample["input"], "shape"):
#             return int(sample["input"].shape[-1])
#         if "ink" in sample and hasattr(sample["ink"], "shape"):
#             return int(sample["ink"].shape[-1])
#     raise ValueError("No feature tensor found in sample (expected 'input' or 'ink').")
