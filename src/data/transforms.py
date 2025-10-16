import os
import torch
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from src.data.tokenisers import AlphabetMapper

log_file_path = "log.txt"
log_dir = os.path.dirname(log_file_path)
if log_dir:
    os.makedirs(log_dir, exist_ok=True)
logger = open(log_file_path, "w", encoding="utf-8")


class TwoChannels(object):
    def __init__(self):
        pass

    def __call__(self, sample):
        x = sample['x']
        y = sample['y']
        ink = np.vstack([x, y]).T
        label = sample['label']
        return {
            'ink': torch.from_numpy(ink).float(),
            'label': label,
        }


class DictToTensor(object):
    def __init__(self, channel_names: list, unwrap_theta: bool = False, enable_logging: bool = False):
        self.channel_names = channel_names
        self.unwrap_theta = unwrap_theta
        self.enable_logging = bool(enable_logging)

    @staticmethod
    def _get_stroke_id(sample: dict):
        if 'stroke_id' in sample:
            return np.asarray(sample['stroke_id'], dtype=np.int32)
        if 'stroke_nr' in sample:
            return np.asarray(sample['stroke_nr'], dtype=np.int32)
        n = len(sample['x'])
        return np.zeros(n, dtype=np.int32)

    @staticmethod
    def _central_grad_per_stroke(arr: np.ndarray, stroke_id: np.ndarray):
        out = np.zeros_like(arr, dtype=np.float32)
        for sid in np.unique(stroke_id):
            idx = (stroke_id == sid)
            if idx.sum() == 1:
                out[idx] = 0.0
                continue
            g = np.gradient(arr[idx]).astype(np.float32)
            ii = np.where(idx)[0]
            g[0] = 0.0
            g[-1] = 0.0
            out[ii] = g
        return out

    def __call__(self, sample: dict) -> dict:
        if self.enable_logging:
            logger.write(f"\n***[DictToTensor] sample_name: {sample.get('sample_name', 'unknown')}\n")
            logger.write(f" - Channels requested: {self.channel_names}\n")

        x = np.asarray(sample['x'], dtype=np.float32)
        y = np.asarray(sample['y'], dtype=np.float32)
        stroke_id = self._get_stroke_id(sample)

        need_dxdy = any(ch in self.channel_names for ch in ('dx', 'dy', 'x_unit', 'y_unit', 'theta', 'sin_theta', 'cos_theta'))
        if need_dxdy:
            dx = self._central_grad_per_stroke(x, stroke_id)
            dy = self._central_grad_per_stroke(y, stroke_id)
            norm = np.sqrt(dx**2 + dy**2) + 1e-8

        if 'dx' in self.channel_names:
            sample['dx'] = dx
        if 'dy' in self.channel_names:
            sample['dy'] = dy
        if 'x_unit' in self.channel_names:
            sample['x_unit'] = dx / norm
        if 'y_unit' in self.channel_names:
            sample['y_unit'] = dy / norm

        if any(ch in self.channel_names for ch in ('theta', 'sin_theta', 'cos_theta')):
            theta = np.arctan2(dy, dx).astype(np.float32)
            if self.unwrap_theta:
                th_out = np.zeros_like(theta, dtype=np.float32)
                for sid in np.unique(stroke_id):
                    idx = (stroke_id == sid)
                    th_out[idx] = np.unwrap(theta[idx])
                theta = th_out
            if 'theta' in self.channel_names:
                sample['theta'] = theta
            if 'sin_theta' in self.channel_names:
                sample['sin_theta'] = np.sin(theta).astype(np.float32)
            if 'cos_theta' in self.channel_names:
                sample['cos_theta'] = np.cos(theta).astype(np.float32)

        stroke_pos = np.zeros_like(x, dtype=np.float32)
        for sid in np.unique(stroke_id):
            idx = (stroke_id == sid)
            if idx.sum() <= 1:
                continue
            xx, yy = x[idx], y[idx]
            d = np.sqrt(np.diff(xx, prepend=xx[0])**2 + np.diff(yy, prepend=yy[0])**2)
            s = np.cumsum(d)
            if s[-1] > 1e-8:
                stroke_pos[idx] = (s / s[-1]).astype(np.float32)
            else:
                stroke_pos[idx] = 0.0
        sample['stroke_pos'] = stroke_pos

        missing = [ch for ch in self.channel_names if ch not in sample]
        if missing:
            avail = list(sample.keys())
            raise KeyError(f"[DictToTensor] Requested channels missing: {missing}. Available: {avail}")

        for ch in self.channel_names:
            v = np.asarray(sample[ch])
            if self.enable_logging:
                logger.write(f" - {ch}: shape={v.shape}, mean={np.mean(v):.4f}, std={np.std(v):.4f}\n")

        ink = np.vstack([np.asarray(sample[ch], dtype=np.float32) for ch in self.channel_names]).T
        logger.write(f" - Final ink shape: {ink.shape}\n")
        logger.write(f" - ink sample (first 5 rows):\n{ink[:5]}\n")

        return {
            'ink': torch.from_numpy(ink).float(),
            'label': sample['label'],
        }


class CharactersToIndices(object):
    def __init__(self, alphabet: list):
        self.alphabet = alphabet
        self.alphabet_mapper = AlphabetMapper(alphabet)

    def __call__(self, sample: dict) -> dict:
        label_str = sample['label']
        label_encoded = [self.alphabet_mapper.character_to_index(c) for c in label_str]

        if len(label_str) < 5:
            try:
                logger.write(f"[LabelEncode] '{label_str}' → {label_encoded}\n")
            except Exception:
                pass

        sample['label'] = torch.tensor(label_encoded, dtype=torch.long)
        sample['label_lengths'] = torch.tensor(len(label_encoded), dtype=torch.long)
        sample['label_str'] = label_str
        return sample


# class Carbune2020:
#     def __init__(self, target_length: int = 16, eps: float = 1e-8):
#         self.target_length = target_length
#         self.eps = eps

#     def __call__(self, sample: dict) -> dict:
#         df = pd.DataFrame({
#             'x': sample['x'],
#             'y': sample['y'],
#             'stroke_nr': sample['stroke_nr'],
#         })

#         df['x'] = df['x'] - df['x'].min()
#         df['y'] = df['y'] - df['y'].min()
#         scale = float(max(df['x'].max(), df['y'].max(), self.eps))
#         df['x'] = (df['x'] / scale).astype(np.float32)
#         df['y'] = (df['y'] / scale).astype(np.float32)

#         groups = list(df.groupby('stroke_nr', sort=False))
#         per = []
#         total_L = 0.0

#         for sid, g in groups:
#             gx = g['x'].to_numpy(dtype=np.float32)
#             gy = g['y'].to_numpy(dtype=np.float32)
#             dx = np.diff(gx, prepend=gx[0])
#             # dy = np.diff(gy, prependgy[0])  
#             dy = np.diff(gy, prepend=gy[0])

#             s = np.cumsum(np.sqrt(dx**2 + dy**2)).astype(np.float32)
#             if s.size:
#                 s[0] = 0.0

#             if s.size > 1:
#                 keep = np.ones_like(s, dtype=bool)
#                 keep[1:] = (np.diff(s) > self.eps)
#                 if keep.sum() < s.size:
#                     s = s[keep]
#                     gx = gx[keep]
#                     gy = gy[keep]

#             L = float(s[-1]) if s.size > 0 else 0.0
#             per.append((int(sid), gx, gy, s, L))
#             total_L += L

#         if total_L < self.eps or len(per) == 0:
#             n = self.target_length
#             if len(df) > 0:
#                 x0 = df['x'].iloc[0]
#                 y0 = df['y'].iloc[0]
#                 s0 = int(df['stroke_nr'].iloc[0])
#             else:
#                 x0, y0, s0 = 0.0, 0.0, 0
#             x_new = np.full(n, x0, dtype=np.float32)
#             y_new = np.full(n, y0, dtype=np.float32)
#             stroke_new = np.full(n, s0, dtype=np.int32)
#         else:
#             alloc = []
#             for sid, gx, gy, s, L in per:
#                 n_i = max(2, int(round(self.target_length * (L / total_L)))) if L > self.eps else 2
#                 alloc.append((sid, gx, gy, s, L, n_i))
#             diff = self.target_length - sum(a[-1] for a in alloc)
#             if diff != 0:
#                 sid, gx, gy, s, L, n_last = alloc[-1]
#                 alloc[-1] = (sid, gx, gy, s, L, n_last + diff)

#             xs, ys, sids = [], [], []
#             for sid, gx, gy, s, L, n_i in alloc: 
#                 if (s.size < 2) or (L <= self.eps):
#                     xs_i = np.full(n_i, gx[0], dtype=np.float32)
#                     ys_i = np.full(n_i, gy[0], dtype=np.float32)
#                 else:
#                     grid = np.linspace(0.0, L, n_i, dtype=np.float32)
#                     fx = interp1d(s, gx, kind='linear', bounds_error=False, fill_value=(gx[0], gx[-1]))
#                     fy = interp1d(s, gy, kind='linear', bounds_error=False, fill_value=(gy[0], gy[-1]))
#                     xs_i = fx(grid).astype(np.float32)
#                     ys_i = fy(grid).astype(np.float32)

#                 xs.append(xs_i)
#                 ys.append(ys_i)
#                 sids.append(np.full(n_i, sid, dtype=np.int32))

#             x_new = np.concatenate(xs, dtype=np.float32)
#             y_new = np.concatenate(ys, dtype=np.float32)
#             stroke_new = np.concatenate(sids, dtype=np.int32)

#         dx = np.diff(x_new, prepend=x_new[0])
#         dy = np.diff(y_new, prepend=y_new[0])
#         norm = np.sqrt(dx**2 + dy**2) + self.eps
#         x_unit = (dx / norm).astype(np.float32)
#         y_unit = (dy / norm).astype(np.float32)
#         theta = np.arctan2(dy, dx).astype(np.float32)

#         pen_down = np.zeros_like(x_new, dtype=np.float32)
#         pen_down[1:] = (stroke_new[1:] == stroke_new[:-1]).astype(np.float32)

#         n_ch = np.zeros_like(x_new, dtype=np.float32)
#         n_ch[0] = 1.0
#         n_ch[1:] = (stroke_new[1:] != stroke_new[:-1]).astype(np.float32)

#         stroke_pos = np.zeros_like(x_new, dtype=np.float32)
#         for sid in np.unique(stroke_new):
#             idx = (stroke_new == sid)
#             cnt = int(idx.sum())
#             if cnt > 1:
#                 xx = x_new[idx]; yy = y_new[idx]
#                 d = np.sqrt(np.diff(xx, prepend=xx[0])**2 + np.diff(yy, prepend=yy[0])**2)
#                 s_local = np.cumsum(d)
#                 if s_local[-1] > self.eps:
#                     stroke_pos[idx] = (s_local / s_local[-1]).astype(np.float32)

#         return {
#             'sample_name': sample['sample_name'],
#             'x': x_new,
#             'y': y_new,
#             'stroke_id': stroke_new,
#             'theta': theta,
#             'x_unit': x_unit,
#             'y_unit': y_unit,
#             'pen_down': pen_down,
#             'n': n_ch,
#             'stroke_pos': stroke_pos,
#             'label': sample['label'],
#         }


# import numpy as np
# import pandas as pd
# from scipy.interpolate import interp1d


class Carbune2020:

    def __init__(self, target_length: int = 128, eps: float = 1e-8, bump_target_if_needed: bool = True):
        self.target_length = int(target_length)
        self.eps = float(eps)
        self.bump_target_if_needed = bool(bump_target_if_needed)   

    # ---- utils ----

    @staticmethod
    def _safe_linspace(start: float, stop: float, num: int, eps: float = 1e-6) -> np.ndarray:
        num = int(num)
        if num <= 0:
            return np.empty((0,), dtype=np.float32)
        if num == 1:
            return np.array([start], dtype=np.float32)
        if not np.isfinite(stop) or stop <= start:
            stop = start + eps
        return np.linspace(start, stop, num, dtype=np.float32)

    @staticmethod
    def _central_grad_per_stroke(arr: np.ndarray, sid: np.ndarray) -> np.ndarray:
        out = np.zeros_like(arr, dtype=np.float32)
        for s in np.unique(sid):
            idx = (sid == s)
            if idx.sum() <= 1:
                continue
            g = np.gradient(arr[idx]).astype(np.float32)
            ii = np.where(idx)[0]
            g[0] = 0.0
            g[-1] = 0.0
            out[ii] = g
        return out

    @staticmethod
    def _make_strictly_increasing(s: np.ndarray, eps: float) -> np.ndarray:
        if s.size <= 1:
            return s.astype(np.float32, copy=False)
        out = s.astype(np.float64, copy=True)
        if not np.isfinite(out[0]):
            out[0] = 0.0
        for i in range(1, out.size):
            v = out[i]
            if not np.isfinite(v):
                v = out[i - 1]
            if v <= out[i - 1] + eps:
                v = out[i - 1] + eps
            out[i] = v
        return out.astype(np.float32)

    @staticmethod
    def _allocate_counts_per_stroke(lengths: np.ndarray, target: int, min_pts: int = 1) -> np.ndarray:
        k = len(lengths)
        base = np.full(k, min_pts, dtype=int)
        leftover = int(target) - int(base.sum())
        if leftover < 0:
            return None

        if float(lengths.sum()) <= 0.0:
            add = np.zeros(k, dtype=int)
            i = 0
            while leftover > 0:
                add[i % k] += 1
                leftover -= 1
                i += 1
            n = base + add
            assert int(n.sum()) == target
            return n

        raw = lengths / max(float(lengths.sum()), 1e-8) * leftover
        floor = np.floor(raw).astype(int)
        frac = raw - floor
        n = base + floor
        diff = leftover - int(floor.sum())
        if diff > 0:
            for idx in np.argsort(frac)[::-1][:diff]:
                n[idx] += 1
        n = np.maximum(n, min_pts)
        assert int(n.sum()) == target
        return n

    # ---- main ----

    def __call__(self, sample: dict) -> dict:
        df = pd.DataFrame({
            "x": sample["x"],
            "y": sample["y"],
            "stroke_nr": sample["stroke_nr"],
        })

        if len(df) > 0:
            df["x"] = df["x"] - df["x"].min()
            df["y"] = df["y"] - df["y"].min()
            scale = float(max(df["x"].max(), df["y"].max(), self.eps))
            df["x"] = (df["x"] / scale).astype(np.float32)
            df["y"] = (df["y"] / scale).astype(np.float32)
        else:
            T = max(self.target_length, 1)
            return {
                "sample_name": sample.get("sample_name", ""),
                "x": np.zeros(T, dtype=np.float32),
                "y": np.zeros(T, dtype=np.float32),
                "stroke_id": np.zeros(T, dtype=np.int32),
                "theta": np.zeros(T, dtype=np.float32),
                "x_unit": np.zeros(T, dtype=np.float32),
                "y_unit": np.zeros(T, dtype=np.float32),
                "pen_down": np.zeros(T, dtype=np.float32),
                "n": np.linspace(0.0, 1.0, T, dtype=np.float32),
                "stroke_pos": np.zeros(T, dtype=np.float32),
                "label": sample.get("label", ""),
            }

        per = []
        total_L_raw = 0.0
        for s, g in df.groupby("stroke_nr", sort=False):
            gx = g["x"].to_numpy(dtype=np.float32)
            gy = g["y"].to_numpy(dtype=np.float32)

            dx = np.diff(gx, prepend=gx[0])
            dy = np.diff(gy, prepend=gy[0])
            s_raw = np.cumsum(np.sqrt(dx**2 + dy**2)).astype(np.float32)
            if s_raw.size:
                s_raw[0] = 0.0
            L_raw = float(s_raw[-1]) if s_raw.size > 0 else 0.0

            s_mono = self._make_strictly_increasing(s_raw, self.eps)
            L_mono = float(s_mono[-1]) if s_mono.size > 0 else 0.0

            per.append((int(s), gx, gy, s_mono, L_raw, L_mono))
            total_L_raw += L_raw

        k = len(per)
        target = max(int(self.target_length), k) if self.bump_target_if_needed else int(self.target_length)
        if not self.bump_target_if_needed and k > self.target_length:
            raise ValueError(
                f"[Carbune2020] target_length({self.target_length}) < num_strokes({k}). "
                f"획 삭제 없이는 불가. target_length를 늘리거나 bump_target_if_needed=True로 설정하세요."
            )

        # 분배
        if (total_L_raw < self.eps) or (k == 0):
            Ls = np.zeros(k, dtype=np.float64) if k > 0 else np.array([], dtype=np.float64)
            n_list = self._allocate_counts_per_stroke(Ls, target=target, min_pts=1) if k > 0 else np.array([target], dtype=int)
            xs, ys, sids = [], [], []
            if k == 0:
                xs.append(np.zeros(target, dtype=np.float32))
                ys.append(np.zeros(target, dtype=np.float32))
                sids.append(np.zeros(target, dtype=np.int32))
            else:
                for (sid, gx, gy, s_mono, L_raw, L_mono), n_i in zip(per, n_list.tolist()):
                    xs.append(np.full(n_i, gx[0], dtype=np.float32))
                    ys.append(np.full(n_i, gy[0], dtype=np.float32))
                    sids.append(np.full(n_i, sid, dtype=np.int32))
            x_new = np.concatenate(xs, dtype=np.float32)
            y_new = np.concatenate(ys, dtype=np.float32)
            stroke_new = np.concatenate(sids, dtype=np.int32)

        else:
            L_arr = np.array([L_raw for (_, _, _, _, L_raw, _) in per], dtype=np.float64)
            n_list = self._allocate_counts_per_stroke(L_arr, target=target, min_pts=1)
            if n_list is None:
                raise ValueError("[Carbune2020] 내부 할당 오류: target < #strokes이며 bump 비활성")

            xs, ys, sids = [], [], []
            for (sid, gx, gy, s_mono, L_raw, L_mono), n_i in zip(per, n_list.tolist()):
                n_i = int(n_i)
                if (s_mono.size < 2) or (L_mono <= self.eps):
                    xs_i = np.full(n_i, gx[0], dtype=np.float32)
                    ys_i = np.full(n_i, gy[0], dtype=np.float32)
                else:
                    grid = self._safe_linspace(float(s_mono[0]), float(s_mono[-1]), n_i, eps=self.eps)
                    fx = interp1d(s_mono, gx, kind="linear", bounds_error=False, fill_value=(gx[0], gx[-1]))
                    fy = interp1d(s_mono, gy, kind="linear", bounds_error=False, fill_value=(gy[0], gy[-1]))
                    xs_i = fx(grid).astype(np.float32)
                    ys_i = fy(grid).astype(np.float32)

                xs.append(xs_i)
                ys.append(ys_i)
                sids.append(np.full(n_i, sid, dtype=np.int32))

            x_new = np.concatenate(xs, dtype=np.float32)
            y_new = np.concatenate(ys, dtype=np.float32)
            stroke_new = np.concatenate(sids, dtype=np.int32)

        T = len(x_new)
        assert T == target and np.all(stroke_new >= 0)

        # 파생 채널
        pen_down = np.zeros(T, dtype=np.float32)
        for sid in np.unique(stroke_new):
            idx = (stroke_new == sid)
            if idx.sum() > 1:
                ii = np.where(idx)[0]
                pen_down[ii[1:]] = 1.0

        stroke_pos = np.zeros(T, dtype=np.float32)
        for sid in np.unique(stroke_new):
            idx = (stroke_new == sid)
            n_i = int(idx.sum())
            if n_i > 1:
                xx = x_new[idx]; yy = y_new[idx]
                d = np.sqrt(np.diff(xx, prepend=xx[0])**2 + np.diff(yy, prepend=yy[0])**2)
                s_loc = np.cumsum(d)
                if s_loc[-1] > self.eps:
                    stroke_pos[idx] = (s_loc / s_loc[-1]).astype(np.float32)

        n_ch = np.linspace(0.0, 1.0, T, dtype=np.float32)

        dx = self._central_grad_per_stroke(x_new, stroke_new)
        dy = self._central_grad_per_stroke(y_new, stroke_new)
        norm = np.sqrt(dx**2 + dy**2) + 1e-8
        x_unit = (dx / norm).astype(np.float32)
        y_unit = (dy / norm).astype(np.float32)
        theta = np.arctan2(dy, dx).astype(np.float32)

        return {
            "sample_name": sample.get("sample_name", ""),
            "x": x_new,
            "y": y_new,
            "stroke_id": stroke_new,
            "theta": theta,
            "x_unit": x_unit,
            "y_unit": y_unit,
            "pen_down": pen_down,
            "n": n_ch,
            "stroke_pos": stroke_pos,
            "label": sample.get("label", ""),
        }



def calculate_distance_to_prev_point(df: pd.DataFrame) -> pd.DataFrame:
    distances = []
    stroke_nrs = []
    for stroke_nr, df_grouped in df.groupby('stroke_nr'):
        distance = np.sqrt(df_grouped['x'].diff()**2 + df_grouped['y'].diff()**2).fillna(0.0)
        distances.extend(distance.to_list())
        stroke_nrs.extend([stroke_nr] * len(distance))
    return pd.DataFrame.from_dict({
        'distances': distances,
        'stroke_nr': stroke_nrs,
    })
