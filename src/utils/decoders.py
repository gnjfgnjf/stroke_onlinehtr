import torch
import math
from collections import defaultdict
import torch.nn.functional as F
from typing import List, Tuple
import heapq
from __future__ import annotations
from typing import List, Tuple, Optional, Dict

try:
    import kenlm  # optional
except Exception:
    kenlm = None

class GreedyCTCDecoder(torch.nn.Module):

    def __init__(self):
        super().__init__()

    def forward(self, log_probabilities: torch.Tensor, alphabet_mapper) -> List[str]:

        probabilities = torch.exp(log_probabilities)

        batch_size = probabilities.shape[1]

        decoded_texts = []

        for i_batch in range(batch_size):
            p = probabilities[:, i_batch, :]
            indices = torch.argmax(p, dim=1)
            indices = torch.unique_consecutive(indices, dim=-1)
            indices = [i for i in indices if i != alphabet_mapper.BLANK_INDEX]
            joined = "".join([alphabet_mapper.index_to_character(i) for i in indices])
            decoded_texts.append(joined)

        return decoded_texts



class MixedBeamCTCDecoder(torch.nn.Module):
    """
    CTC beam search + (char LM, optional word LM, char-class prior)
    """
    def __init__(
        self,
        alphabet_mapper,
        beam_size: int = 16,
        blank_index: int = 0,
        lm_char_path: Optional[str] = None,
        lm_word_path: Optional[str] = None,
        alpha_char: float = 0.6,   # char LM weight
        gamma_word: float = 0.4,   # word LM weight
        delta_cls: float  = 0.2,   # char-class weight
        apply_word_lm: bool = True,
        word_boundary: str = " ",  # space as boundary
        class_bonus: Optional[Dict[str, float]] = None,
    ):
        super().__init__()
        self.alphabet_mapper = alphabet_mapper
        self.beam_size = beam_size
        self.blank = blank_index
        self.word_boundary = word_boundary

        # LMs (optional)
        self.char_lm = kenlm.Model(lm_char_path) if (kenlm and lm_char_path) else None
        self.word_lm = kenlm.Model(lm_word_path) if (kenlm and lm_word_path and apply_word_lm) else None

        self.alpha_char = alpha_char
        self.gamma_word = gamma_word if self.word_lm else 0.0
        self.delta_cls  = delta_cls

        # class bonus defaults
        default_bonus = {
            "LATIN": 0.0,
            "DIGIT": 0.0,
            "HANGUL": 0.0,
            "SPACE": 0.0,
            "PUNCT": 0.0,
            "ETC": 0.0,
        }
        if class_bonus:
            default_bonus.update(class_bonus)
        self.class_bonus = default_bonus

        # simple class map
        self._class_map = self._build_class_map()

    def _build_class_map(self) -> Dict[str, str]:
        m = {}
        for i, ch in enumerate(self.alphabet_mapper.alphabet_with_blank):
            if i == self.blank:
                m[i] = "ETC"; continue
            c = ch
            if c == " ":
                m[i] = "SPACE"
            elif "0" <= c <= "9":
                m[i] = "DIGIT"
            elif "a" <= c <= "z" or "A" <= c <= "Z":
                m[i] = "LATIN"
            elif "가" <= c <= "힣":
                m[i] = "HANGUL"
            elif c in ".,:;!?-_/+*=()[]{}@#%^&`~'\"\\|":
                m[i] = "PUNCT"
            else:
                m[i] = "ETC"
        return m

    def _char_lm_score(self, text: str) -> float:
        if not self.char_lm:
            return 0.0
        # kenlm returns log10 score; convert to ln
        return math.log(10) * self.char_lm.score(" ".join(list(text)), bos=False, eos=False)

    def _word_lm_score(self, text: str) -> float:
        if not self.word_lm:
            return 0.0
        tokens = [t for t in text.split(self.word_boundary) if t]
        if not tokens:
            return 0.0
        return math.log(10) * self.word_lm.score(" ".join(tokens), bos=False, eos=False)

    def _class_score(self, prev_class: Optional[str], new_class: str) -> float:
        # 간단한 전이 보정: 동일 클래스 지속 시 작은 보너스
        bonus = self.class_bonus.get(new_class, 0.0)
        if prev_class and prev_class == new_class:
            bonus += 0.05
        # 숫자→숫자, 라틴→라틴 가산, 이질 전이는 보너스 없음(필요시 패널티 추가)
        return bonus

    @torch.no_grad()
    # def forward(self, log_probs: torch.Tensor) -> List[str]:
    def forward(self, log_probs: torch.Tensor, alphabet_mapper=None) -> List[str]:
        """
        log_probs: (T, B, C) log-softmaxed
        """
        T, B, C = log_probs.shape
        out = []

        for b in range(B):
            # beam elements: (neg_score, text, last_char_idx, last_class)
            beams = [(0.0, "", self.blank, None)]
            for t in range(T):
                lp = log_probs[t, b]  # (C,)
                next_beams = []

                for score, text, last_idx, last_cls in beams:
                    # blank stay
                    nb = score - float(lp[self.blank].item())
                    next_beams.append((nb, text, self.blank, last_cls))

                    # expand characters
                    topk = torch.topk(lp, k=min(C, self.beam_size)).indices.tolist()
                    for idx in topk:
                        if idx == self.blank:
                            continue
                        ch = self.alphabet_mapper.index_to_character(idx)
                        new_text = text

                        # collapse repeat per CTC rule
                        if not (idx == last_idx):
                            new_text += ch

                        # base prob
                        base = -float(lp[idx].item())

                        # LM scores
                        s_char = -self.alpha_char * self._char_lm_score(new_text) if self.alpha_char > 0 else 0.0
                        s_word = -self.gamma_word * self._word_lm_score(new_text) if self.gamma_word > 0 else 0.0

                        # class score
                        cls = self._class_map.get(idx, "ETC")
                        s_cls = -self.delta_cls * self._class_score(last_cls, cls) if self.delta_cls > 0 else 0.0

                        total = score + base + s_char + s_word + s_cls
                        next_beams.append((total, new_text, idx, cls))

                # prune
                next_beams.sort(key=lambda x: x[0])
                beams = next_beams[: self.beam_size]

            best = min(beams, key=lambda x: x[0])
            out.append(best[1])
        return out
