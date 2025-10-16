from __future__ import annotations
import os
import glob
import time
import math
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional

import uvicorn
import torch
import numpy as np
# pandas, DataLoader는 더이상 안 씀. 필요하면 주석 해제
# import pandas as pd
# from torch.utils.data import DataLoader
from torchvision import transforms
from fastapi import FastAPI, Request, Query
from fastapi.responses import JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageDraw, ImageFont

# 프로젝트 모듈 (기존 코드 경로 유지)
from src.models.carbune_module import LitModule1
from src.utils.io import load_alphabet, get_best_checkpoint_path
from src.data.tokenisers import AlphabetMapper
from src.data.transforms import Carbune2020, DictToTensor, CharactersToIndices
# from src.data.collate_functions import ctc_loss_collator  # 직접 배치 구성하므로 불필요
# from src.data.online_handwriting_datasets import Own_Dataset                # 불필요
from src.utils.decoders import GreedyCTCDecoder, MixedBeamCTCDecoder

# -----------------------
# 경로/정적 파일
# -----------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = PROJECT_ROOT / "static"
if not STATIC_DIR.exists():
    raise RuntimeError(f"Static dir not found: {STATIC_DIR}")

# CSV/디버그 이미지 저장은 사용안함
# DATA_ROOT = PROJECT_ROOT / "data" / "datasets" / "csv_api"
# DATA_ROOT.mkdir(parents=True, exist_ok=True)
# DEBUG_IMG_ROOT = DATA_ROOT.parent / "debug_images"
# DEBUG_IMG_ROOT.mkdir(parents=True, exist_ok=True)

# -----------------------
# 앱
# -----------------------
app = FastAPI()
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/")
def root():
    return FileResponse(STATIC_DIR / "index_3.html")

# -----------------------
# 모델 로딩
# -----------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_DIRS = {
    "hangul": PROJECT_ROOT / "models" / "mixed_model",   # ← 혼합 모델을 hangul 키로 사용
    "english": PROJECT_ROOT / "models" / "english_word",
    "number": PROJECT_ROOT / "models" / "number",
}
legacy = PROJECT_ROOT / "models" / "korean"
if legacy.exists():
    MODEL_DIRS.setdefault("hangul", legacy)

MODEL_BUNDLES: Dict[str, dict] = {}

# (기존) 모델 로딩 영역 load_bundle() 내부를 이렇게 바꿔줘
def load_bundle(model_key: str) -> dict:
    # 이미 로드된 번들 있으면, 빠진 디코더만 추가 보정
    if model_key in MODEL_BUNDLES:
        b = MODEL_BUNDLES[model_key]
        # 안전장치: greedy
        if "decoder_greedy" not in b or b["decoder_greedy"] is None:
            from src.utils.decoders import GreedyCTCDecoder
            b["decoder_greedy"] = GreedyCTCDecoder()  # 인자 없이
        # 안전장치: mixed
        if "decoder_mixed" not in b or b["decoder_mixed"] is None:
            from src.utils.decoders import MixedBeamCTCDecoder
            b["decoder_mixed"] = MixedBeamCTCDecoder(
                b["mapper"],                 # alphabet_mapper (positional)
                blank_index=0,
                beam_size=16,                # 속도 이슈면 8~12
                lm_char_path="/home/leesoohyun/stroke_ocr/onlinehtr_4/OnlineHTR_origin/kenlm/lm_corpus/char.binary",
                lm_word_path="/home/leesoohyun/stroke_ocr/onlinehtr_4/OnlineHTR_origin/kenlm/lm_corpus/word.binary",
                alpha_char=0.7,
                gamma_word=0.5,
                delta_cls=0.2,
                class_bonus={"DIGIT":0.20, "LATIN":0.15, "HANGUL":0.15, "SPACE":0.05, "PUNCT":0.02},
            )
        return b

    # 없으면 새로 생성
    model_dir = MODEL_DIRS.get(model_key)
    if not model_dir or not model_dir.exists():
        raise FileNotFoundError(f"Model dir not found: {model_dir}")

    ckpt = get_best_checkpoint_path(model_dir / "checkpoints")
    alphabet = load_alphabet(model_dir / "alphabet.json")
    mapper = AlphabetMapper(alphabet)

    model = LitModule1.load_from_checkpoint(ckpt, decoder=None).to(device)
    model.eval()

    transform = transforms.Compose([
        Carbune2020(target_length=512),
        DictToTensor(
            channel_names=["x","y","x_unit","y_unit","sin_theta","cos_theta","pen_down","stroke_pos","n"],
            unwrap_theta=True
        ),
        CharactersToIndices(alphabet),
    ])

    # 디코더들 생성
    from src.utils.decoders import GreedyCTCDecoder, MixedBeamCTCDecoder
    greedy_decoder = GreedyCTCDecoder()  # 인자 없이
    mixed_decoder = MixedBeamCTCDecoder(
        mapper,                 # alphabet_mapper (positional)
        blank_index=0,
        beam_size=16,
        lm_char_path="/home/leesoohyun/stroke_ocr/onlinehtr_4/OnlineHTR_origin/kenlm/lm_corpus/char.binary",
        lm_word_path="/home/leesoohyun/stroke_ocr/onlinehtr_4/OnlineHTR_origin/kenlm/lm_corpus/word.binary",
        alpha_char=0.7,
        gamma_word=0.5,
        delta_cls=0.2,
        class_bonus={"DIGIT":0.20, "LATIN":0.15, "HANGUL":0.15, "SPACE":0.05, "PUNCT":0.02},
    )

    bundle = {
        "model": model,
        "alphabet": alphabet,
        "mapper": mapper,
        "transform": transform,
        "decoder_greedy": greedy_decoder,
        "decoder_mixed": mixed_decoder,
    }
    MODEL_BUNDLES[model_key] = bundle
    return bundle



def _decode_with(bundle, logits, mode: str):
    """mode: 'greedy' | 'mixed'"""
    t0 = time.perf_counter()
    if mode == "greedy":
        out = bundle["decoder_greedy"](logits, bundle["mapper"])
    else:
        out = bundle["decoder_mixed"](logits, bundle["mapper"])
    ms = (time.perf_counter() - t0) * 1000.0
    return (out[0] if out else ""), ms

# -----------------------
# 상태: 문자 리스트 + 활성 병합
# -----------------------
STATE = {
    "characters": [],     # [{"id":int,"strokes":List[List[pt]],"bbox":dict,"prediction":str}]
    "stroke_count": 0,
    "next_char_id": 0,
    "active_idx": None,   # 현재 병합 대상 문자 인덱스
    "last_pt": None,      # {"x":..,"y":..}
    "last_t": None,       # float (sec)
}

# -----------------------
# 유틸
# -----------------------
def stroke_bbox(stroke, pad=6):
    xs = [p["x"] for p in stroke]; ys = [p["y"] for p in stroke]
    return {"min_x": min(xs)-pad, "min_y": min(ys)-pad, "max_x": max(xs)+pad, "max_y": max(ys)+pad}

def merge_bbox(b1, b2):
    return {
        "min_x": min(b1["min_x"], b2["min_x"]),
        "min_y": min(b1["min_y"], b2["min_y"]),
        "max_x": max(b1["max_x"], b2["max_x"]),
        "max_y": max(b1["max_y"], b2["max_y"]),
    }

def bbox_center_x(b): return 0.5 * (b["min_x"] + b["max_x"])
def bbox_center_y(b): return 0.5 * (b["min_y"] + b["max_y"])
def bbox_width(b):  return max(1.0, b["max_x"] - b["min_x"])
def bbox_height(b): return max(1.0, b["max_y"] - b["min_y"])

def vertical_overlap_ratio(b1, b2):
    top = max(b1["min_y"], b2["min_y"])
    bot = min(b1["max_y"], b2["max_y"])
    inter = max(0.0, bot - top)
    ref = max(1.0, min(bbox_height(b1), bbox_height(b2)))
    return inter / ref

def point_distance(p1, p2):
    dx = (p1["x"] - p2["x"]); dy = (p1["y"] - p2["y"])
    return math.hypot(dx, dy)

# -----------------------
# 시공간 병합 규칙(가로 자모 결합 강화)
# -----------------------
def should_merge_to_active(new_stroke, ch, last_pt, last_t, now_t) -> bool:
    if ch is None or last_pt is None or last_t is None:
        return False

    DT_HOLD_BASE = 0.50   # 초
    Y_OVERLAP_MIN = 0.25  # 수직 겹침 최소
    b_old = ch["bbox"]
    b_new = stroke_bbox(new_stroke, pad=0)
    H = bbox_height(b_old)
    W = bbox_width(b_old)
    S = max(H, W)

    dt = float(now_t - last_t)
    p_start = new_stroke[0]
    travel = point_distance(last_pt, p_start) / S
    dy_norm = abs((p_start["y"] - last_pt["y"])) / S
    vo = vertical_overlap_ratio(b_old, b_new)
    y_center_gap = abs(bbox_center_y(b_old) - bbox_center_y(b_new)) / S

    MOVE_HOLD_LOOSE = 1.40
    MOVE_HOLD_TIGHT = 0.50
    move_thr = MOVE_HOLD_TIGHT + (MOVE_HOLD_LOOSE - MOVE_HOLD_TIGHT) * max(0.0, min(1.0, 1.0 - y_center_gap*3.0))
    dt_thr = DT_HOLD_BASE + 0.25 * max(0.0, 1.0 - y_center_gap*4.0)

    cond_y = (vo >= Y_OVERLAP_MIN) or (y_center_gap <= 0.12) or (dy_norm <= 0.10)
    cond_dt = (dt <= dt_thr)
    cond_move = (travel <= move_thr)

    return bool(cond_y and cond_dt and cond_move)

# -----------------------
# 문자 할당
# -----------------------
def assign_target_char(new_stroke, characters: list, target_index: Optional[int]) -> int:
    if target_index is not None and 0 <= target_index < len(characters):
        return target_index

    ai = STATE["active_idx"]
    if ai is not None and 0 <= ai < len(characters):
        now_t = time.monotonic()
        if should_merge_to_active(new_stroke, characters[ai], STATE["last_pt"], STATE["last_t"], now_t):
            return ai

    new_box = stroke_bbox(new_stroke, pad=6)

    # 1) 겹침 우선
    for i, ch in enumerate(characters):
        cb = {"min_x": ch["bbox"]["min_x"]-6, "min_y": ch["bbox"]["min_y"]-6,
              "max_x": ch["bbox"]["max_x"]+6, "max_y": ch["bbox"]["max_y"]+6}
        if not (cb["max_x"] < new_box["min_x"] or new_box["max_x"] < cb["min_x"]
                or cb["max_y"] < new_box["min_y"] or new_box["max_y"] < cb["min_y"]):
            return i

    # 2) 같은 줄(y-band) 근접 점수
    if characters:
        cx = 0.5 * (new_box["min_x"] + new_box["max_x"])
        cy = 0.5 * (new_box["min_y"] + new_box["max_y"])
        i_best, score_best = None, -1e18
        for i, ch in enumerate(characters):
            b = ch["bbox"]
            dx = abs(bbox_center_x(b) - cx)
            dy = abs(bbox_center_y(b) - cy)
            vo = vertical_overlap_ratio(b, new_box)
            S = max(bbox_width(b), bbox_height(b))
            score = (-dx / max(1.0, S)) - 0.5*(dy / max(1.0, S)) + 0.8*vo
            if score > score_best:
                i_best, score_best = i, score
        if score_best > -0.6:
            return i_best

    # 3) 새 문자 삽입
    cx = 0.5 * (new_box["min_x"] + new_box["max_x"])
    insert_at = 0
    while insert_at < len(characters) and bbox_center_x(characters[insert_at]["bbox"]) < cx:
        insert_at += 1
    return insert_at

# -----------------------
# (핵심) 온라인 추론: CSV/그림 저장 없이 곧바로 추론 + 시간 측정
# -----------------------
def _strokes_to_numpy(strokes: List[List[dict]]):
    """획 리스트를 x, y, stroke_nr 1D numpy 배열로 변환"""
    xs, ys, sids = [], [], []
    sid = 0
    for st in strokes:
        for p in st:
            xs.append(float(p.get("x", 0.0)))
            ys.append(float(p.get("y", 0.0)))
            sids.append(sid)
        sid += 1
    x = np.asarray(xs, dtype=np.float32)
    y = np.asarray(ys, dtype=np.float32)
    stroke_nr = np.asarray(sids, dtype=np.int32)
    return x, y, stroke_nr


# 휴지(정지)로 최종 보정 트리거 간격(ms)
FINALIZE_GAP_MS = 800.0

def predict_character(char_obj: dict, bundle: dict, force_finalize: bool, now_monotonic: float):
    strokes = char_obj["strokes"]
    if not strokes:
        char_obj["prediction"] = ""
        char_obj["timing"] = {"prep_ms":0.0, "forward_ms":0.0,
                              "greedy_ms":0.0, "beam_ms":0.0, "total_ms":0.0}
        return

    t_all0 = time.perf_counter()

    # 1) numpy 변환
    t_p0 = time.perf_counter()
    x, y, stroke_nr = _strokes_to_numpy(strokes)
    # 샘플 구성
    sample = {"x": x, "y": y, "stroke_nr": stroke_nr,
              "label": "", "sample_name": f"online_{char_obj.get('id', 0)}"}
    # 2) 전처리
    sample = bundle["transform"](sample)
    ink: torch.Tensor = sample["ink"]
    x_in = ink.unsqueeze(1).to(device)
    t_p1 = time.perf_counter()

    # 3) 모델 추론
    t_f0 = time.perf_counter()
    with torch.no_grad():
        logits = bundle["model"](x_in)
    t_f1 = time.perf_counter()

    # 4) 즉시 미리보기(그리디)
    greedy_text, greedy_ms = _decode_with(bundle, logits, mode="greedy")
    char_obj["prediction"] = greedy_text  # 우선 화면에 즉시 반영

    # 5) 조건부 재보정(MixedBeam+LM)
    beam_ms = 0.0
    do_finalize = force_finalize
    if not do_finalize:
        # 마지막 입력 후 휴지 시간 판정
        if STATE["last_t"] is not None:
            gap_ms = (now_monotonic - STATE["last_t"]) * 1000.0
            if gap_ms >= FINALIZE_GAP_MS:
                do_finalize = True

    if do_finalize:
        mixed_text, beam_ms = _decode_with(bundle, logits, mode="mixed")
        char_obj["prediction"] = mixed_text  # 최종 보정으로 덮어쓰기

    prep_ms = (t_p1 - t_p0) * 1000.0
    fwd_ms  = (t_f1 - t_f0) * 1000.0
    total_ms = (time.perf_counter() - t_all0) * 1000.0

    char_obj["timing"] = {
        "prep_ms": round(prep_ms, 2),
        "forward_ms": round(fwd_ms, 2),
        "greedy_ms": round(greedy_ms, 2),
        "beam_ms": round(beam_ms, 2),
        "total_ms": round(total_ms, 2),
    }


def save_debug(character: dict, k: int):
    # 디버그 이미지 저장 기능 비활성화 (요청 반영)
    return

# -----------------------
# API
# -----------------------
@app.post("/stroke")
async def stroke_endpoint(
    request: Request,
    model: str = Query("hangul", description="hangul|english|number")
):
    bundle = load_bundle(model)
    payload = await request.json()

    stroke = payload.get("stroke")
    strokes_bulk = payload.get("strokes")
    finalize = bool(payload.get("finalize", False))  # ← 추가 (펜업/문장완료 등)
    if stroke is None and not strokes_bulk:
        return JSONResponse(status_code=400, content={"success": False, "message": "stroke(s) not found"})
    if stroke is None and strokes_bulk:
        stroke = strokes_bulk[0]

    now_t = time.monotonic()
    STATE["stroke_count"] += 1

    tgt = assign_target_char(stroke, STATE["characters"], payload.get("target_index"))

    if tgt < len(STATE["characters"]):
        ch = STATE["characters"][tgt]
        ch["strokes"].append(stroke)
        ch["bbox"] = merge_bbox(ch["bbox"], stroke_bbox(stroke))
        STATE["active_idx"] = tgt
    else:
        ch = {
            "id": STATE["next_char_id"],
            "strokes": [stroke],
            "bbox": stroke_bbox(stroke),
            "prediction": "",
        }
        STATE["next_char_id"] += 1
        STATE["characters"].insert(tgt, ch)
        STATE["active_idx"] = tgt

    STATE["characters"].sort(key=lambda c: bbox_center_x(c["bbox"]))
    if STATE["active_idx"] is not None:
        aid = STATE["characters"][STATE["active_idx"]]["id"]
        for i, cc in enumerate(STATE["characters"]):
            if cc["id"] == aid:
                STATE["active_idx"] = i
                break

    # 하이브리드 추론: 그리디 즉시 → (조건 충족 시) MixedBeam 재보정
    predict_character(STATE["characters"][STATE["active_idx"]], bundle,
                      force_finalize=finalize, now_monotonic=now_t)

    # 마지막 포인트/시간 갱신
    STATE["last_pt"] = stroke[-1]
    STATE["last_t"] = float(stroke[-1].get("time", None) or now_t)

    text = "".join(c.get("prediction", "") for c in STATE["characters"])
    timing = STATE["characters"][STATE["active_idx"]].get("timing", {})
    return {"success": True, "text": text, "characters": STATE["characters"], "timing": timing}


@app.post("/reset")
def reset_endpoint():
    try:
        STATE["characters"].clear()
        STATE["stroke_count"] = 0
        STATE["next_char_id"] = 0
        STATE["active_idx"] = None
        STATE["last_pt"] = None
        STATE["last_t"] = None
        # 파일 삭제 로직 제거 (CSV/PNG 쓰지 않음)
        # for f in glob.glob(str(DATA_ROOT / "*.csv")): os.remove(f)
        # for f in glob.glob(str(DEBUG_IMG_ROOT / "*.png")): os.remove(f)
        return {"success": True}
    except Exception as e:
        return JSONResponse(status_code=500, content={"success": False, "message": str(e)})

# -----------------------
# 실행
# -----------------------
if __name__ == "__main__":
    uvicorn.run("test_server_word:app", host="0.0.0.0", port=8080, reload=True)
