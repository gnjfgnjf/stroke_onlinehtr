# OnlineHTR 프로젝트 구조 (정리 완료)

## 📁 핵심 디렉토리 구조

```
OnlineHTR_origin/
├── configs/                    # Hydra 설정 파일
│   ├── callbacks/             # 콜백 설정 (checkpoint, progress bar 등)
│   ├── data/                  # 데이터셋 설정
│   ├── hydra/                 # Hydra 프레임워크 설정
│   ├── logger/                # 로깅 설정 (TensorBoard)
│   ├── model/                 # 모델 하이퍼파라미터 설정
│   ├── paths/                 # 경로 설정
│   ├── trainer/               # Trainer 설정 (CPU/GPU)
│   └── train.yaml             # 메인 훈련 설정 파일
│
├── src/                       # 소스 코드
│   ├── data/                  # 데이터 처리 모듈
│   │   ├── collate_functions.py        # 배치 생성 함수
│   │   ├── online_handwriting_datamodule.py  # Lightning DataModule
│   │   ├── online_handwriting_datasets.py    # Dataset 클래스
│   │   ├── tokenisers.py               # 알파벳 매핑
│   │   └── transforms.py               # 데이터 전처리 변환
│   │
│   ├── models/                # 모델 정의
│   │   └── carbune_module.py  # LitModule1 (BiLSTM + CTC)
│   │
│   ├── utils/                 # 유틸리티 함수
│   │   ├── callbacks.py       # 커스텀 콜백
│   │   ├── decoders.py        # CTC 디코더 (Greedy, MixedBeam)
│   │   ├── instantiators.py   # 객체 인스턴스화
│   │   ├── io.py              # 파일 입출력
│   │   ├── logging_utils.py   # 로깅 유틸
│   │   ├── pylogger.py        # Python 로거
│   │   ├── rich_utils.py      # Rich 출력
│   │   └── utils.py           # 기타 유틸
│   │
│   ├── train.py               # ⭐ 훈련 스크립트
│   └── test_server_word_2.py  # ⭐ FastAPI 추론 서버
│
├── static/                    # 웹 인터페이스 파일
│   ├── index_3.html          # 메인 HTML
│   ├── script_3.js           # JavaScript
│   ├── style_3.css           # CSS
│   └── font/                 # 폰트 파일
│
├── data/                      # 데이터 디렉토리
│   └── datasets/             # 훈련/테스트 데이터셋
│       ├── csv_api/          # CSV 형식 데이터
│       ├── debug_images/     # 디버그 이미지
│       └── test_dataset/     # 테스트 데이터
│           ├── en_test_csv/  # 영어 테스트
│           └── ko_test_csv/  # 한국어 테스트
│
├── models/                    # 훈련된 모델 저장소
│   ├── mixed_model/          # 혼합 모델 (한영숫)
│   ├── korean_word/          # 한국어 단어 모델
│   ├── english_word/         # 영어 단어 모델
│   └── number/               # 숫자 모델
│       ├── alphabet.json     # 알파벳 정의
│       ├── checkpoints/      # 체크포인트 파일
│       └── tensorboard/      # TensorBoard 로그
│
├── kenlm/                     # 언어 모델 (KenLM)
│   ├── lm_corpus/            # LM 데이터
│   │   ├── char.binary       # 문자 레벨 LM
│   │   └── word.binary       # 단어 레벨 LM
│   └── [빌드 파일들...]
│
├── logs/                      # 훈련 로그
│   └── train/runs/           # TensorBoard 로그
│
├── requirements.txt           # Python 패키지 의존성
├── setup.py                  # 프로젝트 설치 스크립트
├── pyproject.toml            # 프로젝트 메타데이터
└── README-SOOHYUN.md         # 상세 문서
```

## 🎯 핵심 파일 설명

### 훈련 관련
- **`src/train.py`**: 모델 훈련 메인 스크립트
- **`configs/train.yaml`**: 훈련 설정 파일
- **`configs/model/carbune.yaml`**: 모델 하이퍼파라미터
- **`configs/data/handwriting.yaml`**: 데이터셋 설정

### 추론 관련
- **`src/test_server_word_2.py`**: FastAPI 기반 실시간 추론 서버
- **`static/`**: 웹 인터페이스 (HTML/JS/CSS)

### 모델 구조
- **`src/models/carbune_module.py`**: 
  - BiLSTM 기반 인코더
  - CTC Loss
  - ArcMargin/CenterLoss (옵션)
  - GreedyCTCDecoder / MixedBeamCTCDecoder

### 데이터 처리
- **`src/data/transforms.py`**: 
  - `Carbune2020`: 좌표 정규화, 보간, 파생 채널 생성
  - `DictToTensor`: 텐서 변환
  - `CharactersToIndices`: 라벨 인코딩
- **`src/data/collate_functions.py`**: CTC용 배치 생성

## 🚀 사용 방법

### 1. 환경 설정
```bash
# 가상환경 생성
conda create --prefix ./env python=3.10.11
conda activate ./env

# 의존성 설치
pip install -r requirements.txt
pip install -e .
```

### 2. 모델 훈련
```bash
# 기본 훈련
python src/train.py

# GPU 사용
python src/train.py trainer=gpu

# 특정 설정으로 훈련
python src/train.py model=carbune data=handwriting
```

### 3. 추론 서버 실행
```bash
# 웹 서버 시작
python src/test_server_word_2.py

# 브라우저에서 접속
# http://localhost:8080
```

## 📝 주요 특징

1. **다국어 지원**: 한국어, 영어, 숫자 동시 인식
2. **실시간 처리**: 온라인 필기체 입력을 실시간으로 처리
3. **하이브리드 디코딩**: 
   - 즉시 응답: Greedy Decoder
   - 정확도 향상: MixedBeam + KenLM
4. **유연한 설정**: Hydra를 통한 모듈식 설정 관리
5. **강력한 전처리**: Carbune2020 변환으로 9개 채널 생성

## 🔧 설정 커스터마이징

### 모델 하이퍼파라미터 변경
`configs/model/carbune.yaml` 수정:
```yaml
nodes_per_layer: 512
number_of_layers: 4
dropout: 0.3
decoder: mixed_beam
beam_size: 32
```

### 데이터셋 경로 변경
`configs/data/handwriting.yaml` 수정:
```yaml
data_dir: ${paths.data_dir}
batch_size: 32
train_val_test_split: [14850, 1650, 0]
```

## 📊 모델 아키텍처

```
입력 (x, y, stroke_nr)
    ↓
Carbune2020 전처리
    ↓
9채널 텐서 (x, y, x_unit, y_unit, sin_θ, cos_θ, pen_down, stroke_pos, n)
    ↓
BiLSTM (4층, 512 유닛)
    ↓
Linear (1024 → |alphabet|+1)
    ↓
LogSoftmax
    ↓
CTC Loss
    ↓
디코더 (Greedy / MixedBeam+LM)
    ↓
텍스트 출력
```

## 🎓 인수인계 체크리스트

- 훈련: `train.py`, 모델, 데이터 모듈
- 추론: `test_server_word_2.py`, 웹 인터페이스
- 설정: `configs/*.yaml`
- 데이터: `data/datasets/`, `models/`
- LM: `kenlm/lm_corpus/`

## 📚 추가 참고 자료

- 상세 문서: `README-SOOHYUN.md`
- 원본 논문: Carbune et al. (2020) "Fast multi-language LSTM-based online handwriting recognition"


