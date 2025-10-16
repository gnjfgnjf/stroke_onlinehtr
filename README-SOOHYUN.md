# OnlineHTR - 온라인 필기체 인식 시스템

<div align="center">

# Online Handwritten Text Recognition with PyTorch

[![python](https://img.shields.io/badge/-Python_3.10-blue?logo=python&logoColor=white)](https://github.com/pre-commit/pre-commit)
[![pytorch](https://img.shields.io/badge/PyTorch_2.0+-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/get-started/locally/)
[![lightning](https://img.shields.io/badge/-Lightning_2.0+-792ee5?logo=pytorchlightning&logoColor=white)](https://pytorchlightning.ai/)
[![hydra](https://img.shields.io/badge/Config-Hydra_1.3-89b8cd)](https://hydra.cc/) <br>
[![license](https://img.shields.io/badge/License-MIT-green.svg?labelColor=gray)](#license) <br>
[![Paper](http://img.shields.io/badge/paper-Carbune_et_al._(2020)-B31B1B.svg)](https://doi.org/10.1007/s10032-020-00350-4)

**Google의 Carbune et al. (2020) 논문 "Fast multi-language LSTM-based online handwriting recognition"의 PyTorch 구현체**

</div>

## 📌 프로젝트 소개

이 저장소는 Google의 Carbune et al. (2020) 논문 ["Fast multi-language LSTM-based online handwriting recognition"](https://doi.org/10.1007/s10032-020-00350-4)을 기반으로 한 PyTorch 모델 구현체입니다.

이 모델은 실시간으로 손글씨 텍스트를 인식할 수 있으며, 한국어, 영어, 숫자 등 다양한 언어와 문자를 지원합니다.

### 주요 특징

- **다국어 지원**: 한국어, 영어, 숫자 인식
- **실시간 처리**: 온라인 필기체 입력을 실시간으로 인식
- **높은 정확도**: CTC 손실 함수와 LSTM 기반 아키텍처
- **웹 인터페이스**: FastAPI 기반 웹 서버 제공
- **Docker 지원**: 컨테이너화된 배포 환경

## 🏗️ 프로젝트 구조

```
OnlineHTR_origin/
├── configs/                    # Hydra 설정 파일들
│   ├── callbacks/             # 콜백 설정
│   ├── data/                  # 데이터셋 설정
│   ├── model/                 # 모델 설정
│   └── trainer/               # 훈련 설정
├── data/                      # 데이터 처리 스크립트
│   ├── datasets/              # 데이터셋 저장소
│   └── *.py                   # 데이터 전처리 스크립트
├── models/                    # 훈련된 모델들
│   ├── korean_word/           # 한국어 단어 모델
│   ├── english_word/          # 영어 단어 모델
│   └── number/                # 숫자 모델
├── src/                       # 소스 코드
│   ├── data/                  # 데이터 모듈
│   ├── models/                # 모델 정의
│   ├── utils/                 # 유틸리티 함수
│   ├── train.py               # 훈련 스크립트
│   ├── eval.py                # 평가 스크립트
│   └── test_server_alphabet.py # 웹 서버
├── static/                    # 웹 인터페이스 파일들
│   ├── index_3.html           # 메인 HTML
│   ├── script_3.js            # JavaScript
│   └── style_3.css            # CSS
└── requirements.txt           # Python 의존성
```

## 🚀 빠른 시작

### 1. 환경 설정

```bash
# 1. 저장소 클론
git clone <repository-url>
cd OnlineHTR_origin

# 2. Conda 환경 생성
conda create --prefix ./env python=3.10.11
conda activate ./env

# 3. PyTorch 설치 (CUDA 지원)
pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 4. 기타 의존성 설치
pip install -r requirements.txt
pip install -e .
```

### 2. 웹 서버 실행

```bash
# 웹 인터페이스로 손글씨 인식 테스트
python src/test_server_alphabet.py
```

브라우저에서 `http://localhost:8080`에 접속하여 손글씨를 그려보세요!

### 3. 모델 다운로드

사전 훈련된 모델을 사용하려면 다음 위치에 모델 파일들을 배치하세요:

```
models/
├── korean_word/
│   ├── alphabet.json
│   └── checkpoints/
│       ├── best.ckpt
│       └── last.ckpt
├── english_word/
│   └── ...
└── number/
    └── ...
```

## 🏋️ 모델 훈련

### 1. 데이터 준비

#### IAM-OnDB 데이터셋 (영어)

1. [IAM On-Line Handwriting Database](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database)에서 데이터 다운로드
2. 다음 파일들을 다운로드:
   - `data/original-xml-part.tar.gz`
   - `data/writers.xml`
   - `data/lineStrokes-all.tar.gz`
   - `data/lineImages-all.tar.gz`
   - `data/original-xml-all.tar.gz`
   - `data/forms.txt`
   - `ascii-all.tar.gz`

3. 파일들을 `data/datasets/IAM-OnDB/` 폴더에 압축 해제

```
data/datasets/IAM-OnDB/
├── ascii-all/
├── forms.txt
├── lineImages-all/
├── lineStrokes-all/
├── original-xml-all/
├── original-xml-part/
└── writers.xml
```

#### 자체 데이터셋 (한국어/숫자)

CSV 형식으로 데이터를 준비하세요:

```csv
x,y,t,stroke_nr
100,200,0.0,0
105,205,0.1,0
110,210,0.2,0
...
```

- `x, y`: 좌표
- `t`: 시간 정보
- `stroke_nr`: 스트로크 번호

### 2. 훈련 실행

```bash
# 기본 훈련 (Hydra 설정 사용)
python src/train.py

# GPU 사용 설정
python src/train.py trainer=gpu

# 특정 모델 설정
python src/train.py model=carbune data=handwriting

# 실험 설정 사용
python src/train.py experiment=experiment1
```

### 3. 훈련 모니터링

TensorBoard로 훈련 과정을 모니터링할 수 있습니다:

```bash
tensorboard --logdir=logs/train/runs
```

## 🧠 모델 아키텍처

### Carbune 모델 구조

```
입력: 손글씨 스트로크 데이터 (x, y, t, stroke_nr)
    ↓
데이터 전처리:
    - 좌표 정규화
    - 선형 보간으로 고정 길이 생성
    - 특징 추출 (dx, dy, theta, pen_down 등)
    ↓
LSTM 네트워크:
    - 양방향 LSTM 레이어
    - Dropout 정규화
    ↓
선형 레이어:
    - 알파벳 크기 + 1 (blank 토큰)
    ↓
CTC 손실 함수
    ↓
출력: 인식된 텍스트
```

### 특징 채널

모델은 다음 특징들을 사용합니다:

- **x, y**: 좌표
- **x_unit, y_unit**: 단위 벡터
- **sin_theta, cos_theta**: 방향 정보
- **pen_down**: 펜 상태
- **stroke_pos**: 스트로크 내 위치
- **n**: 스트로크 시작 표시

## 🔧 설정 파일

### Hydra 설정 구조

```yaml
# configs/train.yaml
defaults:
  - data: handwriting
  - model: carbune
  - trainer: gpu
  - callbacks: default
  - logger: tensorboard

train: True
test: True
seed: 42
```

### 모델 설정

```yaml
# configs/model/carbune.yaml
_target_: src.models.carbune_module.LitModule1
nodes_per_layer: 128
number_of_layers: 3
dropout: 0.3
decoder: "greedy"
optimizer:
  _target_: torch.optim.Adam
  lr: 0.001
```

### 데이터 설정

```yaml
# configs/data/handwriting.yaml
_target_: src.data.online_handwriting_datamodule.IAMOnDBDataModule
data_dir: ${paths.data_dir}
batch_size: 32
num_workers: 4
```

## 📊 추론 방법

### 1. 웹 인터페이스 사용

```bash
python src/test_server_alphabet.py
```

웹 브라우저에서 `http://localhost:8080`에 접속하여 손글씨를 그리면 실시간으로 인식됩니다.

### 2. 프로그래밍 방식

```python
import torch
from src.models.carbune_module import LitModule1
from src.utils.decoders import GreedyCTCDecoder
from src.utils.io import load_alphabet

# 모델 로드
model_path = "models/korean_word/checkpoints/best.ckpt"
alphabet_path = "models/korean_word/alphabet.json"

model = LitModule1.load_from_checkpoint(model_path)
model.eval()

alphabet = load_alphabet(alphabet_path)
decoder = GreedyCTCDecoder()

# 추론
with torch.no_grad():
    logits = model(input_data)
    prediction = decoder(logits, alphabet_mapper)
    print(f"인식 결과: {prediction}")
```

### 3. CSV 파일에서 추론

```python
from src.data.online_handwriting_datasets import Own_Dataset
from src.data.transforms import Carbune2020, DictToTensor, CharactersToIndices

# 데이터 변환 설정
transform = transforms.Compose([
    Carbune2020(target_length=512),
    DictToTensor(channel_names=["x", "y", "x_unit", "y_unit", 
                               "sin_theta", "cos_theta", 
                               "pen_down", "stroke_pos", "n"]),
    CharactersToIndices(alphabet),
])

# 데이터셋 로드
dataset = Own_Dataset(
    path="data/datasets/csv_api/",
    transform=transform,
    files=["sample.csv"]
)

# 추론 실행
for batch in DataLoader(dataset, batch_size=1):
    with torch.no_grad():
        logits = model(batch["ink"])
        prediction = decoder(logits, alphabet_mapper)
```

## 🐳 Docker 사용

### GPU 지원 Docker

```bash
# GPU 버전 빌드
docker build -f Dockerfile.gpu -t onlinehtr:gpu .

# GPU로 실행
docker run -it --rm --gpus all onlinehtr:gpu
```

### Docker Compose

```bash
# GPU 버전으로 실행
docker-compose -f docker-compose.gpu.yml up --build
```

## 📈 성능 평가

### 평가 실행

```bash
# 훈련된 모델 평가
python src/eval.py ckpt_path=models/korean_word/checkpoints/best.ckpt
```

### 메트릭

- **Character Error Rate (CER)**: 문자 단위 오류율
- **Word Error Rate (WER)**: 단어 단위 오류율
- **Accuracy**: 정확도

## 🛠️ 개발 및 디버깅

### 테스트 실행

```bash
# 설치 테스트
make test-installation

# 전체 테스트
make test-full

# 훈련 데이터 테스트
make test-training-data
```

### 디버깅 모드

```bash
# 디버그 모드로 훈련
python src/train.py debug=default

# 프로파일링
python src/train.py debug=profiler
```

## 🔧 고급 설정

### 하이퍼파라미터 최적화

```bash
# Optuna를 사용한 하이퍼파라미터 검색
python src/train.py -m hparams_search=mnist_optuna
```

### 커스텀 콜백

```python
# configs/callbacks/custom.yaml
_target_: src.utils.callbacks.CustomCallback
param1: value1
param2: value2
```

### 다중 실험

```bash
# 여러 설정으로 실험
python src/train.py -m experiment=exp1,exp2,exp3
```

## 📝 API 문서

### 웹 서버 엔드포인트

- `GET /`: 메인 페이지
- `POST /stroke`: 손글씨 스트로크 처리
- `POST /reset`: 상태 초기화

### 스트로크 데이터 형식

```json
{
  "stroke": [
    {"x": 100, "y": 200, "time": 0.0},
    {"x": 105, "y": 205, "time": 0.1}
  ],
  "model": "hangul"
}
```

## 🤝 기여하기

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## 📄 라이선스

이 프로젝트는 [MIT License](LICENSE.md) 하에 배포됩니다.

## 🙏 감사의 말

- **Leonard Salewski**와 **Jonathan Prexl** - PyTorch 모델 훈련에 대한 유용한 논의
- **Harald Scheidl** - 필기체 인식 관련 훌륭한 콘텐츠와 코드 제공
- **University of Edinburgh** - 계산 리소스 제공
- **ashleve** - [lightning-hydra-template](https://github.com/ashleve/lightning-hydra-template) 제공

## 📚 참고 자료

- [원본 논문](https://doi.org/10.1007/s10032-020-00350-4): "Fast multi-language LSTM-based online handwriting recognition"
- [IAM-OnDB 데이터셋](https://fki.tic.heia-fr.ch/databases/iam-on-line-handwriting-database)
- [PyTorch Lightning](https://pytorch-lightning.readthedocs.io/)
- [Hydra](https://hydra.cc/)

---

**문제가 있거나 질문이 있으시면 이슈를 생성해 주세요!**
