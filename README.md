# 데이터 기반 인공지능 (Data-Driven AI)

수업에서 다룬 생성 모델을 직접 돌려 보고 정리한 코드입니다.
수업 노트북을 바탕으로 하며, 설정값만 바꿔 다른 데이터·구조로 실험할 수 있게 고친 파일이 많습니다.

## 폴더 구성

| 폴더 | 모델 | 내용 |
|---|---|---|
| `vae/` | VAE | MNIST 학습. 코드에 주석을 단 노트북, 설정값만 바꿔 쓰는 템플릿 |
| `gan/` | GAN | MNIST 학습. 생성자를 `Conv2DTranspose`로 만든 버전과 `UpSampling2D`로 만든 버전, 템플릿, 연습 코드 |
| `gan/wgan/` | WGAN | Fashion-MNIST 학습. gradient penalty(전치 합성곱 / 업샘플링)와 weight clipping 버전 |
| `real_nvp/` | Real NVP | 2차원 자료(동심원, 반달 등)를 표준정규분포로 보내고 되돌리는 학습, 확률밀도 계산 |
| `diffusion/` | Diffusion | 2차원 자료(two moons 등) 생성. 노이즈 스케줄을 바꾼 버전 포함 |
| `utils/` | | 층별 출력 shape와 파라미터 수를 계산하는 코드 |

## 환경

- Python, TensorFlow / Keras (VAE, GAN, WGAN, Real NVP)
- PyTorch (Diffusion)
- scikit-learn, NumPy, Matplotlib

노트북은 Google Colab 또는 로컬 Jupyter에서 위에서부터 순서대로 실행하면 됩니다.

## 참고

시험지, 강의자료, 필기는 저장소에 포함하지 않았습니다.
