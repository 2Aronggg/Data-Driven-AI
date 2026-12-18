# 층별 출력 SHAPE + 파라미터 수 계산 템플릿
#
# 사용법: 아래 shape(입력)와 layers(층)만 문제에 맞게 고치고 실행 -> 터미널에 결과가 출력됨
#
# 층 적는 법 (위에서 아래로 순서대로)
#   ("conv", 필터수, k, s)     Conv2D            (padding 기본 same, valid면 끝에 "valid" 추가)
#   ("convT", 필터수, k, s)    Conv2DTranspose
#   ("dense", 출력개수)         Dense             (앞에 flatten 필수)
#   ("flatten",)  ("reshape", (H, W, C))  ("up", 2)  ("bn",)
#   ("act",)                   LeakyReLU/ReLU/sigmoid/Dropout 등 (shape, 파라미터 변화 없음 -> 생략 가능)
#
# 공식  k=커널 크기, s=stride
#   파라미터: conv/convT = (k*k*입력채널+1)*필터수   dense = (입력+1)*출력   bn = 4*채널   나머지 0
#   출력크기: conv same = 올림(입력/s)   convT same = 입력*s   up = 입력*2   (채널 = 필터수)
import math

shape = (28, 28, 1)          # 입력 shape (높이, 너비, 채널). 벡터면 (길이,)
layers = [
    ("conv", 16, 3, 2),      # Conv2D(16, k=3, s=2)
    ("conv", 32, 3, 2),
    ("flatten",),
    ("dense", 10),
]
# 예) GAN 판별자: shape=(28,28,1)  conv 32,4,2 / conv 64,4,2 / flatten / dense 16 / dense 1        -> 83,585
# 예) GAN 생성자: shape=(32,)      dense 784 / reshape (7,7,16) / convT 64,4,2 / convT 64,4,2 / conv 1,4,1 -> 108,945

total = 0
for i, L in enumerate(layers, 1):
    t, p, f = L[0], 0, ""
    if t in ("conv", "convT"):
        n, k, s = L[1:4]
        pad = L[4] if len(L) > 4 else "same"
        h, w, c = shape
        if t == "conv":
            out = lambda x: math.ceil(x / s) if pad == "same" else (x - k) // s + 1
        else:
            out = lambda x: x * s if pad == "same" else (x - 1) * s + k
        shape = (out(h), out(w), n)
        p, f = (k * k * c + 1) * n, f"({k}x{k}x{c}+1)x{n}"
    elif t == "dense":
        p, f = (shape[0] + 1) * L[1], f"({shape[0]}+1)x{L[1]}"
        shape = (L[1],)
    elif t == "flatten":
        f = "x".join(map(str, shape))
        shape = (math.prod(shape),)
    elif t == "reshape":
        shape = L[1]
    elif t == "up":
        shape = (shape[0] * L[1], shape[1] * L[1], shape[2])
    elif t == "bn":
        p, f = 4 * shape[-1], f"4x{shape[-1]}"
    total += p
    print(i, L, "-> 출력", shape, "| 파라미터", p, f)
print("총 파라미터:", total)
