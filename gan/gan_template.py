# ==============================================================================
#아래 [★ 설정 영역]만 
#
#   gan.ipynb              : UPSAMPLE_MODE="transpose", OUT_ACTIVATION="sigmoid"
#   gan_upsampling2d.ipynb : UPSAMPLE_MODE="bilinear",  OUT_ACTIVATION="tanh"
#
# 문제 유형 -> 어디를 고치나
#   - 다른 데이터셋                         -> DATASET
#   - Conv2DTranspose <-> UpSampling2D      -> UPSAMPLE_MODE
#   - nearest <-> bilinear                  -> UPSAMPLE_MODE
#   - sigmoid <-> tanh                      -> OUT_ACTIVATION (정규화/복원/출력이 자동으로 맞춰짐)
#   - latent_dim, epoch, batch, lr          -> 해당 변수
#   - 에폭별 생성 이미지 저장                -> SAVE_IMAGES = True
# ==============================================================================
import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# ==============================================================================
# ★ 설정 영역
# ==============================================================================
# [★ 변경 1] 데이터셋: keras.datasets.mnist / fashion_mnist 
DATASET = keras.datasets.mnist   # 데이터셋

# [★ 변경 2] 생성자의 업샘플링 방식
#   "transpose" : Conv2DTranspose(strides=2)   (gan.ipynb)  <- 업샘플링 방법을 학습
#   "nearest"   : UpSampling2D(nearest)  + Conv2D           <- 고정된 보간 + 합성곱이 학습
#   "bilinear"  : UpSampling2D(bilinear) + Conv2D (gan_upsampling2d.ipynb)
UPSAMPLE_MODE = "transpose"   # 업샘플링 방식

# [★ 변경 3] 생성자 출력 활성화
#   "sigmoid" : 출력 0~1   -> 데이터 /255,           복원 *255            (gan.ipynb)
#   "tanh"    : 출력 -1~1  -> 데이터 (x-127.5)/127.5, 복원 *127.5+127.5  (gan_upsampling2d.ipynb)
OUT_ACTIVATION = "sigmoid"   # 생성자 출력 활성화함수

# [★ 변경 4] 하이퍼파라미터
LATENT_DIM = 32       # 잠재차원 (gan.ipynb: 32 / gan_upsampling2d.ipynb: 2)
EPOCHS = 30           # 에폭 수 (전체 데이터 반복 학습 횟수)
BATCH_SIZE = 32       # 배치 크기 (gan.ipynb: 32 / gan_upsampling2d.ipynb: 128)
D_LR = 1e-4           # 판별자 학습률 (upsampling 노트북: 2e-4)
G_LR = 1e-4           # 생성자 학습률 (upsampling 노트북: 2e-4)
ADAM_BETA_1 = 0.9     # Adam 베타1 (Adam 기본값 / upsampling 노트북: 0.5)
ADAM_BETA_2 = 0.999   # Adam 베타2 (Adam 기본값 / upsampling 노트북: 0.9)
SEED = 1234           # 난수 시드 (재현용)

# [★ 변경 5] 구조 / 데이터 설정 (기본값 = 기존 노트북과 동일. 안 건드리면 결과도 같다)
#   변수 이름 뜻 :
#     D_FILTERS   = Discriminator FILTERS -> 판별자 합성곱(Conv2D) 필터(채널) 수 (첫 번째, 두 번째)
#     G_FILTERS   = Generator FILTERS     -> 생성자 중간 합성곱 층들의 필터 수
#     LEAKY_ALPHA = LeakyReLU의 alpha     -> 입력이 음수일 때 통과시키는 기울기 (0이면 ReLU와 같음)
#     KEEP_CLASSES = 남길(KEEP) 클래스     -> 특정 숫자/라벨의 이미지만 학습에 사용 (None이면 전체)
D_FILTERS = (32, 64)    # 판별자 필터 수 (판별자 Conv2D 필터 수)
G_FILTERS = 64          # 생성자 필터 수 (Conv2DTranspose / Conv2D, 두 번 반복되는 층 모두)
LEAKY_ALPHA = 0.2       # LeakyReLU 기울기 (판별자와 생성자의 모든 LeakyReLU에 적용)
KEEP_CLASSES = None     # 특정 클래스만 사용 (예: [7] -> 숫자 7만 학습해서 7만 생성, [0, 1] -> 0과 1만)

SAVE_IMAGES = False   # 에폭별 생성이미지 저장 (True면 epoch마다 SAVE_DIR에 저장, 원본 노트북의 GANMonitor 동작)
SAVE_DIR = "gan_output"   # 이미지 저장 폴더


# ==============================================================================
# 데이터 준비 (고정)
# ==============================================================================
(x_train, y_train), (x_test, y_test) = DATASET.load_data()
images = np.concatenate([x_train, x_test], axis=0)
if KEEP_CLASSES is not None:               # 지정한 클래스의 이미지만 남긴다 (GAN은 라벨을 학습에 쓰지 않음)
    labels = np.concatenate([y_train, y_test], axis=0).reshape(-1)
    images = images[np.isin(labels, KEEP_CLASSES)]
if images.ndim == 3:                       # 흑백이면 채널 추가
    images = np.expand_dims(images, -1)
images = images.astype("float32")

# 생성자 출력 활성화에 맞춰 정규화 (sigmoid -> 0~1, tanh -> -1~1)
if OUT_ACTIVATION == "tanh":
    images = (images - 127.5) / 127.5
else:
    images = images / 255

H, W, C = images.shape[1:]
h, w = H // 4, W // 4                      
# 업샘플링 2번(x2, x2)으로 원래 크기가 되도록 1/4 크기에서 시작


def to_display(x):
    """모델 출력(0~1 또는 -1~1) -> 화면 표시용 0~1"""
    x = np.asarray(x)
    return (x + 1) / 2 if OUT_ACTIVATION == "tanh" else x


def to_255(x):
    """모델 출력 -> 0~255 (이미지 저장용)"""
    return x * 127.5 + 127.5 if OUT_ACTIVATION == "tanh" else x * 255


# ==============================================================================
# 판별자 (고정) : 이미지 -> 진짜일 확률
# ==============================================================================
discriminator = keras.Sequential(
    [
        keras.Input(shape=(H, W, C)),
        layers.Conv2D(D_FILTERS[0], kernel_size=4, strides=2, padding="same"),   # H/2 (기본 필터 32)
        layers.LeakyReLU(alpha=LEAKY_ALPHA),
        layers.Conv2D(D_FILTERS[1], kernel_size=4, strides=2, padding="same"),   # H/4 (기본 필터 64)
        layers.LeakyReLU(alpha=LEAKY_ALPHA),
        layers.Flatten(),
        layers.Dense(16),
        layers.LeakyReLU(alpha=LEAKY_ALPHA),
        layers.Dense(1, activation="sigmoid"),                         # 확률 0~1
    ],
    name="discriminator",
)
# discriminator.summary()


# ==============================================================================
# 생성자 : 잠재 벡터 -> 이미지  (UPSAMPLE_MODE에 따라 구조가 달라지는 부분)
# ==============================================================================
gen_layers = [
    keras.Input(shape=(LATENT_DIM,)),
    layers.Dense(h * w * 16),
    layers.Reshape((h, w, 16)),
]

if UPSAMPLE_MODE == "transpose":
    # 전치 합성곱 2번 : 7x7 -> 14x14 -> 28x28
    gen_layers += [
        layers.Conv2DTranspose(G_FILTERS, kernel_size=4, strides=2, padding="same"),
        layers.LeakyReLU(alpha=LEAKY_ALPHA),
        layers.Conv2DTranspose(G_FILTERS, kernel_size=4, strides=2, padding="same"),
        layers.LeakyReLU(alpha=LEAKY_ALPHA),
    ]
else:
    # UpSampling2D(고정된 보간으로 2배) + Conv2D(특징 다듬기) 를 2번 : 7x7 -> 14x14 -> 28x28
    for _ in range(2):
        gen_layers += [
            layers.UpSampling2D(size=(2, 2), interpolation=UPSAMPLE_MODE),   # "nearest" or "bilinear"
            layers.Conv2D(G_FILTERS, kernel_size=4, strides=1, padding="same"),
            layers.LeakyReLU(alpha=LEAKY_ALPHA),
        ]

# 출력: 채널 C, 활성화는 OUT_ACTIVATION (sigmoid: 0~1 / tanh: -1~1)
gen_layers += [layers.Conv2D(C, kernel_size=4, padding="same", activation=OUT_ACTIVATION)]
generator = keras.Sequential(gen_layers, name="generator")
# generator.summary()


# ==============================================================================
# GAN 모델 (고정) : 판별자 먼저 학습 -> 생성자 학습
#   * 라벨 규칙: 가짜=1, 진짜=0
#     생성자는 "가짜를 진짜(0)로 판별하게" 만들도록 misleading_labels=0 으로 학습한다.
# ==============================================================================
class GAN(keras.Model):
    def __init__(self, discriminator, generator, latent_dim):
        super().__init__()
        self.discriminator = discriminator
        self.generator = generator
        self.latent_dim = latent_dim

    def compile(self, d_optimizer, g_optimizer, loss_fn):
        super().compile()
        self.d_optimizer = d_optimizer
        self.g_optimizer = g_optimizer
        self.loss_fn = loss_fn
        self.d_loss_metric = keras.metrics.Mean(name="d_loss")
        self.g_loss_metric = keras.metrics.Mean(name="g_loss")

    @property
    def metrics(self):
        return [self.d_loss_metric, self.g_loss_metric]

    def train_step(self, real_images):
        batch_size = tf.shape(real_images)[0]

        # (1) 판별자 학습 -----------------------------------------------
        random_latent_vectors = tf.random.normal(shape=(batch_size, self.latent_dim))
        generated_images = self.generator(random_latent_vectors)           # 가짜 이미지
        combined_images = tf.concat([generated_images, real_images], axis=0)
        labels = tf.concat(
            [tf.ones((batch_size, 1)), tf.zeros((batch_size, 1))], axis=0   # 가짜=1, 진짜=0
        )
        with tf.GradientTape() as tape:
            predictions = self.discriminator(combined_images)
            d_loss = self.loss_fn(labels, predictions)
        grads = tape.gradient(d_loss, self.discriminator.trainable_weights)
        self.d_optimizer.apply_gradients(zip(grads, self.discriminator.trainable_weights))

        # (2) 생성자 학습 (판별자 가중치는 갱신하지 않음) ------------------
        random_latent_vectors = tf.random.normal(shape=(batch_size, self.latent_dim))
        misleading_labels = tf.zeros((batch_size, 1))                      # "전부 진짜"라고 속이는 목표
        with tf.GradientTape() as tape:
            predictions = self.discriminator(self.generator(random_latent_vectors))
            g_loss = self.loss_fn(misleading_labels, predictions)
        grads = tape.gradient(g_loss, self.generator.trainable_weights)
        self.g_optimizer.apply_gradients(zip(grads, self.generator.trainable_weights))

        self.d_loss_metric.update_state(d_loss)
        self.g_loss_metric.update_state(g_loss)
        return {
            "d_loss": self.d_loss_metric.result(),
            "g_loss": self.g_loss_metric.result(),
        }


# ==============================================================================
# 콜백 (SAVE_IMAGES=True일 때만 사용) : epoch마다 생성 이미지를 파일로 저장
# ==============================================================================
class GANMonitor(keras.callbacks.Callback):
    def __init__(self, num_img=1, latent_dim=2):
        self.num_img = num_img
        self.latent_dim = latent_dim
        os.makedirs(SAVE_DIR, exist_ok=True)

    def on_epoch_end(self, epoch, logs=None):
        random_latent_vectors = tf.random.normal(shape=(self.num_img, self.latent_dim))
        generated_images = to_255(self.model.generator(random_latent_vectors))   # 0~255로 변환
        for i in range(self.num_img):
            img = keras.utils.array_to_img(generated_images[i])
            img.save(os.path.join(SAVE_DIR, "generated_img_%03d_%d.png" % (epoch, i)))


# ==============================================================================
# 시각화 함수들 (고정)
# ==============================================================================
def show_grid(imgs, title, n=64):
    """이미지 n장을 8x8 격자로 출력 (모델 출력 범위는 to_display로 0~1로 맞춤)"""
    imgs = to_display(imgs)
    plt.figure(figsize=(8, 8))
    for i in range(n):
        plt.subplot(8, 8, i + 1)
        plt.suptitle(title, fontsize=20)
        if C == 1:
            plt.imshow(imgs[i, :, :, 0], cmap=plt.cm.gray)
        else:
            plt.imshow(np.clip(imgs[i], 0, 1))
        plt.axis("off")
    plt.show()


def plot_interpolation(gan, steps=10):
    """두 잠재 벡터 사이를 선형 보간하며 생성 이미지가 부드럽게 변하는지 확인"""
    z1 = tf.random.normal((1, LATENT_DIM))
    z2 = tf.random.normal((1, LATENT_DIM))
    plt.figure(figsize=(steps * 1.5, 2))
    for k, a in enumerate(np.linspace(0, 1, steps)):
        img = to_display(gan.generator((1 - a) * z1 + a * z2))[0]
        plt.subplot(1, steps, k + 1)
        plt.imshow(img[:, :, 0] if C == 1 else np.clip(img, 0, 1), cmap=plt.cm.gray if C == 1 else None)
        plt.axis("off")
    plt.show()


def plot_loss(history):
    """epoch별 d_loss, g_loss 곡선"""
    for key in ["d_loss", "g_loss"]:
        plt.plot(history.history[key], label=key)
    plt.xlabel("epoch")
    plt.legend()
    plt.show()


# ==============================================================================
# 실행 영역
# ==============================================================================
# (0) 학습 이미지 확인 (필요할 때만)
# show_grid(images, "Training images")

# (1) 학습
gan = GAN(discriminator=discriminator, generator=generator, latent_dim=LATENT_DIM)
gan.compile(
    d_optimizer=keras.optimizers.Adam(learning_rate=D_LR, beta_1=ADAM_BETA_1, beta_2=ADAM_BETA_2),
    g_optimizer=keras.optimizers.Adam(learning_rate=G_LR, beta_1=ADAM_BETA_1, beta_2=ADAM_BETA_2),
    loss_fn=keras.losses.BinaryCrossentropy(),
)
callbacks = [GANMonitor(num_img=1, latent_dim=LATENT_DIM)] if SAVE_IMAGES else []
history = gan.fit(images, epochs=EPOCHS, callbacks=callbacks, batch_size=BATCH_SIZE)

# (2) 학습된 생성자로 이미지 64장 생성
np.random.seed(SEED)
tf.random.set_seed(SEED)
random_latent_vectors = tf.random.normal(shape=(64, LATENT_DIM))
generated_images = gan.generator(random_latent_vectors).numpy()
show_grid(generated_images, "Generated images")

# (3) 필요하면 주석 해제
# plot_loss(history)               # d_loss, g_loss 곡선
# plot_interpolation(gan)          # 잠재 공간 보간
