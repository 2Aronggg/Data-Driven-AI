# ==============================================================================
#   1) 아래 [★ 설정 영역]만 문제에 맞게 고친다.
#   2) 문제가 요구하는 출력만 맨 아래 [실행 영역]에서 남기기
#
# 문제 유형 -> 어디를 고치나
#   - 다른 데이터셋(Fashion MNIST, CIFAR-10 ...)  -> DATASET (+ CLASS_NAMES)
#   - 잠재 차원 변경                               -> LATENT_DIM
#   - epoch / batch 변경                           -> EPOCHS, BATCH_SIZE
#   - KL 가중치(beta-VAE)                          -> BETA
#   - 재구성 손실을 MSE로                          -> [★ 변경 4] 의 주석 처리된 줄
#   - 생성 이미지 반올림(0/1) 여부                 -> ROUND_OUTPUT
#   - 원본/재구성 비교, 잠재 공간 격자, loss 곡선  -> [실행 영역]의 주석 해제
# ==============================================================================

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import matplotlib.pyplot as plt

# ==============================================================================
# ★ 설정 영역
# ==============================================================================
# [★ 변경 1] 데이터셋: keras.datasets.mnist / fashion_mnist / cifar10 / cifar100
#   - 28x28 흑백(mnist, fashion_mnist)은 모델을 안 건드려도 된다.
#   - cifar10(32x32x3)처럼 크기/채널이 달라도 아래 코드가 H, W, C를 자동으로 읽어 맞춘다.
DATASET = keras.datasets.fashion_mnist   # 데이터셋

# [★ 변경 2] 하이퍼파라미터
LATENT_DIM = 2        # 잠재차원 (2면 산점도로 바로 볼 수 있다. 3 이상이면 앞의 두 축만 그림)
EPOCHS = 30           # 에폭 수 (학습 반복 횟수)
BATCH_SIZE = 128      # 배치 크기
BETA = 1.0            # KL 가중치, 베타 (1.0이면 일반 VAE, 키우면 beta-VAE)
SEED = 1234           # 난수 시드 (이미지 생성 시)
ROUND_OUTPUT = True   # 생성이미지 반올림 (True: 0/1로 반올림해서 출력, 기존 코드와 동일)

# [★ 변경 6] 구조 / 학습 설정 
#   변수 이름 뜻 :
#     ENC_FILTERS        = ENCoder FILTERS      -> encoder 합성곱(Conv2D) 필터(채널) 개수 (첫 번째, 두 번째)
#     DENSE_UNITS        = Dense 층의 UNITS     -> encoder에서 z_mean/z_log_var 만들기 전 Dense 층의 노드 수
#     ACTIVATION         = 활성화 함수           -> 은닉층에 쓰는 활성화 함수 이름
#     LEARNING_RATE      = 학습률               -> Adam 옵티마이저가 가중치를 한 번에 얼마나 크게 바꿀지
#     TRAIN_ON_BINARIZED = 이진화 이미지로 TRAIN -> True: 0/1로 반올림한 이미지로 학습 / False: 원본(0~1)으로 학습
#     KEEP_CLASSES       = 남길(KEEP) 클래스     -> 특정 라벨의 데이터만 사용 (None이면 전체 사용)

ENC_FILTERS = (32, 64)      # 인코더 필터 수 (encoder Conv2D 필터 수, decoder는 이 값을 거꾸로 사용한다 (64, 32))
DENSE_UNITS = 16            # Dense 노드 수 (encoder Dense 층 크기)
ACTIVATION = "relu"         # 활성화함수 ("relu", "tanh", "elu", "selu", "swish" 등, 마지막 sigmoid 출력층은 그대로)
LEARNING_RATE = 0.001       # 학습률 (Adam 기본값이 0.001)
TRAIN_ON_BINARIZED = False  # 이진화 이미지로 학습 (학습 입력으로 bi_images를 쓸지 여부)
KEEP_CLASSES = None         # 특정 클래스만 사용 (예: [0, 1, 2] -> 라벨 0,1,2 이미지만 사용)

# [★ 변경 3] 산점도 범례에 클래스 이름을 쓰고 싶을 때 (없으면 None -> 숫자로 표시)
CLASS_NAMES = None   # 클래스 이름 (산점도 범례용) 
# Fashion MNIST 예시:
# CLASS_NAMES = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat",
#                "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


# ==============================================================================
# 데이터 준비 (고정)
# ==============================================================================
(x_train, y_train), (x_test, y_test) = DATASET.load_data()

# VAE는 비지도 학습이라 학습/테스트를 합쳐서 전부 쓴다.
images = np.concatenate([x_train, x_test], axis=0)
labels = np.concatenate([y_train, y_test], axis=0).reshape(-1)   # cifar는 (N,1)이라 1차원으로 폄

if KEEP_CLASSES is not None:               # 지정한 클래스의 이미지/라벨만 남긴다
    mask = np.isin(labels, KEEP_CLASSES)
    images, labels = images[mask], labels[mask]

if images.ndim == 3:                       # 흑백이면 채널 차원 추가: (N,28,28) -> (N,28,28,1)
    images = np.expand_dims(images, -1)
images = images.astype("float32") / 255    # 픽셀을 0~1로 정규화 (decoder의 sigmoid 출력과 짝)

bi_images = np.round(images, 0)            # 0/1로 이진화한 이미지 (산점도 등 시각화용)

H, W, C = images.shape[1:]                 # 이미지 높이, 너비, 채널 수 (mnist면 28, 28, 1)
h, w = H // 4, W // 4                      # stride=2 합성곱 두 번 -> 크기가 1/4 (28 -> 7)


# ==============================================================================
# Sampling 층 (고정) : 재매개변수화 트릭
# ==============================================================================
class Sampling(layers.Layer):
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))        # N(0,1) 잡음
        # 네트워크는 log(분산)을 출력하므로 표준편차 = exp(0.5 * log분산)
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


# ==============================================================================
# Encoder (고정) : 이미지 -> (z_mean, z_log_var, z)
# ==============================================================================
encoder_inputs = keras.Input(shape=(H, W, C))
x = layers.Conv2D(ENC_FILTERS[0], 3, activation=ACTIVATION, strides=2, padding="same")(encoder_inputs)  # H/2 (기본 필터 32)
x = layers.Conv2D(ENC_FILTERS[1], 3, activation=ACTIVATION, strides=2, padding="same")(x)               # H/4 (기본 필터 64)
x = layers.Flatten()(x)
x = layers.Dense(DENSE_UNITS, activation=ACTIVATION)(x)                                                  # 기본 16
z_mean = layers.Dense(LATENT_DIM, name="z_mean")(x)
z_log_var = layers.Dense(LATENT_DIM, name="z_log_var")(x)
z = Sampling()([z_mean, z_log_var])
encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")
# encoder.summary()


# ==============================================================================
# Decoder (고정) : z -> 이미지
# ==============================================================================
latent_inputs = keras.Input(shape=(LATENT_DIM,))
# decoder는 encoder를 거울처럼 뒤집은 구조라 ENC_FILTERS를 거꾸로 쓴다. (기본: 64 -> 32)
x = layers.Dense(h * w * ENC_FILTERS[1], activation=ACTIVATION)(latent_inputs)   # 기본 7*7*64
x = layers.Reshape((h, w, ENC_FILTERS[1]))(x)
x = layers.Conv2DTranspose(ENC_FILTERS[1], 3, activation=ACTIVATION, strides=2, padding="same")(x)   # x2 (기본 64)
x = layers.Conv2DTranspose(ENC_FILTERS[0], 3, activation=ACTIVATION, strides=2, padding="same")(x)   # x2 (기본 32)
# 출력 채널 = C (흑백 1, 컬러 3), sigmoid로 0~1 범위
decoder_outputs = layers.Conv2DTranspose(C, 3, activation="sigmoid", padding="same")(x)
decoder = keras.Model(latent_inputs, decoder_outputs, name="decoder")
# decoder.summary()


# ==============================================================================
# VAE 모델 (고정) : 손실 = 재구성 손실 + BETA * KL 손실
# ==============================================================================
class VAE(keras.Model):
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.reconstruction_loss_tracker = keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
        ]

    def train_step(self, data):
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data)
            reconstruction = self.decoder(z)

            # [★ 변경 4] 재구성 손실 (기본: binary crossentropy)
            #   MSE로 바꾸라는 문제면 아래 binary_crossentropy 줄을 keras.losses.mse 로 교체
            reconstruction_loss = tf.reduce_mean(
                tf.reduce_sum(
                    keras.losses.binary_crossentropy(data, reconstruction),
                    # keras.losses.mse(data, reconstruction),
                    axis=(1, 2),
                )
            )

            # KL 손실: 잠재 분포를 N(0, I)에 가깝게 만드는 항
            kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            kl_loss = tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))

            # [★ 변경 5] 전체 손실. beta-VAE 문제면 BETA 값만 바꾸면 된다.
            total_loss = reconstruction_loss + BETA * kl_loss

        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }


# ==============================================================================
# 시각화 함수들 (고정)
# ==============================================================================
def show_grid(imgs, title, n=64):
    """이미지 n장을 8x8 격자로 출력 (흑백/컬러 자동 처리)"""
    plt.figure(figsize=(8, 8))
    for i in range(n):
        plt.subplot(8, 8, i + 1)
        plt.suptitle(title, fontsize=20)
        if C == 1:
            plt.imshow(imgs[i, :, :, 0], cmap=plt.cm.gray)
        else:
            plt.imshow(imgs[i])
        plt.axis("off")
    plt.show()


def plot_label_clusters(vae, data, labels):
    """encoder로 2차원 축소 후 label별로 색을 달리한 산점도 (2-(b)에 해당)"""
    z_mean, _, _ = vae.encoder.predict(data, batch_size=1024)   # 잠재 평균 = 2차원 좌표
    plt.figure(figsize=(10, 10))
    for j in np.unique(labels):
        j_inds = np.where(labels == j)[0]
        name = CLASS_NAMES[j] if CLASS_NAMES is not None else j     # 범례 이름
        plt.scatter(z_mean[j_inds, 0], z_mean[j_inds, 1], s=0.5, alpha=0.5, label=name)
    plt.xlabel("z[0]", fontsize=15)
    plt.ylabel("z[1]", fontsize=15)
    plt.legend(markerscale=6, fontsize=15, loc="lower right")
    plt.show()


def plot_reconstruction(vae, data, n=10):
    """위: 원본 / 아래: encoder -> decoder로 복원한 이미지"""
    z_mean, _, _ = vae.encoder.predict(data[:n], verbose=0)
    recon = vae.decoder.predict(z_mean, verbose=0)
    plt.figure(figsize=(n * 1.5, 3.5))
    for i in range(n):
        for row, arr in enumerate([data[i], recon[i]]):
            plt.subplot(2, n, row * n + i + 1)
            plt.imshow(arr[:, :, 0] if C == 1 else arr, cmap=plt.cm.gray if C == 1 else None)
            plt.axis("off")
    plt.suptitle("Original (top) / Reconstruction (bottom)")
    plt.show()


def plot_latent_grid(vae, n=15, span=3.0):
    """LATENT_DIM=2일 때 (z0, z1) 격자를 decoder에 넣어 한 장에 출력"""
    grid_x = np.linspace(-span, span, n)
    grid_y = np.linspace(span, -span, n)      # 위쪽이 +가 되도록 뒤집음
    canvas = np.zeros((n * H, n * W, C))
    for i, yi in enumerate(grid_y):
        for j, xi in enumerate(grid_x):
            img = vae.decoder(np.array([[xi, yi]], dtype="float32")).numpy()[0]
            canvas[i * H:(i + 1) * H, j * W:(j + 1) * W] = img
    plt.figure(figsize=(10, 10))
    plt.imshow(canvas[..., 0] if C == 1 else canvas, cmap=plt.cm.gray if C == 1 else None)
    plt.axis("off")
    plt.show()


def plot_interpolation(vae, data, idx1, idx2, steps=10):
    """두 이미지의 z_mean 사이를 선형 보간하며 decoder로 복원"""
    zs, _, _ = vae.encoder.predict(data[[idx1, idx2]], verbose=0)
    alphas = np.linspace(0, 1, steps)
    plt.figure(figsize=(steps * 1.5, 2))
    for k, a in enumerate(alphas):
        z_k = ((1 - a) * zs[0] + a * zs[1])[None, :]
        img = vae.decoder(z_k).numpy()[0]
        plt.subplot(1, steps, k + 1)
        plt.imshow(img[:, :, 0] if C == 1 else img, cmap=plt.cm.gray if C == 1 else None)
        plt.axis("off")
    plt.show()


def plot_loss(history):
    """epoch별 loss 곡선 (total / reconstruction / kl)"""
    for key in ["loss", "reconstruction_loss", "kl_loss"]:
        plt.plot(history.history[key], label=key)
    plt.xlabel("epoch")
    plt.legend()
    plt.show()


# ==============================================================================
# 실행 영역 : 문제가 요구하는 것만 남기고 나머지는 주석 처리
# ==============================================================================
# (0) 학습 데이터 확인 (필요할 때만)
# show_grid(bi_images, "Binarized images")

# (1) 학습
vae = VAE(encoder, decoder)
vae.compile(optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE))
train_data = bi_images if TRAIN_ON_BINARIZED else images   # 학습에 쓸 입력 (이진화 여부 선택)
history = vae.fit(train_data, epochs=EPOCHS, batch_size=BATCH_SIZE)

# (2) decoder로 이미지 생성 : N(0,I)에서 z를 뽑아 decoder에 넣는다
np.random.seed(SEED)
z_noises = np.random.normal(size=(64, LATENT_DIM))
x_gens = vae.decoder(z_noises).numpy()
if ROUND_OUTPUT:
    x_gens = x_gens.round(0)
show_grid(x_gens, "Generated images")

# (3) encoder로 2차원 차원축소 + label별 산점도  (LATENT_DIM=2 일 때)
plot_label_clusters(vae, bi_images, labels)
# 이진화가 아닌 원본 입력으로 보고 싶으면: plot_label_clusters(vae, images, labels)

# (4) 필요하면 주석 해제
# plot_reconstruction(vae, images)            # 원본 vs 재구성
# plot_latent_grid(vae)                       # 잠재 공간 격자 (LATENT_DIM=2)
# plot_interpolation(vae, images, 0, 1)       # 두 이미지 사이 보간
# plot_loss(history)                          # loss 곡선
