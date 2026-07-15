# Code Explanation - DDPM on MNIST

## Tổng quan

Dự án này cài đặt mô hình **Denoising Diffusion Probabilistic Model (DDPM)** để sinh ảnh chữ số viết tay trên tập dữ liệu MNIST.

Quá trình hoạt động gồm hai giai đoạn:

1. Huấn luyện (Training)
2. Sinh ảnh (Sampling / Inference)

---

# 1. Cấu trúc dự án

```
project/
│
├── config.py        # Các tham số huấn luyện
├── model.py         # Khởi tạo UNet và DDPM Scheduler
├── train.py         # Huấn luyện mô hình
├── utils.py         # Hàm tiền xử lý và hiển thị ảnh
├── demo.py          # Sinh ảnh từ mô hình đã huấn luyện
└── model/
      checkpoint.pth
```

---

# 2. model.py

## 2.1 UNet

```python
model = diffusers.UNet2DModel(...)
```

UNet là mạng neural chịu trách nhiệm dự đoán thành phần nhiễu trong ảnh.

Đầu vào:

- Ảnh đã bị thêm nhiễu x_t
- Timestep t

Đầu ra:

- Noise ε mà mô hình dự đoán.

---

## 2.2 DDPMScheduler

```python
noise_scheduler = diffusers.DDPMScheduler(...)
```

Scheduler quản lý quá trình diffusion.

Nó cung cấp:

- add_noise()
- step()

add_noise()

Thêm Gaussian Noise vào ảnh.

step()

Loại bỏ một phần nhiễu trong quá trình sinh ảnh.

---

# 3. train.py

Đây là phần huấn luyện mô hình.

## Bước 1

Đọc ảnh từ MNIST

```python
clean_images, labels = batch
```

clean_images là ảnh gốc.

---

## Bước 2

Sinh Gaussian Noise

```python
noise = torch.randn(clean_images.shape)
```

Noise có cùng kích thước với ảnh.

---

## Bước 3

Sinh timestep ngẫu nhiên

```python
timesteps = torch.randint(...)
```

Mỗi ảnh sẽ được thêm mức nhiễu khác nhau.

---

## Bước 4

Forward Diffusion

```python
noisy_images =
noise_scheduler.add_noise(...)
```

Biến

```
x0

↓

xt
```

theo công thức DDPM.

---

## Bước 5

Dự đoán Noise

```python
noise_pred =
model(noisy_images,timesteps)
```

Lưu ý:

Model **không dự đoán ảnh sạch**.

Model chỉ dự đoán thành phần nhiễu ε.

---

## Bước 6

Tính Loss

```python
loss =
MSE(noise_pred, noise)
```

Target là noise thật.

Loss càng nhỏ thì mô hình dự đoán noise càng chính xác.

---

## Bước 7

Backpropagation

```python
loss.backward()
optimizer.step()
```

Cập nhật trọng số của UNet.

---

# 4. Sampling

Sau khi huấn luyện xong, mô hình có thể sinh ảnh.

Khởi đầu:

```python
image =
torch.randn(...)
```

Đây là Gaussian Noise hoàn toàn ngẫu nhiên.

Không phải ảnh từ MNIST.

---

Sau đó

```python
for t in scheduler.timesteps
```

lặp từ

```
199

↓

198

↓

...

↓

0
```

Mỗi bước:

```
xt

↓

UNet

↓

Predict Noise

↓

Scheduler

↓

xt-1
```

Sau khoảng 200 bước:

```
Gaussian Noise

↓

...

↓

Ảnh MNIST mới
```

---

# 5. utils.py

## transform()

Tiền xử lý dữ liệu.

Bao gồm:

- Resize
- Chuyển sang Tensor
- Chuẩn hóa về [-1,1]

---

## plot_mnist_images()

Hiển thị ảnh gốc.

---

## plot_mnist_images_noise()

Thêm Gaussian Noise để minh họa Forward Diffusion.

Hàm này chỉ dùng để trực quan hóa.

Không tham gia huấn luyện.

---

# 6. Luồng hoạt động

```
MNIST

↓

Clean Image

↓

Random timestep

↓

Add Gaussian Noise

↓

Noisy Image

↓

UNet

↓

Predict Noise

↓

MSE Loss

↓

Update Weight
```

Sau khi train

```
Random Gaussian Noise

↓

UNet

↓

Predict Noise

↓

Scheduler

↓

Loại bỏ một phần nhiễu

↓

Lặp nhiều lần

↓

Ảnh MNIST mới
```

---

# 7. Ý nghĩa

Mặc dù DDPM được gọi là **Denoising Diffusion Model**, mục tiêu cuối cùng của dự án này không phải là khử nhiễu ảnh đầu vào của người dùng.

Trong quá trình huấn luyện, mô hình học dự đoán thành phần nhiễu được thêm vào ảnh.

Trong quá trình suy luận (sampling), mô hình bắt đầu từ Gaussian Noise hoàn toàn ngẫu nhiên và lặp lại quá trình dự đoán – loại bỏ nhiễu để sinh ra một ảnh mới thuộc phân phối của tập dữ liệu MNIST.

Do đó đây là một **Generative Model**, trong đó quá trình khử nhiễu đóng vai trò là cơ chế để sinh ảnh.