# 1. An – Đánh giá mô hình, tổng hợp kết quả và phân tích lỗi

## 1.1. Mô-đun đánh giá (`src/eval_lib.py`)

Mô-đun `eval_lib.py` đảm nhiệm việc đọc kết quả huấn luyện từ các tệp JSON, tính toán các chỉ số đánh giá và tổng hợp kết quả giữa các thực nghiệm.

Các chức năng chính:

- **Đọc kết quả:** `load_fold()`, `load_exp()` đọc kết quả của từng fold và từng thực nghiệm.
- **Kiểm tra dữ liệu:** `availability_table()` kiểm tra tình trạng đầy đủ của các fold; `check_consistency()` đối chiếu Accuracy và Macro-F1 được lưu với giá trị tính toán lại.
- **Tính toán độ đo:** `compute_metrics()` tính Accuracy và Macro-F1 cho 50 lớp.
- **Tổng hợp kết quả:** `summarize()` tổng hợp giá trị trung bình và độ lệch chuẩn qua các fold.
- **Ma trận nhầm lẫn:** `confusion_pooled()` tạo Confusion Matrix 50 × 50 từ kết quả gộp.
- **Đánh giá theo lớp:** `per_class_f1()`, `per_class_acc()` tính F1-score và Accuracy theo từng lớp.
- **So sánh thống kê:** `paired_test()`, `rq_table()` thực hiện kiểm định t-test cặp theo fold để so sánh các cấu hình thực nghiệm.
- **Phân tích khoảng cách huấn luyện:** `gap_table()` thống kê chênh lệch Accuracy giữa tập train và validation.
- **Phân tích chi phí:** `cost_table()` tổng hợp số lượng tham số, epoch tốt nhất và thời gian huấn luyện.
- **Phân tích lỗi:** `top_confused_pairs()`, `find_error_examples()`, `most_confident_errors()` xác định các cặp lớp thường bị nhầm và trích xuất những mẫu dự đoán sai để kiểm tra.

## 1.2. Quy ước tổng hợp và so sánh thực nghiệm

Kết quả được tổng hợp theo 5 fold, sử dụng hai chỉ số chính:

- **Accuracy:** Tỷ lệ dự đoán chính xác trên tổng số mẫu.
- **Macro-F1:** Trung bình F1-score của 50 lớp, mỗi lớp có trọng số như nhau.

Các giá trị trong bảng tổng hợp được biểu diễn theo phần trăm dưới dạng mean ± std, trong đó độ lệch chuẩn sử dụng `ddof=1`.

Các cặp thực nghiệm được thiết lập để trả lời ba câu hỏi nghiên cứu:

| Câu hỏi | Cặp thực nghiệm | Nội dung so sánh |
|---|---|---|
| RQ1 | EXP1 – EXP3 | 64 và 128 Mel bins, không SpecAugment |
| RQ1 | EXP2 – EXP4 | 64 và 128 Mel bins, có SpecAugment |
| RQ2 | EXP1 – EXP2 | Có và không SpecAugment, 64 Mel bins |
| RQ2 | EXP3 – EXP4 | Có và không SpecAugment, 128 Mel bins |
| RQ3 | EXP4 – EXP5 | CNN và CRNN, 128 Mel bins, có SpecAugment |

Kiểm định t-test cặp được thực hiện trên các fold tương ứng nhằm đánh giá mức độ khác biệt giữa hai cấu hình. Kết quả được xem xét cùng chênh lệch trung bình và độ biến thiên giữa các fold trước khi đưa ra nhận xét.

## 1.3. Phân tích lỗi và trực quan hóa

Từ kết quả dự đoán của mô hình, phần phân tích tập trung vào:

- Confusion Matrix tổng hợp qua 5 fold.
- F1-score theo từng lớp và theo 5 nhóm âm thanh ESC-50.
- Các cặp lớp có tần suất nhầm lẫn cao.
- Những mẫu mô hình dự đoán sai với độ tin cậy cao.
- Đối chiếu một số trường hợp dự đoán với kết quả người nghe.

Các kết quả được sử dụng để xây dựng bảng thống kê và hình ảnh phục vụ báo cáo, bao gồm Confusion Matrix, biểu đồ F1-score theo lớp, biểu đồ theo nhóm âm thanh và các ví dụ phân tích lỗi.

## 1.4. Kiểm thử mô-đun (`tests/test_eval.py`)

Xây dựng kiểm thử đơn vị cho `eval_lib.py` bằng dữ liệu giả nhằm kiểm tra tính đúng đắn của quy trình đánh giá mà không phụ thuộc vào quá trình huấn luyện mô hình.

Các nội dung kiểm thử:

- Kiểm tra đọc kết quả của các fold.
- Đối chiếu tính nhất quán giữa Accuracy, Macro-F1 và kết quả lưu trong JSON.
- Kiểm tra kích thước và kết quả chuẩn hóa của Confusion Matrix.
- Kiểm tra tổng hợp kết quả qua 5 fold.
- Kiểm tra bảng so sánh các cặp thực nghiệm.
- Kiểm tra khả năng phát hiện những fold còn thiếu.

**Cách chạy kiểm thử:**

Tại thư mục gốc repository:

```bash
python -m pytest DOANCUOIKY/ESC50/tests/test_eval.py -v
```

Lưu ý: Dữ liệu giả chỉ phục vụ kiểm thử chức năng, không được sử dụng thay thế kết quả thực nghiệm trong báo cáo.

## 1.5. Các nội dung báo cáo phụ trách

- Xây dựng phần Abstract và các nội dung đầu báo cáo.
- Phụ trách các nội dung Chương 1, mục 2.6, Chương 5, Chương 6 và mục 8.1.
- Tổng hợp tài liệu tham khảo, phụ lục và chuẩn hóa báo cáo cuối kỳ.
- Quản lý repository GitHub, phối hợp tích hợp mã nguồn và kết quả thực nghiệm của các thành viên.

# 2. Quyên - Phân loại Âm thanh Môi trường — Bộ dữ liệu ESC-50
Dự án áp dụng các mô hình học sâu để phân loại 50 lớp âm thanh môi trường trên bộ dữ liệu ESC-50 (Piczak, 2015).
## 2.1. Tải dữ liệu

- **Nguồn:** https://github.com/karolpiczak/ESC-50
- **Giấy phép:** CC-BY-NC 3.0 — chỉ dùng cho mục đích học thuật, nghiên cứu phi thương mại

### Cách 1: Tải thủ công
1. Truy cập link trên → Tải file nén ZIP về máy
2. Giải nén vào thư mục `data/`
3. Kiểm tra cấu trúc: `data/audio/*.wav` và `esc50.csv` ở thư mục gốc

### Cách 2: Sử dụng script
```bash
bash scripts/download_data.sh
```
## 2.2. Cấu hình đường dẫn trong Colab
```python
from google.colab import drive
from pathlib import Path

drive.mount('/content/drive')
DATA_DIR = Path("/content/drive/MyDrive/esc50/data/ESC-50-master")
CACHE_DIR = DATA_DIR / "cache"
FIG_DIR = DATA_DIR / "figures"
```
## 2.3. Cấu trúc dự án
```bash
esc-50/
├── data/audio/          # 2000 file âm thanh .wav
├── cache/               # Đặc trưng Log-Mel đã tiền xử lý
├── figures/             # Biểu đồ, hình ảnh EDA
├── tests/               # Kiểm thử đơn vị
│   ├── test_data.py             
│   ├── test_eval.py         
│   └── fake_results/           
├── notebooks/
│   ├── 01_data_eda.ipynb        
│   ├── 01b_build_cache.ipynb    
│   ├── 02_train.ipynb           
│   ├── 03_results.ipynb         
│   ├── 04_gradcam.ipynb         
│   ├── 05_baseline_ml.ipynb     
│   └── 06_protocol_b.ipynb     
├── scripts/            # Script hỗ trợ tải dữ liệu
│   └── download_data.sh         
├── esc50.csv           # Thông tin mô tả dữ liệu
├── app/
│   ├── app.py                 
│   ├── README.md                
│   └── samples/
├── src/
│   ├── __init__.py              
│   ├── data_lib.py              # wav_to_logmel, build_cache, load_cache, get_splits, specaug_batch
│   ├── models_cnn.py            # CNN
│   ├── models_crnn.py           # CRNN
│   ├── models/
│   │   └── __init__.py          # build_model(arch, n_mels)
│   ├── train_lib.py             # set_seed, trainer, run_experiment
│   ├── eval_lib.py              # độ đo, aggregate
│   ├── error_analysis.py        
│   ├── infer.py                 # predict()
│   └── final_eval.py            # (tùy chọn, Protocol B)
├── configs/
│   ├── base.yaml
│   ├── exp{1,2,3,4,5,6}.yaml
├── .gitignore
├── results/                    
├── tables/
├── checkpoints/             
├── docs/
│   ├── meeting_01.md         
│   └── demo.mp4              
├── report/                   
└── slides/                   
├── requirements.txt
├── AI_USAGE.md
├── PROGRESS.md
└── README.md
```
## 2.4. Cách chạy `01_data_eda.ipynb`
1. Mở file `notebooks/01_data_eda.ipynb` trong Google Colab hoặc Jupyter Notebook
2. Chạy ô kết nối Google Drive và khai báo biến `DATA_DIR` ở trên
3. Xác minh đường dẫn:
```python
print(DATA_DIR.exists())  # Kết quả True = đúng đường dẫn
```
4. Chạy các ô code theo thứ tự từ trên xuống
5. Kết quả đầu ra: Bảng thống kê dữ liệu, kiểm tra số lượng mẫu theo lớp và theo fold

## 2.5. Cách tạo file cache Log-Mel
Chạy file `notebooks/04_build_cache.ipynb` theo các bước sau:

1. Đảm bảo `DATA_DIR` đã trỏ đúng đến thư mục chứa dữ liệu
2. Khai báo `CACHE_DIR = DATA_DIR / "cache"`
3. Tạo thư mục nếu chưa có:
```python
CACHE_DIR.mkdir(exist_ok=True)
```
4. Chạy toàn bộ notebook để tính và lưu các file cache:
   - `logmel64.pt` — 64 băng Mel
   - `logmel128.pt` — 128 băng Mel
5. Kiểm tra kết quả:
```pyton
list(CACHE_DIR.glob("*.pt"))
# Kết quả: [PosixPath('logmel64.pt'), PosixPath('logmel128.pt')]
```

# 3. Tấn
## Train

## 1. Giới thiệu

Phần này hướng dẫn thiết lập cấu hình, chạy các thực nghiệm huấn luyện mô hình và quản lý kết quả thông qua notebook `02_train.ipynb`,bao gồm 5 cấu hình EXP:

| EXP_ID | Architecture | Mel bins | SpecAugment |
|---|---|---:|---|
| 1 | CNN | 64 | No |
| 2 | CNN | 64 | Yes |
| 3 | CNN | 128 | No |
| 4 | CNN | 128 | Yes |
| 5 | CRNN | 128 | Yes |

## 2. Hướng dẫn chạy thực nghiệm

### 2.1. Thiết lập thông số

Mở notebook `02_train.ipynb` và tìm đến cell thiết lập thông số thực nghiệm.

Ví dụ:

```python
EXP_ID = 5
FOLDS = [3]
MODE = "auto"
```

Ý nghĩa các tham số:

- `EXP_ID`: Chọn thực nghiệm cần chạy, từ 1 đến 5.
- `FOLDS`: Chọn fold cần chạy, từ 1 đến 5. Có thể chọn nhiều fold cùng lúc.
- `MODE`: Chế độ chạy thực nghiệm. Các giá trị và cách sử dụng được mô tả trực tiếp trong notebook.

### 2.2. Bảng lựa chọn EXP và FOLDS

Mỗi EXP có thể chạy trên 5 fold:

| EXP_ID | FOLDS |
|---|---|
| 1 | [1, 2, 3, 4, 5] |
| 2 | [1, 2, 3, 4, 5] |
| 3 | [1, 2, 3, 4, 5] |
| 4 | [1, 2, 3, 4, 5] |
| 5 | [1, 2, 3, 4, 5] |

Ví dụ thiết lập:

**Chạy toàn bộ 5 fold của EXP1:**

```python
EXP_ID = 1
FOLDS = [1, 2, 3, 4, 5]
```

**Chạy riêng Fold 3 của EXP5:**

```python
EXP_ID = 5
FOLDS = [3]
```

**Chạy Fold 1 và Fold 2 của EXP2:**

```python
EXP_ID = 2
FOLDS = [1, 2]
```

Sau khi thiết lập, thực thi các cell trong notebook theo thứ tự để bắt đầu quá trình huấn luyện và đánh giá mô hình.

## 3. Config và Results

### 3.1. Cấu hình huấn luyện

Các tham số huấn luyện được thiết lập trong `configs/base.yaml`.

Cấu hình mặc định:

```yaml
seed: 42

batch_size: 32
max_epochs: 60

optimizer: Adam
lr: 0.001
weight_decay: 0.0001

scheduler: ReduceLROnPlateau
sched_factor: 0.5
sched_patience: 4
min_lr: 0.00001

early_stop_patience: 10
monitor: val_loss

grad_clip: 5.0
dropout: 0.3
label_smoothing: 0.0

amp: true
```

Ý nghĩa các tham số:

| Tham số | Ý nghĩa |
|---|---|
| `seed` | Giá trị khởi tạo ngẫu nhiên |
| `batch_size` | Số lượng mẫu trong mỗi batch |
| `max_epochs` | Số epoch huấn luyện tối đa |
| `optimizer` | Thuật toán tối ưu |
| `lr` | Learning rate ban đầu |
| `weight_decay` | Hệ số regularization |
| `scheduler` | Bộ điều chỉnh learning rate |
| `sched_factor` | Hệ số giảm learning rate |
| `sched_patience` | Số epoch chờ trước khi giảm learning rate |
| `min_lr` | Learning rate tối thiểu |
| `early_stop_patience` | Số epoch chờ trước khi dừng sớm |
| `monitor` | Chỉ số theo dõi để lựa chọn mô hình tốt nhất |
| `grad_clip` | Giới hạn gradient |
| `dropout` | Tỷ lệ dropout |
| `label_smoothing` | Hệ số label smoothing |
| `amp` | Bật hoặc tắt Automatic Mixed Precision |

### 3.2. Kết quả huấn luyện

Kết quả của mỗi EXP và fold được lưu dưới định dạng JSON.

Quy ước tên tệp:

```text
exp{EXP_ID}_fold{FOLD}.json
```

Ví dụ:

```text
exp5_fold1.json
exp5_fold2.json
exp5_fold3.json
exp5_fold4.json
exp5_fold5.json
```

Mỗi tệp JSON lưu các thông tin:

- Các chỉ số đánh giá mô hình.
- Lịch sử huấn luyện (`history`).
- Nhãn thực tế (`y_true`).
- Nhãn dự đoán (`y_pred`).
- Xác suất dự đoán (`probabilities`).
- Thời gian huấn luyện.
- Cấu hình được sử dụng trong thực nghiệm.

### 3.3. Checkpoint mô hình

Checkpoint được lưu dưới định dạng `.pt`, theo quy ước:

```text
exp{EXP_ID}_fold{FOLD}.pt
```

Checkpoint chứa các thông tin cần thiết để lưu trữ và sử dụng lại mô hình:

- Trọng số mô hình (`state_dict`).
- Kiến trúc mô hình (`arch`).
- Số lượng Mel bins (`n_mels`).
- Giá trị chuẩn hóa (`mean`, `std`).
- Danh sách lớp (`classes`).
- Cấu hình huấn luyện (`config`).

## 4. Reproducibility – Tái tạo kết quả

### 4.1. Các bước tái tạo thực nghiệm

Để tái tạo kết quả của một thực nghiệm, thực hiện các bước sau:

**Bước 1:** Chuẩn bị dữ liệu đầu vào theo yêu cầu của dự án.

**Bước 2:** Kiểm tra cấu hình huấn luyện trong `configs/base.yaml`.

**Bước 3:** Mở notebook `02_train.ipynb` và thiết lập EXP cần chạy.

Ví dụ:

```python
EXP_ID = 5
FOLDS = [1, 2, 3, 4, 5]
MODE = "auto"
```

**Bước 4:** Chạy các cell trong notebook theo đúng thứ tự.

**Bước 5:** Kiểm tra kết quả JSON và checkpoint tương ứng để xem lại kết quả huấn luyện và đánh giá mô hình.

### 4.2. Chạy lại một thực nghiệm hoặc fold

Nếu tệp kết quả JSON của một fold đã tồn tại, hàm `run_experiment()` sẽ đọc kết quả đó và bỏ qua quá trình huấn luyện lại fold tương ứng.

Để chạy lại một fold từ đầu, cần xóa các tệp kết quả và checkpoint tương ứng trước khi chạy lại.

**Ví dụ: Muốn chạy lại EXP5 – Fold 3**

**Bước 1: Xóa tệp kết quả JSON**

```text
results/exp5_fold3.json
```

**Bước 2: Xóa checkpoint tương ứng**

```text
checkpoints/exp5_fold3.pt
```

**Bước 3: Thiết lập lại thông số trong `02_train.ipynb`**

```python
EXP_ID = 5
FOLDS = [3]
MODE = "auto"
```

**Bước 4: Chạy lại notebook**

Thực thi các cell theo thứ tự để chương trình huấn luyện và đánh giá lại EXP5 – Fold 3.

**Lưu ý:**

- Xóa JSON là bước quan trọng để `run_experiment()` không tải kết quả cũ.
- Xóa checkpoint để tránh nhầm lẫn giữa trọng số cũ và mới.
- Không cần xóa cache dữ liệu chỉ để yêu cầu huấn luyện lại fold.

  # 4. Thanh

## CRNN, Suy luận & Ứng dụng Demo

Dự án phân loại 50 lớp âm thanh môi trường ESC-50 — phần việc của **Thanh (SV4)** phụ trách kiến trúc **CRNN**, đăng ký mô hình, mô-đun suy luận, chạy thực nghiệm được phân công, ứng dụng web demo Streamlit, trực quan hóa / Grad-CAM, nội dung báo cáo và slide liên quan.

## 4.1. Kiến trúc mô hình CRNN & Đăng ký kiến trúc

### 4.1.1. Tổng quan kiến trúc CRNN
- Mã nguồn mô hình: `src/models_crnn.py` (lớp `CRNN`) và đăng ký vào hàm khởi tạo chung `build_model(arch, n_mels)` trong `src/models/__init__.py`.
- Kết hợp trích xuất đặc trưng không gian–tần số bằng 3 khối tích chập đầu giống CNN với mô hình hóa chuỗi theo trục thời gian bằng `BiGRU` hai chiều.
- Tổng số tham số khoảng **1,06 triệu** (tương đương quy mô CNN để đối chiếu công bằng trên cùng cấu hình huấn luyện).

### 4.1.2. Chi tiết luồng dữ liệu qua các tầng
- **Đầu vào:** Tensor đặc trưng Log-Mel dạng `[B, 1, n_mels, 216]`, trong đó `n_mels` là `128` hoặc `64` và số khung thời gian là `216` (tương ứng âm thanh 5 giây, `22.050 Hz`, `n_fft=1024`, `hop_length=512`, `log(mel + 1e-6)`).
- **Khối 1 – Khối 3 (như CNN):** Mỗi khối gồm 2 lần `[Conv3x3 (padding=1, bias=False) -> BatchNorm -> ReLU]` theo sau bởi `MaxPool2x2`, với số kênh lần lượt `1 -> 32 -> 64 -> 128`. Với đầu vào `128` Mel bins (`[B, 1, 128, 216]`), kích thước đầu ra sau Khối 3 là `[B, 128, 16, 27]` (với `64` bins là `[B, 128, 8, 27]`).
- **Gộp trục & Chiếu đặc trưng:** Hoán vị và gộp kênh cùng chiều tần số về `[B, 27, 128 * n_freq]` (`[B, 27, 2048]` với `128` bins; `[B, 27, 1024]` với `64` bins), đi qua `Linear -> 128`, `ReLU` và `Dropout(p=0.3)`.
- **Mô hình chuỗi BiGRU:** `nn.GRU` với `hidden_size=128`, `num_layers=2`, `bidirectional=True`, `dropout=0.3`, `batch_first=True`, cho đầu ra `[B, 27, 256]`.
- **Gộp thời gian & Phân loại:** Lấy trung bình theo chiều thời gian (`27`) thu được `[B, 256]`, qua `Dropout(p=0.3)` và `Linear(256 -> 50)` xuất logits cho 50 lớp ESC-50.

## 4.2. Thực nghiệm đã chạy (`EXP4` & `EXP5` fold 5)

Thực hiện huấn luyện thông qua `notebooks/02_train.ipynb` theo cấu hình chung của nhóm (`CFG` trong `configs/base.yaml`: `seed=42`, `batch_size=32`, `max_epochs=60`, `Adam` với `lr=1e-3` và `weight_decay=1e-4`, `ReduceLROnPlateau` với `factor=0.5`, `patience=4`, `min_lr=1e-5`, `early_stop_patience=10` theo `val_loss`, `grad_clip=5.0`, `dropout=0.3`, `label_smoothing=0.0`, `amp=true`):

| *EXP_ID* | *Architecture* | *Mel bins* | *SpecAugment* | *Phạm vi chạy của Thanh* |
| ----- | ----- | ----- | ----- | ----- |
| 4 | CNN | 128 | Yes | Đủ 5 fold (`exp4_fold{1..5}.json` và checkpoint tương ứng) |
| 5 | CRNN | 128 | Yes | Fold 5 (`exp5_fold5.json` và `exp5_fold5.pt`), phối hợp cùng các fold còn lại của nhóm |

### Quy ước tệp kết quả và checkpoint
- Tệp kết quả: `results/exp{EXP_ID}_fold{FOLD}.json` chứa các chỉ số đánh giá, `history` từng epoch, nhãn thật, nhãn dự đoán, xác suất, thời gian huấn luyện và cấu hình thực nghiệm.
- Tệp checkpoint: `checkpoints/exp{EXP_ID}_fold{FOLD}.pt` chứa `state_dict`, `arch`, `n_mels`, `mean`, `std`, `classes` và `config`.

## 4.3. Mô-đun Suy luận (`src/infer.py`) & Ứng dụng Demo (`app/app.py`)

### 4.3.1. Suy luận với `src/infer.py`
- Cung cấp hàm `predict()` để tải checkpoint `.pt`, tự động khôi phục kiến trúc (`arch`), số dải Mel (`n_mels`), tham số chuẩn hóa (`mean`, `std`) và danh sách lớp (`classes`).
- Chuyển đổi âm thanh đầu vào về mono, `22.050 Hz`, độ dài 5 giây (`110.250` mẫu), tính Log-Mel theo thông số chuẩn (`n_fft=1024`, `win_length=1024`, `hop_length=512`, `f_min=0`, `f_max=11025`, `log(mel + 1e-6)`), chuẩn hóa bằng `mean`/`std` đã lưu và trả về nhãn dự đoán kèm phân phối xác suất.

### 4.3.2. Tính năng giao diện Web Streamlit (`app/app.py`)
- **Cấu hình mô hình & checkpoint (Sidebar):**
  - Chọn kiến trúc (`crnn` hoặc `cnn`) và số dải Mel (`128` hoặc `64`).
  - Điều chỉnh ngưỡng cảnh báo độ tin cậy thấp (`threshold_input`, khoảng `0.10` – `0.80`, mặc định `0.30` / **30%**).
  - Tự động quét các file `.pt` trong `checkpoints/`, ưu tiên xếp hạng theo điểm đánh giá từ `results/*.json` hoặc metadata checkpoint, lọc đúng theo `(arch, n_mels)` đang chọn và tự động chọn checkpoint tốt nhất lên đầu (hoặc chuyển sang chế độ giả lập nếu chưa có file `.pt`).
  - Hỗ trợ **Chế độ hỗ trợ người mù màu** (`colorblind_mode`) sử dụng bảng màu `cividis` và tông màu tương phản cao Okabe-Ito kèm hatch `//` cho cột Top-1.
- **Nguồn âm thanh & Xử lý đầu vào:**
  - Hỗ trợ 3 nguồn: tải tệp `.wav` từ máy (giới hạn tối đa **10 MB**), chọn tệp mẫu có sẵn trong `app/samples/`, hoặc ghi âm trực tiếp qua micro (`mic_record_HHMMSS.wav` theo múi giờ Việt Nam `Asia/Ho_Chi_Minh`).
  - Kiểm tra sai định dạng hoặc vượt quá 10 MB và hiển thị thông báo/ảnh hướng dẫn chọn lại tệp.
  - Với tệp âm thanh dài hơn `5.05s`: hỗ trợ **Sliding Window 5s** (bước nhảy `2.5s`, tự chọn cửa sổ có xác suất Top-1 cao nhất và hiển thị bảng tổng hợp từng khung) hoặc **chọn thủ công điểm bắt đầu khung 5.0s** bằng thanh trượt (bước `0.1s`).
- **Trực quan hóa & Lịch sử phân loại:**
  - Hiển thị trình phát âm thanh, biểu đồ **Waveform**, biểu đồ **Log-Mel Spectrogram**, thẻ chỉ số Top-1 + độ tin cậy `%`, cảnh báo nếu dưới ngưỡng, biểu đồ cột ngang **Top-5 Xác suất cao nhất** và bảng số liệu Top-5.
  - Ghi nhận lịch sử phân loại vào `app/history.csv` (theo giờ Việt Nam `Asia/Ho_Chi_Minh`), cho phép tải file `.csv` và có bước xác nhận trước khi xóa lịch sử.

### 4.3.3. Cách chạy ứng dụng Demo
- **Chạy trực tiếp trên máy / local:**
  ```bash
  streamlit run app/app.py
