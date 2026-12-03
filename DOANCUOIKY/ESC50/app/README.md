# 🎵 ESC-50 Audio Classification Web App

Ứng dụng web tương tác được xây dựng bằng **Streamlit**, phục vụ bài toán phân loại **50 lớp âm thanh môi trường (ESC-50)** sử dụng các mô hình học sâu **CNN** và **CRNN**.

Ứng dụng hỗ trợ nhập dữ liệu âm thanh, cấu hình mô hình, trực quan hóa tín hiệu, phân loại và quản lý lịch sử dự đoán.

---

## ✨ Tính năng chính

### 1. Nhập dữ liệu âm thanh

- **Tải tệp từ máy tính:** Hỗ trợ định dạng `.wav`, dung lượng tối đa **10 MB**.
- **Chọn tệp mẫu:** Sử dụng các tệp âm thanh có sẵn trong thư mục `app/samples/`.
- **Ghi âm trực tiếp:** Thu âm bằng Micro trên trình duyệt và tự động phân loại sau khi kết thúc ghi âm.

### 2. Kiểm tra dữ liệu đầu vào

- Tự động kiểm tra định dạng và dung lượng tệp.
- Hiển thị hình ảnh cảnh báo tương tác khi dữ liệu không hợp lệ.
- Cho phép đóng thông báo hoặc lựa chọn lại tệp âm thanh.

### 3. Cấu hình mô hình

- Lựa chọn kiến trúc **CNN Baseline** hoặc **CRNN**.
- Hỗ trợ **64 hoặc 128 Mel bins**.
- Tự động phát hiện và lọc các checkpoint phù hợp.
- Ưu tiên checkpoint có Validation Accuracy cao nhất nếu có thông tin đánh giá.
- Điều chỉnh ngưỡng cảnh báo độ tin cậy từ **10% đến 80%**, mặc định **30%**.

### 4. Xử lý âm thanh

Đối với bản ghi dài hơn 5 giây, ứng dụng hỗ trợ:

- **Sliding Window:** Phân tích các đoạn 5 giây với bước dịch chuyển 2,5 giây, lựa chọn đoạn có xác suất Top-1 cao nhất.
- **Manual Selection:** Cho phép người dùng lựa chọn thủ công đoạn âm thanh 5 giây cần phân loại.
- Phát lại âm thanh gốc và đoạn được lựa chọn.
- Hiển thị kết quả dự đoán theo từng cửa sổ thời gian.

### 5. Trực quan hóa và hiển thị kết quả

- Trình phát âm thanh trực tiếp.
- Biểu đồ sóng âm **Waveform**.
- Biểu đồ **Log-Mel Spectrogram**.
- Nhãn dự đoán **Top-1** và độ tin cậy.
- Biểu đồ cột ngang và bảng xác suất **Top-5**.
- Cảnh báo khi độ tin cậy thấp hơn ngưỡng thiết lập.

### 6. Hỗ trợ người mù màu (Colorblind Mode)

- Sử dụng bảng màu **Cividis / Okabe-Ito**.
- Tăng độ tương phản của biểu đồ.
- Sử dụng họa tiết để phân biệt kết quả Top-1.

### 7. Quản lý lịch sử phân loại

- Tự động lưu kết quả vào `app/history.csv`.
- Đồng bộ thời gian theo múi giờ Việt Nam (UTC+7).
- Hạn chế ghi trùng khi giao diện được tải lại.
- Xuất lịch sử dưới định dạng `.csv` với mã hóa `UTF-8-SIG`.
- Hỗ trợ xóa lịch sử kèm xác nhận.

---

## 📁 Cấu trúc thư mục `app/`

```text
app/
├── Assets/                       # Hình ảnh cảnh báo
├── figures/                      # Hình ảnh minh họa
├── samples/                      # Tệp âm thanh mẫu
├── Âm thanh/                     # Tài nguyên âm thanh bổ sung
├── app.py                        # Mã nguồn ứng dụng
├── history.csv                   # Lịch sử phân loại
├── Chạy trực tiếp trên colab.ipynb
└── README.md                     # Hướng dẫn sử dụng
```

---

## 🛠️ Công nghệ sử dụng

- **Python:** Ngôn ngữ lập trình.
- **Streamlit:** Xây dựng giao diện web.
- **PyTorch, TorchAudio:** Xử lý âm thanh và suy luận mô hình.
- **NumPy, Pandas:** Xử lý và quản lý dữ liệu.
- **Matplotlib:** Trực quan hóa tín hiệu và kết quả.
- **Google Colab:** Hỗ trợ triển khai ứng dụng trực tuyến.

---

## 🚀 Hướng dẫn cài đặt và chạy ứng dụng

### 1. Cài đặt thư viện

Yêu cầu Python 3.9 trở lên.

Mở Terminal tại thư mục gốc của dự án và chạy:

```bash
pip install streamlit torch torchaudio numpy pandas matplotlib soundfile tzdata
```

### 2. Chuẩn bị Checkpoint

Tải các tệp trọng số `.pt` từ Google Drive chung của nhóm và đặt vào thư mục `checkpoints/` của dự án.

Ví dụ:

```text
checkpoints/
├── exp2_fold1.pt
├── exp4_fold1.pt
├── exp5_fold1.pt
└── ...
```

Ứng dụng tự động phát hiện và lựa chọn checkpoint phù hợp với cấu hình mô hình.

**Lưu ý:** Nếu chưa có checkpoint hoặc module suy luận cần thiết, ứng dụng có thể hoạt động ở chế độ giả lập (Dummy Mode) để kiểm thử giao diện. Kết quả giả lập không phải kết quả phân loại thực tế.

### 3. Chạy trên máy tính

Tại thư mục gốc của dự án, thực hiện:

```bash
python -m streamlit run app/app.py
```

Truy cập giao diện tại:

http://localhost:8501

### 4. Chạy trên Google Colab

Mở notebook:

`app/Chạy trực tiếp trên colab.ipynb`

- Kết nối Google Drive.
- Kiểm tra đường dẫn thư mục dự án.
- Cài đặt các thư viện cần thiết.
- Kiểm tra các cell cập nhật mã nguồn trước khi thực thi.
- Khởi chạy Streamlit và truy cập đường dẫn được cung cấp.

---

## 📖 Hướng dẫn sử dụng

1. Lựa chọn kiến trúc mô hình, Mel bins và checkpoint.
2. Tải tệp âm thanh, chọn tệp mẫu hoặc ghi âm trực tiếp.
3. Lựa chọn phương pháp xử lý nếu âm thanh có thời lượng dài.
4. Quan sát Waveform và Log-Mel Spectrogram.
5. Xem kết quả phân loại Top-1, Top-5 và độ tin cậy.
6. Xem hoặc tải xuống lịch sử phân loại.

---

## 🖼️ Minh họa giao diện

![Giao diện ứng dụng](figures/esc50_giao_dien.png)

---

## ⚠️ Lưu ý

- Ứng dụng chỉ hỗ trợ đầu vào định dạng `.wav`, tối đa 10 MB.
- Kết quả phân loại phụ thuộc vào chất lượng âm thanh và checkpoint.
- Xác suất dự đoán không đồng nghĩa với độ chính xác thực tế.
- Cần đầy đủ các module trong `src/` và checkpoint để thực hiện suy luận thực tế.

---

## 📜 Bản quyền dữ liệu

Ứng dụng được phát triển phục vụ mục đích học tập, nghiên cứu và minh họa đồ án.

Bộ dữ liệu **ESC-50 (Environmental Sound Classification)** được giới thiệu bởi Karol J. Piczak (2015).

Nguồn dữ liệu: https://github.com/karolpiczak/ESC-50

Việc sử dụng và phân phối dữ liệu âm thanh cần tuân thủ giấy phép của bộ dữ liệu gốc và các tài nguyên liên quan.
