# Kết quả thực nghiệm (results)

Thư mục này chứa kết quả mỗi lần chạy, mỗi file ứng với **một EXP và một fold**.

## Quy ước tên file

`exp{id}_fold{k}.json` (ví dụ `exp3_fold2.json`: EXP3, fold 2 làm tập test).

Mỗi file JSON gồm: cấu hình (kiến trúc, số Mel bins, SpecAugment), `acc`, `macro_f1`, danh sách `labels`, `preds`, `probs`, `filenames`, `history` (loss và accuracy từng epoch), số tham số và thời gian huấn luyện.

Checkpoint (`.pt`) **không** để trên GitHub, nằm trên Google Drive của nhóm (`esc50/checkpoints/`).

## Phân công chạy thực nghiệm

| EXP | Kiến trúc | Mel bins | SpecAugment | Cần có | Người chạy |
|---|---|---|---|---|---|
| EXP1 | CNN | 64 | Không | fold 1–5 | Quyên |
| EXP2 | CNN | 64 | Có | fold 1–5 | Tấn |
| EXP3 | CNN | 128 | Không | fold 1–5 | An |
| EXP4 | CNN | 128 | Có | fold 1–5 | Thanh |
| EXP5 | CRNN | 128 | Có | fold 1–5 | Cả nhóm (xem bảng dưới) |

## Phân công EXP5 theo fold

| Fold | Người chạy |
|---|---|
| 1, 2 | Quyên |
| 3 | Tấn |
| 4 | An |
| 5 | Thanh |

## Cách chạy

Mở `notebooks/02_train.ipynb` trên Colab, đặt `EXP_ID`, `FOLDS` và `MODE = "real"`, chạy hết các ô. Chi tiết xem mục Train trong `README.md` của thư mục `ESC50`.
