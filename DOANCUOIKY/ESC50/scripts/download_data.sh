#!/bin/bash
# Script tự động tải và giải nén dữ liệu ESC-50

echo "Đang tải dữ liệu ESC-50..."

# Tải file nén từ GitHub
wget https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip -O ESC-50.zip

# Giải nén
unzip ESC-50.zip

# Xóa file nén nếu không cần nữa
# rm ESC-50.zip

echo "Tải hoàn thành! Kiểm tra thư mục ESC-50-master/"